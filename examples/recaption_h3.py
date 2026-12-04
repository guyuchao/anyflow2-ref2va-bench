"""Versioned Gemini rewrite + independent review; never modifies source captions."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import time

import requests

from anyflow_ref2va_bench.records import generation_samples, export_far_prompts, write_jsonl

MODEL = 'gcp/google/gemini-4-argon'
SECTIONS = ('subject_definitions', 'summary', 'retention_analysis', 'detailed_description',
            'overall_soundscape', 'non_diegetic_music')
LABEL = re.compile(r'<(?:Picture|Video|Audio|Subject) \d+>')
TASKS = {'keyframe completion', 'reference generation', 'video editing',
         'video continuation', 'audio reuse', 'audio reference'}


def dump(path, value):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def media_parts(record, args):
    index_path = args.media_cache / 'index.json'
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    parts, manifests = [], []
    for ref in record['references']:
        source = Path(ref['path'])
        cached = index.get(str(source))
        if cached is None:
            cache_key = hashlib.sha256(str(source).encode()).hexdigest()[:20]
            cached = json.loads((args.media_cache / cache_key / 'media.json').read_text())
        metadata = {k: ref[k] for k in ('label', 'role', 'start_sec', 'end_sec', 'use_audio', 'audio_label') if k in ref}
        metadata.update(path=str(source), sha256=cached['sha256'], original_has_audio=cached['has_audio'],
                        original_duration=cached.get('duration'),
                        observation='complete original media; transfer only the stated generator window')
        manifests.append(metadata)
        parts.append({'text': json.dumps(metadata)})
        if ref['type'] == 'image':
            parts.append({'inlineData': {'mimeType': 'image/jpeg',
                          'data': base64.b64encode(Path(cached['image']).read_bytes()).decode()}})
        elif args.video_mode == 'native':
            # Native Google transport is validated; chat video_url silently ignores videos.
            video = Path(cached['video'])
            parts.append({'inlineData': {'mimeType': 'video/mp4',
                          'data': base64.b64encode(video.read_bytes()).decode()}, 'videoMetadata': {'fps': 4}})
            frames = sorted(cached['frames'], key=lambda frame: frame['timestamp'])
            if not frames:
                raise ValueError('Native video requires timestamped landmark-check stills')
            start = float(ref.get('start_sec', 0))
            end = float(ref.get('end_sec', cached['duration']))
            times = (start, (start + end) / 2, end, cached['duration'] / 2, frames[-1]['timestamp'])
            chosen = {min(range(len(frames)), key=lambda i: abs(frames[i]['timestamp'] - t)) for t in times}
            for position in sorted(chosen):
                frame = frames[position]
                stamp = frame['timestamp']
                parts.extend([{'text': f"{ref['label']} LANDMARK-CHECK STILL timestamp {stamp:.3f}s; "
                              f"in_generator_window={start <= stamp <= end}. Same video, not a new reference. "
                              'Compare SAME landmark size and position across earlier/later stills before inferring camera direction.'},
                              {'inlineData': {'mimeType': 'image/jpeg',
                               'data': base64.b64encode(Path(frame['path']).read_bytes()).decode()}}])
        else:
            for frame in cached['frames']:
                parts.extend([{'text': f'{ref["label"]} timestamp {frame["timestamp"]:.3f}s'},
                              {'inlineData': {'mimeType': 'image/jpeg',
                               'data': base64.b64encode(Path(frame['path']).read_bytes()).decode()}}])
            if not cached['frames']:
                raise ValueError('Cached video has no frames')
            if cached['has_audio']:
                parts.append({'text': f'Original soundtrack of {ref["label"]}; not an additional generator reference label.'})
                parts.append({'inlineData': {'mimeType': 'audio/wav',
                              'data': base64.b64encode(Path(cached['audio']).read_bytes()).decode()}})
    return parts, manifests


def parse_json(text):
    text = text.strip()
    if text.startswith('```'):
        text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text)
    return json.loads(text)


def hard_errors(value, labels):
    sections = value.get('sections', {})
    errors = []
    if set(sections) != set(SECTIONS) or any(not isinstance(sections.get(k), str) or not sections[k].strip() for k in SECTIONS):
        return ['Exactly six nonempty string sections are required.']
    if any(re.search(r'(?m)^\s*(?:' + '|'.join(SECTIONS) + r')\s*:', content) for content in sections.values()):
        errors.append('Section values must not contain repeated section-name headings.')
    text = '\n'.join(sections.values())
    if re.search(r'</?d(?:\s[^>]*)?>', text, re.IGNORECASE):
        errors.append('This official benchmark supplies no literal dialogue or lyrics: remove invented <d> speech/lyrics, preserving required speaking/singing actions.')
    used = set(LABEL.findall(text))
    subjects = {s for s in used if s.startswith('<Subject ')}
    if used - set(labels) - subjects:
        errors.append('Unknown reference labels: ' + str(sorted(used - set(labels) - subjects)))
    if set(labels) - used:
        errors.append('Unused input labels: ' + str(sorted(set(labels) - used)))
    definitions = set(LABEL.findall(sections['subject_definitions']))
    if subjects - definitions:
        errors.append('Subjects used without a definition.')
    if subjects and subjects != {f'<Subject {i}>' for i in range(1, len(subjects) + 1)}:
        errors.append('Subjects must be numbered consecutively from 1.')
    prefix = re.match(r'^\[([^\]]+)\]', sections['summary'].strip())
    if not prefix or any(t.strip() not in TASKS for t in prefix[1].split(' + ')):
        errors.append('summary must begin with the valid bracketed H3 task type.')
    audit = value.get('audit', {})
    if not isinstance(audit, dict) or not all(isinstance(audit.get(k), list) for k in ('requirements', 'observations', 'uncertainties', 'conflicts')):
        errors.append('Missing structured audit lists.')
    elif not audit['requirements'] or not audit['observations']:
        errors.append('Requirements and grounded observations must be nonempty.')
    return errors


def call(client, system, text, media, folder, name):
    # Persist only the text and media manifest, never base64 payloads or credentials.
    dump(folder / f'{name}.request.json', {'model': MODEL, 'system': system, 'text': text,
                                          'media_manifest': json.loads((folder / 'media.json').read_text())})
    body = {'systemInstruction': {'parts': [{'text': system}]},
            'contents': [{'role': 'user', 'parts': [{'text': text}] + media}],
            'generationConfig': {'temperature': 0.2, 'maxOutputTokens': 10000,
                                 'responseMimeType': 'application/json'}}
    started = time.monotonic()
    for retry in range(3):
        response = client.post(os.environ['GEMINI_BASE_URL'].rstrip('/') + '/models/' + MODEL + ':generateContent',
            headers={'Authorization': 'Bearer ' + os.environ['GEMINI_API_KEY']}, json=body, timeout=300)
        if response.status_code not in (429, 500, 502, 503, 504) or retry == 2:
            break
        time.sleep(2 ** retry)
    elapsed = time.monotonic() - started
    response.raise_for_status()
    payload = response.json()
    dump(folder / f'{name}.response.json', dict(response=payload, elapsed_seconds=elapsed))
    candidate = payload.get('candidates', [{}])[0]
    if candidate.get('finishReason') != 'STOP':
        raise ValueError('Incomplete or blocked model output')
    answer = ''.join(p.get('text', '') for p in candidate.get('content', {}).get('parts', []) if not p.get('thought'))
    return parse_json(answer), elapsed


def process(record, source, args, system):
    folder = args.output / 'cases' / record['id']
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'accepted.json').exists():
        saved = json.loads((folder / 'accepted.json').read_text())
        identity = json.loads((args.output / 'run_config.json').read_text())
        if saved['generation'].get('run_config') != identity:
            raise ValueError('Accepted case fingerprint differs; use a new output directory.')
        return record['id'], 'resumed', 0
    started = time.monotonic()
    client = requests.Session()
    try:
        media, manifest = media_parts(record, args)
        dump(folder / 'media.json', manifest)
        labels = [ref['label'] for ref in record['references']]
        labels += [ref.get('audio_label', '<Audio 1>') for ref in record['references'] if ref.get('use_audio')]
        context = json.dumps(dict(id=record['id'], instruction_en=record['instruction'],
            instruction_cn=source.get('instruction_cn'), reference_mapping=record['reference_mapping'],
            generation_labels=labels, references=manifest, target_duration_seconds=124 / 24), ensure_ascii=False)
        value, _ = call(client, system, context, media, folder, 'rewrite_0')
        for attempt in range(2):
            sections = value.get('sections', {})
            sections['non_diegetic_music'] = 'N/A'
            prefix = re.match(r'^\[([^\]]+)\]', sections.get('summary', '').strip())
            if prefix:
                # Preserve authoritative semantics independently of writer paraphrasing.
                sections['summary'] = prefix[0] + ' ' + record['instruction']
            errors = hard_errors(value, labels)
            if record['case_id'].split('/')[0] in ('action_reference', 'mr2v_content_motion'):
                detail = sections.get('detailed_description', '')
                if 'faces the camera' in record['instruction']:
                    detail = detail.replace('faces the camera', '')
                if re.search(r'\bcamera\b', detail, re.I):
                    errors.append('This video supplies SUBJECT MOTION ONLY. Remove camera descriptions from detailed_description; preserve exact subject-motion following of <Video 1>. Camera motion is unspecified. Keep all other official content.')
            review_system = ('REVIEW MODE: Use only the following review output schema. You independently audit an H3 caption against official instructions and ACTUAL attached media. '
                'Enumerate every affirmative and negative hard constraint in the original instruction and quote exact '
                'literal caption support for EACH; a style sentence cannot support a no-subtitle/watermark prohibition. '
                'An exact summary copy does not excuse contradiction or unauthorized elaboration in other sections. '
                'For camera-direction claims compare the SAME landmark in time-labelled beginning/end stills: '
                'give relative size/position changes and why these support approach/recession/rotation/zoom. '
                'If evidence is unreliable accept neutral exact-reference-following wording, never a guessed direction. '
                'Action-only references do not authorize matching camera behavior; camera-only references do not '
                'authorize identity/scene transfer. A body action that cannot reliably be identified can remain an '
                'exact-reference-following instruction without invented biomechanics. '
                'Do not trust the writer audit. Verify every constraint, reference factor boundary, camera/action and audio evidence, '
                'timestamps/window applicability, H3 format, omissions, invented details, contradictions and uncertain claims. '
                'Do not use evaluation checklists. Return JSON {"passed": boolean, "issues": [{"blocking": boolean, '
                '"problem": string, "required_fix": string}], "requirements": [{"requirement": string, '
                '"status": "pass" or "fail" or "uncertain", "evidence": string}]}. '
                'Each evidence must be one exact literal excerpt from candidate sections. Include timestamped '
                'landmark reasoning in the requirement field for camera checks. '
                'passed must be false for any uncertainty or conflict affecting official semantics, assigned reference factors, required media evidence or feasibility, or any missing requirement or blocking issue. Irrelevant unknown attributes should be omitted rather than treated as blocking. Do not demand evidence for optional attributes that the official instruction does not require and the candidate does not claim.')
            review, _ = call(client, review_system, context + '\nCandidate sections:\n' + json.dumps(value.get('sections', {}), ensure_ascii=False),
                              media, folder, f'review_{attempt}')
            requirements = review.get('requirements', [])
            valid_review = (review.get('passed') is True and isinstance(review.get('issues'), list)
                and not any(i.get('blocking') is not False for i in review['issues'])
                and isinstance(requirements, list) and bool(requirements)
                and all(r.get('status') == 'pass' for r in requirements))
            literal_warnings = [r for r in requirements if not isinstance(r.get('evidence'), str)
                                or not r['evidence'] or r['evidence'] not in '\n'.join(value.get('sections', {}).values())]
            if literal_warnings:
                dump(folder / f'review_{attempt}.literal_warnings.json', literal_warnings)
            audit = value.get('audit', {})
            blocking_uncertainty = any(not isinstance(item, dict) or item.get('blocking') is not False
                                       for item in audit.get('uncertainties', []))
            if not errors and valid_review and not blocking_uncertainty and not audit.get('conflicts'):
                caption = '\n\n'.join(f'{key}:\n{value["sections"][key].strip()}' for key in SECTIONS)
                result = {k: v for k, v in source.items() if k not in ('source_descriptions', 'h3_prompt_sections', 'h3_recaption', 'generation')}
                result.update(h3_recaption=caption, h3_prompt_sections=value['sections'], recaption_audit=value['audit'],
                    generation={'rewriter_model': MODEL, 'attempts': attempt + 1, 'reference_manifest': manifest,
                                'source_instruction': record['instruction'], 'review': review,
                                'run_config': json.loads((args.output / 'run_config.json').read_text())},
                    output=dict(height=768, width=1344, num_frames=124, fps=24))
                dump(folder / 'accepted.json', result)
                (folder / 'failed.json').unlink(missing_ok=True)
                return record['id'], 'accepted', time.monotonic() - started
            dump(folder / f'blocked_{attempt}.json', {'hard_errors': errors, 'review': review, 'audit': audit})
            if attempt < 1:
                feedback = json.dumps(dict(hard_errors=errors, review=review, unresolved_audit=audit), ensure_ascii=False)
                value, _ = call(client, system, context + '\nFix only the specific blocking issues, preserving ALL official semantics.\n'
                    + 'Previous candidate:\n' + json.dumps(value, ensure_ascii=False) + '\nReview:\n' + feedback,
                    media, folder, f'rewrite_{attempt + 1}')
        dump(folder / 'failed.json', {'reason': 'Validation did not pass after one directed repair.'})
    except Exception as exc:
        # HTTP errors may embed payloads: retain only type and status, never exception text.
        dump(folder / 'failed.json', {'error_type': type(exc).__name__, 'http_status': getattr(getattr(exc, 'response', None), 'status_code', None)})
    finally:
        client.close()
    return record['id'], 'failed', time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--h3-source', type=Path, required=True)
    parser.add_argument('--guide-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--ids-file', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--video-mode', choices=['native', 'frames'], default='native')
    parser.add_argument('--media-cache', type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error('workers and limit must be positive')
    os.environ['GEMINI_API_KEY']  # Fail before touching output when credentials are absent.
    os.environ['GEMINI_BASE_URL']
    guides = [args.guide_dir / f'VIDEO_PROMPT_WRITING_GUIDE_{kind}_en.md' for kind in ('base', 'ref')]
    template = Path(__file__).with_name('h3_recaption_prompt.md')
    system = '\n\n'.join(p.read_text() for p in guides) + '\n\n' + template.read_text()
    records = generation_samples(args.root, args.h3_source)
    all_ids = {r['id'] for r in records}
    if args.ids_file:
        selected = set(args.ids_file.read_text().split())
        if selected - all_ids:
            raise ValueError('Unknown requested case IDs: ' + str(sorted(selected - all_ids)))
        records = [r for r in records if r['id'] in selected]
    if args.limit:
        records = records[:args.limit]
    if not records:
        raise ValueError('Empty selection')
    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(model=MODEL, base_url=os.environ['GEMINI_BASE_URL'], root=str(args.root.resolve()), source_sha256=sha(args.h3_source),
                  guide_sha256={p.name: sha(p) for p in guides}, template_sha256=sha(template),
                  script_sha256=sha(__file__), video_mode=args.video_mode, media_cache=str(args.media_cache.resolve()))
    config_path = args.output / 'run_config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Output configuration differs; use a new output directory.')
    dump(config_path, config)
    source = json.loads(args.h3_source.read_text())
    counts = {'accepted': 0, 'resumed': 0, 'failed': 0}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(process, record, source[record['id']], args, system) for record in records]
        for future in as_completed(jobs):
            key, status, elapsed = future.result()
            counts[status] += 1
            print(json.dumps(dict(id=key, status=status, seconds=round(elapsed, 2),
                                  completed=sum(counts.values()), total=len(records), counts=counts)), flush=True)
    accepted = {p.parent.name: json.loads(p.read_text()) for p in sorted((args.output / 'cases').glob('*/accepted.json'))}
    dump(args.output / 'accepted_partial.json', accepted)
    dump(args.output / 'summary.json', dict(selected=len(records), counts=counts, accepted_total=len(accepted)))
    if set(accepted) == all_ids:
        dump(args.output / 'test.json', accepted)
        generated = generation_samples(args.root, args.output / 'test.json')
        write_jsonl(args.output / 'generation_records.jsonl', generated)
        export_far_prompts(generated, args.output / 'ref2va_bench_full_info.json')
    if counts['failed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
