"""Judge candidates against the bundled official OmniVBench questions."""
import os
import json
import time
from concurrent.futures import ThreadPoolExecutor

from .checklists import SOURCE, official_checklist
from .io import read_json, write_json
from .protocol import validate_judgment, validate_checklist
from .vendor.common import b64, extract_json, frame_parts, instruction_text, ref_parts
from .vendor.prompts import JUDGE_PROMPT


def case_from_record(record):
    inputs = dict(text_en=record['instruction'], reference_mapping=record.get('reference_mapping'))
    for kind in ('image', 'video'):
        inputs[kind] = [r['path'] for r in record['references'] if r['type'] == kind]
    return dict(id=record['id'], base='', sample={'inputs': inputs}, row={'reference_assets': record['references']})


def request(client, model, parts, validate, raw_path):
    """Persist full responses/usage; never persist request credentials or base64 payloads."""
    failures = []
    for attempt in range(6):
        try:
            result = client.chat.completions.create(model=model, temperature=0, max_tokens=16000,
                                                     messages=[{'role': 'user', 'content': parts}])
            write_json(raw_path.with_name(raw_path.stem + f'.attempt{attempt + 1}.json'), result.model_dump(mode='json'))
            text = result.choices[0].message.content
            parsed = validate(extract_json(text))
            write_json(raw_path, dict(response=result.model_dump(mode='json'), attempts=attempt + 1, failures=failures))
            return parsed
        except Exception as exc:
            # Exception text may include provider request details; retain the type only.
            failures.append(type(exc).__name__)
            if attempt == 5:
                write_json(raw_path, dict(attempts=attempt + 1, failures=failures))
                raise RuntimeError(f'API request/validation failed after six attempts; {raw_path}') from None
            time.sleep(min(60, 3 * 2**attempt))


def run_api(run, cfg, records, manifest):
    from openai import OpenAI
    if manifest['protocol'].get('checklist') != SOURCE:
        raise ValueError('Official checklist protocol required; use a new evaluation directory')
    if not os.environ.get(cfg['api_key_env']):
        raise ValueError(f'Set {cfg["api_key_env"]} in the environment')
    presentation = dict(cache=str(run / 'media_cache'), omnivbench_root='')
    client = OpenAI(base_url=cfg['base_url'], api_key=os.environ[cfg['api_key_env']], timeout=600, max_retries=0)

    def evaluate(record):
        key = record['id']
        destination = run / 'scores/api' / (key + '.json')
        if destination.exists():
            old = read_json(destination)
            if old['signature'] == manifest['signature']:
                return
            raise ValueError(f'Stale API score: {key}')
        checklist = official_checklist(record['case_id'])
        validate_checklist(checklist['result'])
        raw = run / 'api_raw' / key
        raw.mkdir(parents=True, exist_ok=True)
        refs = ref_parts(presentation, case_from_record(record))
        write_json(run / 'checklists' / (key + '.json'), checklist)
        video = manifest['files'][key]['path']
        parts = ([{'type': 'text', 'text': JUDGE_PROMPT},
                  {'type': 'text', 'text': instruction_text(case_from_record(record))}] + refs +
                 [{'type': 'text', 'text': '[GENERATED VIDEO TO EVALUATE]'},
                  {'type': 'image_url', 'image_url': {'url': 'data:video/mp4;base64,' + b64(video)}}] +
                 frame_parts(presentation, video, key) +
                 [{'type': 'text', 'text': 'CHECKLIST:\n' + json.dumps(checklist['result'], ensure_ascii=False)}])

        def validate(value):
            validate_judgment(value, checklist['result'])
            return value

        result = request(client, cfg['judge_model'], parts, validate, raw / 'judge_response.json')
        write_json(destination, dict(id=key, signature=manifest['signature'], checklist_key=checklist['key'], result=result))
        print(f'api complete {key}', flush=True)

    with ThreadPoolExecutor(max_workers=cfg['api_workers']) as pool:
        list(pool.map(evaluate, records))
