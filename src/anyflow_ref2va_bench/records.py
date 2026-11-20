"""Frozen case identities with separate generation captions and evaluation instructions."""
import json
from pathlib import Path

from .io import write_json


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in rows))


def validate_records(records, full=True):
    ids = [r['id'] for r in records]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Case IDs must be nonempty and unique')
    if full and (len(ids) != 813 or len({r['family'] for r in records}) != 7):
        raise ValueError('A full benchmark requires all 813 cases and seven families')
    for r in records:
        if r['id'] != 'ovb_' + r['case_id'].replace('/', '__'):
            raise ValueError(f'ID does not match case_id: {r["id"]}')
        if not r['caption'] or not r['instruction'] or not r['references']:
            raise ValueError(f'Missing prompt or references: {r["id"]}')
        if r['video_path'] != r['id'] + '.mp4':
            raise ValueError('Output paths must be flat canonical case IDs')


def generation_samples(omnivbench_root, h3_captions, *, seed=0, height=768, width=1344, num_frames=124, fps=24):
    """Read metadata only; never allocate a model or decode reference media."""
    root = Path(omnivbench_root).expanduser().resolve()
    h3 = json.loads(Path(h3_captions).read_text())
    records = []
    for annotation in sorted((root / 'task_json').glob('*/*.json')):
        doc = json.loads(annotation.read_text())
        for sample in doc['samples']:
            key = 'ovb_' + sample['case_id'].replace('/', '__')
            rewrite = h3[key]
            assets = rewrite['reference_assets']
            references = []
            for asset in assets:
                path = Path(asset['path'].removeprefix('bench/'))
                label = next(label for label, aid in rewrite['reference_bindings'].items()
                             if aid == asset['asset_id'] and not label.startswith('<Audio '))
                ref = dict(asset, label=label, path=str(root / path))
                if not Path(ref['path']).is_file():
                    raise FileNotFoundError(ref['path'])
                references.append(ref)
            expected = [str(root / doc['path_base'] / path) for kind in ('image', 'video') for path in sample['inputs'].get(kind, [])]
            if [ref['path'] for ref in references] != expected:
                raise ValueError(f'H3 reference order or paths differ from benchmark: {key}')
            records.append(dict(id=key, case_id=sample['case_id'], family=doc['task_family'], subtask=doc['subtask'],
                                caption=rewrite['h3_recaption'], instruction=sample['inputs']['text_en'],
                                reference_mapping=sample['inputs'].get('reference_mapping'), references=references,
                                seed=seed, height=height, width=width, num_frames=num_frames, fps=fps,
                                video_path=key + '.mp4'))
    records.sort(key=lambda r: r['id'])
    validate_records(records)
    return records


def export_far_prompts(records, output):
    """Project records onto existing Ref2VADataset; references stay in the source cache."""
    output = Path(output).resolve()
    index = {}
    for r in records:
        asset = Path(output.stem + '_records') / r['id']
        references = []
        for ref in r['references']:
            item = {key: ref[key] for key in ('label', 'path', 'start_sec', 'end_sec') if key in ref}
            if ref.get('use_audio'):
                item['audio_label'] = ref.get('audio_label', '<Audio 1>')
            references.append(item)
        write_json(output.parent / asset / 'metadata.json', {'references': references, 'ground_truth': None})
        index[r['id']] = {'caption': r['caption'], 'asset': str(asset)}
    write_json(output, index)
    return output


def records_from_dataset(prompt_path, asset_root):
    """Read the existing caption/asset + per-case metadata dataset format."""
    index = json.loads(Path(prompt_path).read_text())
    root = Path(asset_root).expanduser().resolve()
    records = []
    for key, sample in sorted(index.items()):
        folder = root / sample['asset']
        metadata = json.loads((folder / 'metadata.json').read_text())
        info = metadata['benchmark']
        if info['id'] != key:
            raise ValueError(f'Dataset index and metadata ID differ: {key}')
        references = [dict(ref, path=str((folder / ref['path']).resolve(strict=True)))
                      for ref in metadata['references']]
        records.append(dict(info, caption=sample['caption'], references=references,
                            seed=0, height=768, width=1344, num_frames=124, fps=24,
                            video_path=key + '.mp4'))
    validate_records(records)
    return records
