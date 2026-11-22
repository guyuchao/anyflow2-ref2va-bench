"""Thin mapping between flat Ref2VA inputs and the pinned official evaluator."""
import copy
from functools import lru_cache
from pathlib import Path

from .checklists import ROOT, SOURCE, verify_resources
from .io import file_hash
from .official.engine.rfir.core import load_catalog


@lru_cache(maxsize=1)
def catalog():
    verify_resources()
    cases, _ = load_catalog(ROOT)
    if len(cases) != 813:
        raise ValueError('Expected the complete official 813-case catalog')
    return {case['case_id']: case for case in cases}


def source_case(case_id):
    try:
        return copy.deepcopy(catalog()[case_id])
    except KeyError:
        raise ValueError(f'Case has no official OmniVBench annotation: {case_id}') from None


def canonical_record(record):
    case = source_case(record['case_id'])
    return dict(record, family=case['family'], subtask=case['task'],
                instruction=case['inputs']['text_en'], reference_mapping=case['inputs'].get('reference_mapping'))


def case_for_record(record, reference_root=None, *, reference_windows=False):
    case = source_case(record['case_id'])
    for kind in ('image', 'video'):
        refs = [r for r in record['references'] if r['type'] == kind]
        if len(refs) != len(case['inputs'].get(kind, [])):
            raise ValueError(f'Official reference count differs: {record["id"]}/{kind}')
        for ref, rel in zip(refs, case['inputs'].get(kind, [])):
            relative = Path(case['path_base']) / rel
            expected = 'ovb_' + relative.as_posix().replace('/', '__')
            if ref.get('media_id', expected) != expected:
                raise ValueError(f'Official reference order differs: {record["id"]}/{kind}')
            if reference_root is not None:
                original = Path(reference_root) / relative
                if file_hash(original) != file_hash(ref['path']):
                    raise ValueError(f'Reference differs from official media: {record["id"]}/{relative}')
        if kind == 'video' and reference_windows:
            case['reference_video_windows'] = [
                {'start_sec': ref.get('start_sec', 0.), 'end_sec': ref.get('end_sec')}
                for ref in refs]
        if reference_root is None:
            case['inputs'][kind] = [str(Path(ref['path']).resolve(strict=True)) for ref in refs]
    if reference_root is None:
        case['path_base'] = ''
    return case


def anchor_fingerprints(cfg, records):
    selected = {record['case_id'] for record in records
                if source_case(record['case_id'])['task_id'] in ('rough_storyboard', 'multi_reference_storyboard')}
    if not selected:
        return {}
    from .io import read_json
    root = Path(cfg['anchors_dir'])
    expected = SOURCE['anchors']['files']
    names = {'manifest.json'}
    if file_hash(root / 'manifest.json') != expected['manifest.json']:
        raise ValueError('Official storyboard anchor manifest changed')
    for row in read_json(root / 'manifest.json'):
        if row['case_id'] in selected:
            names.update(a['image'] for a in row['anchors'])
    hashes = {name: file_hash(root / name) for name in sorted(names)}
    if any(value != expected[name] for name, value in hashes.items()):
        raise ValueError('Official storyboard JPEG bytes changed')
    return hashes
