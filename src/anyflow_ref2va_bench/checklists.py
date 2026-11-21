"""Published OmniVBench questions, bundled verbatim at a pinned revision."""
import csv
from functools import lru_cache
from pathlib import Path

from .io import digest, file_hash, read_json

ROOT = Path(__file__).with_name('official')
SOURCE = read_json(ROOT / 'source.json')
CRITERIA = {row['criterion_id']: row for row in csv.DictReader((ROOT / 'criteria.csv').open())}


@lru_cache(maxsize=1)
def load_checklists():
    for name, expected in SOURCE['files'].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f'Official checklist resource changed: {name}')
    cases = {}
    for path in sorted((ROOT / 'questions').glob('*/*.json')):
        for case_id, groups in read_json(path).items():
            if case_id in cases:
                raise ValueError(f'Duplicate official case: {case_id}')
            result = {'rf_items': [], 'ir_items': []}
            for criterion, questions in groups.items():
                info = CRITERIA[criterion]
                target = info['L1'].lower() + '_items'
                for index, question in enumerate(questions, 1):
                    result[target].append(dict(id=f'{criterion}:{index}', criterion=criterion,
                                               l2=info['L2_code'], group=criterion, question=question['en']))
            if not all(result.values()):
                raise ValueError(f'Missing RF/IR questions: {case_id}')
            cases[case_id] = result
    counts = {key: sum(len(c[key]) for c in cases.values()) for key in ('rf_items', 'ir_items')}
    if len(cases) != SOURCE['cases'] or counts != {'rf_items': SOURCE['rf_questions'], 'ir_items': SOURCE['ir_questions']}:
        raise ValueError('Incomplete official checklist inventory')
    return cases


def official_checklist(case_id):
    try:
        result = load_checklists()[case_id]
    except KeyError:
        raise ValueError(f'Case has no official OmniVBench checklist: {case_id}') from None
    return dict(id='ovb_' + case_id.replace('/', '__'), case_id=case_id, source=SOURCE,
                key=digest(dict(case_id=case_id, source=SOURCE, result=result)), result=result)
