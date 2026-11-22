"""Frozen categorical RF/IR prompts and deterministic score mapping."""
import json
from pathlib import Path

from .io import digest
from .official.engine.rfir.core import parse_answers as parse_numeric_answers

SPEC = json.loads(Path(__file__).with_name('anyflow2_rubric_v1.json').read_text())
NAME = SPEC['name']
FIELDS = ('question_id', 'status', 'scope', 'satisfied_part', 'unsatisfied_part', 'evidence', 'uncertainty')


def fingerprint():
    return digest(SPEC)


def prompt(dimension, original):
    spec = SPEC['dimensions'][dimension]
    rubric, context = original.split('CASE AND CHECKLIST\n', 1)
    if rubric.strip() != spec['rubric'].strip():
        raise ValueError('Original rubric differs from the frozen v1 rubric')
    return spec['rubric'] + '\n\n' + spec['output_contract'] + '\n\nCASE AND CHECKLIST\n' + context


def parse_answers(raw, questions):
    """Validate semantic fields, then reuse the original numeric parser."""
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate JSON key: {key}')
            result[key] = value
        return result

    text = raw.strip()
    if text.startswith('```') and text.endswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    data = json.loads(text, object_pairs_hook=unique_pairs)
    if not isinstance(data, dict) or set(data) != {'answers'} or not isinstance(data['answers'], list):
        raise ValueError('Expected exactly {"answers": [...]}')
    table = {q['question_id']: q for q in questions}
    categories, numeric = {}, []
    for answer in data['answers']:
        if not isinstance(answer, dict) or set(answer) != set(FIELDS):
            raise ValueError('Incorrect categorical answer schema')
        if any(not isinstance(answer[k], str) for k in FIELDS):
            raise ValueError('Categorical answer fields must be strings')
        qid = answer['question_id']
        if qid not in table or qid in categories:
            raise ValueError(f'Unexpected or duplicate question: {qid}')
        dimension = table[qid]['dimension']
        mapping = SPEC['dimensions'][dimension]['mapping']
        status = answer['status']
        if status not in mapping:
            raise ValueError(f'Unknown {dimension} category: {status}')
        if not answer['scope'].strip() or not answer['evidence'].strip():
            raise ValueError(f'Missing scope or visual evidence: {qid}')
        satisfied, unsatisfied = (answer[k].strip() for k in ('satisfied_part', 'unsatisfied_part'))
        score = mapping[status]
        if score == max(mapping.values()) and (unsatisfied or not satisfied):
            raise ValueError(f'Top category requires fulfillment and no unsatisfied part: {qid}')
        if dimension == 'IR' and status == 'partially_realized' and not (satisfied and unsatisfied):
            raise ValueError(f'Partial realization requires both parts: {qid}')
        if dimension == 'RF' and 1 < score < 5 and not (satisfied and unsatisfied):
            raise ValueError(f'Intermediate RF category requires both parts: {qid}')
        categories[qid] = answer
        numeric.append(dict(question_id=qid, score=score, evidence=answer['evidence'], uncertainty=answer['uncertainty']))
    mapped = parse_numeric_answers(json.dumps({'answers': numeric}), questions)
    return [dict(answer, **categories[answer['question_id']]) for answer in mapped]


def validate_scored_answers(answers, questions):
    mapped = parse_answers(json.dumps({'answers': [{k: a[k] for k in FIELDS} for a in answers]}), questions)
    if mapped != answers:
        raise ValueError('Categorical answers differ from their mapped scores or canonical questions')
