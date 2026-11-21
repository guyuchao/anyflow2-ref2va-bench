"""The user's dual-VQ protocol, not an assertion of official leaderboard equivalence."""
import math
from pathlib import Path

from .checklists import CRITERIA, SOURCE
from .io import digest, read_json
from .vendor.prompts import PROMPT_VERSION

AUTO_METRICS = ('dover_tech', 'aesthetic', 'physics')
METRICS = (*AUTO_METRICS, 'api', 'tdino')
RANGES = read_json(Path(__file__).with_name('vq_ranges_frozen.json'))
PROTOCOL = dict(name='anyflow2-ref2va-official-checklist-dual-vq-v3', checklist=SOURCE, upstream='a5bf9931543e77901ec00e4d0b9d2edda534c793',
                judge_prompt_version=PROMPT_VERSION, normalization=RANGES,
                rf='mean_groups(mean_items(100*(clip(s,1,5)-1)/4))',
                ir='mean_groups(mean_items(100*(clip(s,1,3)-1)/2))',
                vq_gemini='100*(returned_vq_g-1)/4', missing_items='omit, report coverage', tdino_summary_scale='0-1', aggregation='case -> family mean -> equal mean of seven families',
                overall_gemini='(rf+ir+vq_gemini)/3', overall_auto='(rf+ir+vq_auto)/3', tdino_in_overall=False)


def number(value, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'Invalid score: {value!r}')
    if low is not None and not low <= value <= high:
        raise ValueError(f'Score outside [{low}, {high}]: {value}')
    return float(value)


def validate_checklist(value):
    all_ids = []
    for group in ('rf_items', 'ir_items'):
        items = value[group]
        if not isinstance(items, list) or not items:
            raise ValueError(f'Empty checklist: {group}')
        for item in items:
            criterion = CRITERIA.get(item.get('criterion'))
            if (not criterion or not item.get('question') or
                    item.get('group') != item['criterion'] or item.get('l2') != criterion['L2_code'] or
                    criterion['L1'].lower() + '_items' != group or
                    not item.get('id', '').startswith(item['criterion'] + ':')):
                raise ValueError('Expected official OmniVBench criterion/L2 checklist; legacy checklists are unsupported')
            all_ids.append(item['id'])
    if len(all_ids) != len(set(all_ids)):
        raise ValueError('Duplicate checklist item IDs')
    return value


def validate_judgment(judgment, checklist):
    for source, target, high in (('rf_items', 'rf', 5), ('ir_items', 'ir', 3)):
        ids = {item['id'] for item in checklist[source]}
        if set(judgment[target]) != ids:
            raise ValueError(f'Judge returned missing/extra {target} items')
        values = [number(judgment[target][key]['s'], 1, high) for key in sorted(ids)]
        if any(not value.is_integer() for value in values):
            raise ValueError('Checklist scores must be integers')
    for key in ('sharpness', 'artifacts', 'temporal', 'physics', 'vq_g'):
        if not number(judgment['vq'][key], 1, 5).is_integer():
            raise ValueError('VQ Gemini scores must be integers')
    return judgment


def api_scores(judgment, checklist):
    """Clip item scores, average within official criteria, then criteria equally.

    Missing/non-numeric scores are omitted, never replaced with zero. The live
    executor separately requires complete valid responses before saving a score.
    """
    from collections import defaultdict
    validate_checklist(checklist)
    scores = {}
    for source, target, high in (('rf_items', 'rf', 5), ('ir_items', 'ir', 3)):
        groups = defaultdict(list)
        for item in checklist[source]:
            group = item['group']  # Required even when the returned score is missing.
            value = judgment.get(target, {}).get(item['id'])
            value = value.get('s') if isinstance(value, dict) else value
            if isinstance(value, (int, float)) and math.isfinite(value):
                groups[group].append(100 * (min(max(value, 1), high) - 1) / (high - 1))
        scores[target] = sum(sum(g) / len(g) for g in groups.values()) / len(groups) if groups else None
    value = judgment.get('vq', {}).get('vq_g')
    scores['vq_gemini'] = 25 * (value - 1) if isinstance(value, (int, float)) and math.isfinite(value) else None
    return scores


def auto_scores(raw):
    tech = number(raw['dover_tech'])
    sigmoid = 1 / (1 + math.exp(-max(-700, min(700, (tech - .1107) / .07355))))
    values = {'dover_tech_sigmoid': sigmoid, 'aesthetic': number(raw['aesthetic']), 'physics': number(raw['physics'])}
    converted = {key: 100 * min(1, max(0, (v - RANGES[key][0]) / (RANGES[key][1] - RANGES[key][0]))) for key, v in values.items()}
    return dict(vq_auto=sum(converted.values()) / 3, **{key + '_100': v for key, v in converted.items()})


def protocol_hash():
    return digest(PROTOCOL)
