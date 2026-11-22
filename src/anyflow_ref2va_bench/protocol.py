"""Pinned official OmniVBench scoring, Gemini 3.5 Flash, and auxiliary T-DINO."""
import math
import copy
from statistics import mean

from .checklists import SOURCE
from .io import digest
from .rubric import NAME as RUBRIC_V1, SPEC, fingerprint
from .official.engine.vq.calibration import aesthetic_100, official_technical_100, physics_100

JUDGE_MODEL = 'gcp/google/gemini-3.5-flash'
AUTO_METRICS = ('dover_tech', 'aesthetic', 'physics')
METRICS = (*AUTO_METRICS, 'api', 'tdino')
PROTOCOL = dict(name='omnivbench-gemini35-tdino-v1', official=SOURCE,
                judge_model=JUDGE_MODEL, rf_ir='official rubric, evidence, question -> criterion -> L2',
                vq='mean(official_technical_100, aesthetic*10, physics*20)',
                physics_model='CodeGoat24/UnifiedReward-2.0-qwen35-9b',
                overall='(RF+IR+VQ)/3; equal mean of seven families',
                missing='official per-dimension valid cases; report coverage',
                tdino='DINOv2-base CLS cosine; 16 matched frames; teacher reference; 0-1', tdino_in_overall=False)


def number(value, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'Invalid score: {value!r}')
    if low is not None and not low <= value <= high:
        raise ValueError(f'Score outside [{low}, {high}]: {value}')
    return float(value)


def auto_scores(raw):
    converters = {'dover_tech': ('technical', official_technical_100),
                  'aesthetic': ('aesthetic', aesthetic_100), 'physics': ('physics', physics_100)}
    values = {name: convert(raw[metric]) for metric, (name, convert) in converters.items() if metric in raw}
    return dict(vq=mean(values.values()) if len(values) == 3 else None, **values)


def get_protocol(name=None):
    if name is None or name == PROTOCOL['name']:
        return copy.deepcopy(PROTOCOL)
    if name != RUBRIC_V1:
        raise ValueError(f'Unknown scoring protocol: {name}')
    return dict(copy.deepcopy(PROTOCOL), name=RUBRIC_V1, judge_model=SPEC['judge_model'],
                rf_ir='original rubric; categorical answers -> deterministic score -> criterion -> L2',
                rubric_sha256=fingerprint(), reference_video_window=SPEC['reference_video_window'],
                temperature=SPEC['temperature'], token_budgets=list(SPEC['token_budgets']))


def protocol_hash(name=None):
    return digest(get_protocol(name))
