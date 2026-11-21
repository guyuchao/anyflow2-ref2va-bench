import os
import shutil
import sys
from pathlib import Path

from .checklists import load_checklists
from .io import read_json, write_json
from .vendor.prompts import JUDGE_MODEL


def load_runtime(runtime=None, cache_dir='experiments/pretrained_models'):
    if isinstance(runtime, dict):
        cfg = dict(runtime)
    else:
        cfg = read_json(Path(runtime).expanduser()) if runtime else {}
    forbidden = {'api_key', 'token', 'nvidia_api_key', 'hf_token'}
    if 'checklist_cache' in cfg:
        raise ValueError('checklist_cache is unsupported; official OmniVBench checklists are bundled')
    if forbidden & {key.lower() for key in cfg}:
        raise ValueError('Credentials belong in the environment, not runtime JSON')
    weights = Path(cache_dir).expanduser().resolve() / 'omnivbench_ref2va'
    cfg.setdefault('weights_dir', str(weights))
    cfg.setdefault('dover_dir', str(Path(cfg['weights_dir']) / 'DOVER'))
    cfg.setdefault('teacher_dir', str(Path(cfg['weights_dir']) / 'teacher'))
    if not (cfg.get('omnivbench_root') and cfg.get('h3_captions')):
        cfg.setdefault('metadata_path', str(Path('assets/benchmark/ref2va_bench/ref2va_bench_full_info.json').resolve()))
        cfg.setdefault('asset_root', str(Path('datasets/omnivbench_ref2va_bench').resolve()))
    cfg.setdefault('worker_python', sys.executable)
    cfg.setdefault('python', {})
    cfg.setdefault('ffmpeg', shutil.which('ffmpeg'))
    cfg.setdefault('ffprobe', shutil.which('ffprobe'))
    cfg.setdefault('judge_model', JUDGE_MODEL)
    cfg.setdefault('base_url', os.environ.get('OPENAI_BASE_URL'))
    cfg.setdefault('api_key_env', 'OPENAI_API_KEY')
    cfg.setdefault('api_workers', 16)
    return cfg


def setup(cache_dir):
    root = Path(cache_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'runtime.json'
    if not path.exists():
        write_json(path, load_runtime(cache_dir=root))
    return path


def doctor(cfg, metrics='all'):
    from .protocol import METRICS
    metrics = METRICS if metrics == 'all' else tuple(metrics.split(',')) if isinstance(metrics, str) else tuple(metrics)
    if not metrics or set(metrics) - set(METRICS):
        raise ValueError('Unknown or empty metric selection')
    keys = ['worker_python', 'ffmpeg', 'ffprobe']
    keys += ['metadata_path', 'asset_root'] if cfg.get('metadata_path') else ['omnivbench_root', 'h3_captions']
    if 'tdino' in metrics:
        keys.append('teacher_dir')
    if set(metrics) - {'api'}:
        keys.append('weights_dir')
    checks = {key: bool(cfg.get(key) and Path(cfg[key]).exists()) for key in keys}
    if 'api' in metrics:
        checks['official_checklists'] = len(load_checklists()) == 813
        checks['api_key_present'] = bool(os.environ.get(cfg['api_key_env']))
    if 'dover_tech' in metrics:
        checks['dover_weights'] = (Path(cfg['dover_dir']) / 'pretrained_weights/DOVER_plus_plus.pth').is_file()
    resources = read_json(Path(__file__).with_name('resources.json'))
    models = {'tdino': 'facebook/dinov2-base', 'aesthetic': 'google/siglip-so400m-patch14-384',
              'physics': 'CodeGoat24/UnifiedReward-2.0-qwen3vl-8b'}
    for metric, model in models.items():
        if metric in metrics:
            revision = resources['models'][model]
            checks[model] = (Path(cfg['weights_dir']) / 'hf/hub' / ('models--' + model.replace('/', '--')) / 'snapshots' / revision / 'config.json').is_file()
    return {'checks': checks, 'ready': all(checks.values())}
