import os
import shutil
import sys
from pathlib import Path

from .io import read_json, write_json
from .vendor.prompts import JUDGE_MODEL


def load_runtime(runtime=None):
    if isinstance(runtime, dict):
        cfg = dict(runtime)
    else:
        path = Path(runtime) if runtime else Path(os.environ.get('REF2VA_BENCH_CACHE', '~/.cache/anyflow2-ref2va-bench')).expanduser() / 'runtime.json'
        cfg = read_json(path)
    forbidden = {'api_key', 'token', 'nvidia_api_key', 'hf_token'}
    if forbidden & {key.lower() for key in cfg}:
        raise ValueError('Credentials belong in the environment, not runtime JSON')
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
        write_json(path, dict(worker_python=sys.executable, weights_dir=str(root / 'weights'),
                              dover_dir=str(root / 'sources/DOVER'), teacher_dir=str(root / 'teacher'),
                              omnivbench_root=str(root / 'OmniVBench'), h3_captions=str(root / 'h3/test.json')))
    return path


def doctor(cfg):
    checks = {key: bool(cfg.get(key) and Path(cfg[key]).exists())
              for key in ('worker_python', 'ffmpeg', 'ffprobe', 'weights_dir', 'dover_dir', 'teacher_dir', 'omnivbench_root', 'h3_captions')}
    checks['api_key_present'] = bool(os.environ.get(cfg['api_key_env']))
    if cfg.get('dover_dir'):
        checks['dover_weights'] = (Path(cfg['dover_dir']) / 'pretrained_weights/DOVER_plus_plus.pth').is_file()
    if cfg.get('weights_dir'):
        resources = read_json(Path(__file__).with_name('resources.json'))
        for model, revision in resources['models'].items():
            checks[model] = (Path(cfg['weights_dir']) / 'hf/hub' / ('models--' + model.replace('/', '--')) / 'snapshots' / revision / 'config.json').is_file()
    return {'checks': checks, 'ready': all(checks.values())}
