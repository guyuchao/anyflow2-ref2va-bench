import os
import shutil
import sys
from pathlib import Path

from .upstream import catalog
from .io import read_json, write_json
from .protocol import get_protocol


def load_runtime(runtime=None, cache_dir='experiments/pretrained_models', protocol=None):
    if isinstance(runtime, dict):
        cfg = dict(runtime)
    else:
        cfg = read_json(Path(runtime).expanduser()) if runtime else {}
    forbidden = {'api_key', 'token', 'hf_token'}
    if 'checklist_cache' in cfg:
        raise ValueError('checklist_cache is unsupported; official OmniVBench checklists are bundled')
    if any(key.lower() in forbidden or key.lower().endswith(('_api_key', '_token')) for key in cfg):
        raise ValueError('Credentials belong in the environment, not runtime JSON')
    weights = Path(cache_dir).expanduser().resolve() / 'omnivbench_ref2va'
    cfg.setdefault('weights_dir', str(weights))
    cfg.setdefault('vq_weights_dir', str(Path(cfg['weights_dir']) / 'VQ/weights'))
    cfg.setdefault('vq_upstream_dir', str(Path(cfg['weights_dir']) / 'VQ/upstream'))
    cfg.setdefault('anchors_dir', str(Path(cfg['weights_dir']) / 'storyboard_anchors'))
    cfg.setdefault('reference_root', str(Path('datasets/OmniVBench').resolve()))
    cfg.setdefault('physics_url', 'http://127.0.0.1:8080')
    cfg.setdefault('teacher_dir', str(Path(cfg['weights_dir']) / 'teacher'))
    if not (cfg.get('omnivbench_root') and cfg.get('h3_captions')):
        cfg.setdefault('metadata_path', str(Path('assets/benchmark/ref2va_bench/ref2va_bench_full_info.json').resolve()))
        cfg.setdefault('asset_root', str(Path('datasets/AnyFlow2-Dataset/benchmark/omnivbench').resolve()))
    cfg.setdefault('worker_python', sys.executable)
    cfg.setdefault('python', {})
    cfg.setdefault('ffmpeg', shutil.which('ffmpeg'))
    cfg.setdefault('ffprobe', shutil.which('ffprobe'))
    selected = get_protocol(protocol if protocol is not None else cfg.get('protocol'))
    cfg['protocol'] = selected['name']
    cfg.setdefault('judge_model', selected['judge_model'])
    if cfg['judge_model'] != selected['judge_model']:
        raise ValueError(f'This protocol requires {selected["judge_model"]}')
    cfg.setdefault('base_url', os.environ.get('OPENAI_BASE_URL'))
    cfg.setdefault('api_key_env', 'OPENAI_API_KEY')
    cfg.setdefault('api_workers', 16)
    cfg.setdefault('api_timeout', 300)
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
        checks['official_checklists'] = len(catalog()) == 813
        checks['api_key_present'] = bool(os.environ.get(cfg['api_key_env']))
        checks['api_base_url'] = bool(cfg.get('base_url'))
    if 'api' in metrics:
        checks['official_reference_media'] = (Path(cfg['reference_root']) / 'task_assets').is_dir()
        checks['storyboard_anchors'] = (Path(cfg['anchors_dir']) / 'manifest.json').is_file()
    if 'dover_tech' in metrics:
        checks['dover_weights'] = (Path(cfg['vq_weights_dir']) / 'DOVER_plus_plus.pth').is_file()
        checks['dover_code'] = (Path(cfg['vq_upstream_dir']) / 'DOVER/dover.yml').is_file()
    if 'aesthetic' in metrics:
        checks['aesthetic_weights'] = (Path(cfg['vq_weights_dir']) / 'aesthetic_predictor_v2_5.pth').is_file()
        checks['siglip'] = (Path(cfg['vq_weights_dir']) / 'siglip-so400m-patch14-384/config.json').is_file()
        checks['aesthetic_code'] = (Path(cfg['vq_upstream_dir']) / 'aesthetic-predictor-v2-5/src').is_dir()
    if 'physics' in metrics:
        import urllib.request
        try:
            with urllib.request.urlopen(cfg['physics_url'].rstrip('/') + '/v1/models', timeout=3) as response:
                checks['physics_service'] = response.status == 200
        except OSError:
            checks['physics_service'] = False
    if 'tdino' in metrics:
        resources = read_json(Path(__file__).with_name('resources.json'))
        revision = resources['models']['facebook/dinov2-base']
        checks['facebook/dinov2-base'] = (Path(cfg['weights_dir']) / 'hf/hub/models--facebook--dinov2-base/snapshots' / revision / 'config.json').is_file()
    return {'checks': checks, 'ready': all(checks.values())}
