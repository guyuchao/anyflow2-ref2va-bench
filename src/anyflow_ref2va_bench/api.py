"""Model-independent API following the image and T2VA benchmark boundaries."""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import load_runtime
from .io import digest, file_hash, read_json, write_json
from .protocol import METRICS, get_protocol, RUBRIC_V1
from .upstream import anchor_fingerprints, canonical_record, case_for_record
from .records import generation_samples, records_from_dataset, read_jsonl, validate_records, write_jsonl


def probe(path, ffprobe):
    result = subprocess.run([ffprobe, '-v', 'error', '-show_streams', '-of', 'json', str(path)],
                            check=True, capture_output=True, text=True)
    streams = json.loads(result.stdout)['streams']
    video = next(s for s in streams if s['codec_type'] == 'video')
    numerator, denominator = map(int, video['avg_frame_rate'].split('/'))
    return dict(width=video['width'], height=video['height'], num_frames=int(video['nb_frames']),
                fps=numerator / denominator, has_audio=any(s['codec_type'] == 'audio' for s in streams))


class Ref2VABench:
    def __init__(self, *, runtime=None, devices=('cuda:0',), metadata_path=None, asset_root=None, cache_dir='experiments/pretrained_models', protocol=None):
        self.runtime = load_runtime(runtime, cache_dir=cache_dir, protocol=protocol)
        if metadata_path is not None:
            self.runtime['metadata_path'] = str(Path(metadata_path).expanduser().resolve())
        if asset_root is not None:
            self.runtime['asset_root'] = str(Path(asset_root).expanduser().resolve())
        self.devices = tuple(devices.split(',')) if isinstance(devices, str) else tuple(devices)
        if not self.devices or len(set(self.devices)) != len(self.devices):
            raise ValueError('Provide distinct scoring devices')

    def generation_samples(self):
        if self.runtime.get('metadata_path'):
            return records_from_dataset(self.runtime['metadata_path'], self.runtime['asset_root'])
        return generation_samples(self.runtime['omnivbench_root'], self.runtime['h3_captions'])

    def prepare(self, samples_dir, output_dir, records, *, model='model', metrics=METRICS, mode='full'):
        metrics = METRICS if metrics == 'all' else tuple(metrics.split(',')) if isinstance(metrics, str) else tuple(metrics)
        if not metrics or set(metrics) - set(METRICS):
            raise ValueError('Unknown or empty metric selection')
        if mode not in ('full', 'pipeline_validation', 'diagnostic'):
            raise ValueError('Unknown evaluation mode')
        if not model or Path(model).name != model or model in ('.', '..'):
            raise ValueError('Model name must be a single path component')
        records = [canonical_record(record) for record in records]
        validate_records(records, full=mode != 'diagnostic')
        if mode != 'diagnostic':
            expected = self.generation_samples()
            if {r['case_id'] for r in records} != {r['case_id'] for r in expected}:
                raise ValueError('Full records do not match the frozen benchmark case inventory')
        if 'api' in metrics:
            for record in records:
                if self.runtime['protocol'] == RUBRIC_V1:
                    case_for_record(record, self.runtime['reference_root'], reference_windows=True)
                else:
                    case_for_record(record, self.runtime['reference_root'])
        anchors = anchor_fingerprints(self.runtime, records) if 'api' in metrics or Path(self.runtime['anchors_dir']).is_dir() else {}
        output = Path(output_dir).resolve()
        samples = Path(samples_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)
        files, checksums, probes = {}, {}, {}
        for r in records:
            path = samples / r['video_path']
            canonical = str(path.resolve(strict=True))
            if canonical not in checksums:
                checksums[canonical] = file_hash(path)
                probes[canonical] = probe(path, self.runtime['ffprobe'])
            info = probes[canonical]
            if min(info[k] for k in ('height', 'width', 'num_frames', 'fps')) <= 0:
                raise ValueError(f'Invalid video metadata: {path}: {info}')
            for ref in r['references']:
                canonical_ref = str(Path(ref['path']).resolve(strict=True))
                if canonical_ref not in checksums:
                    checksums[canonical_ref] = file_hash(canonical_ref)
            files[r['id']] = dict(path=str(path), sha256=checksums[canonical], probe=info,
                                  reference_sha256=[checksums[str(Path(ref['path']).resolve())] for ref in r['references']])
            if 'tdino' in metrics:
                teacher = Path(self.runtime['teacher_dir']) / (r['id'] + '.mp4')
                if not teacher.is_file():
                    raise FileNotFoundError(f'Missing T-DINO teacher video: {teacher}')

        code = {str(p.relative_to(Path(__file__).parent)): file_hash(p)
                for p in sorted(Path(__file__).parent.rglob('*')) if p.suffix in ('.py', '.json')}
        script = "import importlib.metadata as m,json; print(json.dumps({d.metadata['Name']: d.version for d in m.distributions()},sort_keys=True))"
        environments = {}
        for python in sorted({self.runtime['worker_python'], *self.runtime['python'].values()}):
            result = subprocess.run([python, '-c', script], check=True, text=True, capture_output=True)
            environments[python] = json.loads(result.stdout)
        identity = dict(records=records, files=files, runtime=self.runtime,
                        protocol=get_protocol(self.runtime['protocol']), anchors=anchors, evaluator_sources=code, worker_environments=environments, evaluation_mode=mode, model=model)
        signature = digest(identity)
        state = output / 'evaluation_manifest.json'
        if state.exists() and read_json(state)['signature'] != signature:
            raise ValueError('Inputs, references, runtime or evaluator changed; use a new evaluation directory')
        write_json(state, dict(identity, signature=signature))
        write_jsonl(output / 'records.jsonl', records)
        write_json(output / 'runtime.json', self.runtime)
        return signature

    def _task(self, output, metric, shard, nshards, device):
        env = os.environ.copy()
        for key in list(env):
            if key in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT', 'GROUP_RANK', 'ROLE_RANK', 'ROLE_WORLD_SIZE') or key.startswith('TORCHELASTIC_'):
                env.pop(key)
        if device.startswith('cuda:'):
            index = int(device.split(':')[1])
            mask = env.get('CUDA_VISIBLE_DEVICES')
            env['CUDA_VISIBLE_DEVICES'] = mask.split(',')[index] if mask else str(index)
        elif device == 'cpu':
            env['CUDA_VISIBLE_DEVICES'] = ''
        env['PATH'] = os.pathsep.join([str(Path(self.runtime[key]).parent) for key in ('ffmpeg', 'ffprobe') if self.runtime.get(key)] + [env.get('PATH', '')])
        env.update(PYTHONHASHSEED='42', OMP_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false')
        env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1])
        log = Path(output) / 'logs' / f'{metric}.{shard}.log'
        log.parent.mkdir(exist_ok=True)
        python = self.runtime['python'].get(metric, self.runtime['worker_python'])
        with log.open('a') as stream:
            result = subprocess.run([python, '-m', 'anyflow_ref2va_bench.worker', '--run', str(output),
                                     '--metric', metric, '--shard', str(shard), '--nshards', str(nshards)],
                                    env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{metric} shard {shard} failed ({result.returncode}); see {log}')

    def evaluate(self, samples_dir, output_dir, *, model='model', records=None, records_path=None,
                 metrics=METRICS, mode='full'):
        if records is None:
            records = read_jsonl(records_path) if records_path else self.generation_samples()
        metrics = METRICS if metrics == 'all' else tuple(metrics.split(',')) if isinstance(metrics, str) else tuple(metrics)
        if not metrics or set(metrics) - set(METRICS):
            raise ValueError('Unknown or empty metric selection')
        if int(os.environ.get('WORLD_SIZE', '1')) > 1:
            return self.evaluate_distributed(samples_dir, output_dir, model=model, records=records,
                                             metrics=metrics, mode=mode)
        self.prepare(samples_dir, output_dir, records, model=model, metrics=metrics, mode=mode)
        output = Path(output_dir).resolve()

        def run_shard(item):
            shard, device = item
            for metric in metrics:
                if metric != 'api':
                    self._task(output, metric, shard, len(self.devices), device)

        with ThreadPoolExecutor(max_workers=len(self.devices)) as pool:
            list(pool.map(run_shard, enumerate(self.devices)))
        if 'api' in metrics:
            self._task(output, 'api', 0, 1, 'cpu')
        return self.collect(output)

    def evaluate_distributed(self, samples_dir, output_dir, *, model='model', records=None,
                             records_path=None, metrics=METRICS, mode='full'):
        import torch.distributed as dist
        metrics = METRICS if metrics == 'all' else tuple(metrics.split(',')) if isinstance(metrics, str) else tuple(metrics)
        if not metrics or set(metrics) - set(METRICS):
            raise ValueError('Unknown or empty metric selection')
        if not dist.is_initialized():
            dist.init_process_group('gloo')
        group = dist.new_group(backend='gloo') if dist.get_backend() != 'gloo' else None
        rank, world = dist.get_rank(), dist.get_world_size()
        records = records if records is not None else read_jsonl(records_path) if records_path else self.generation_samples()
        output = Path(output_dir).resolve()

        def phase(operation):
            result, error = None, None
            try:
                result = operation()
            except Exception as exc:
                error = f'rank {rank}: {type(exc).__name__}: {exc}'
            errors = [None] * world
            dist.all_gather_object(errors, error, group=group)
            if any(errors):
                raise RuntimeError('; '.join(e for e in errors if e))
            return result

        phase(lambda: self.prepare(samples_dir, output, records, model=model, metrics=metrics, mode=mode) if rank == 0 else None)

        def score():
            for metric in metrics:
                if metric != 'api':
                    self._task(output, metric, rank, world, f'cuda:{os.environ.get("LOCAL_RANK", "0")}')
            if rank == 0 and 'api' in metrics:
                self._task(output, 'api', 0, 1, 'cpu')

        phase(score)
        report = phase(lambda: self.collect(output) if rank == 0 else None)
        payload = [report]
        dist.broadcast_object_list(payload, src=0, group=group)
        return payload[0]

    @staticmethod
    def status(output_dir):
        output = Path(output_dir)
        manifest = read_json(output / 'evaluation_manifest.json')
        counts = dict.fromkeys(METRICS, 0)
        dimensions = dict(RF=0, IR=0)
        for record in manifest['records']:
            for metric in METRICS:
                path = output / 'scores' / metric / (record['id'] + '.json')
                if not path.exists():
                    continue
                part = read_json(path)
                if part['signature'] != manifest['signature']:
                    raise ValueError(f'Stale metric: {path}')
                if metric == 'api':
                    for dim in dimensions:
                        dimensions[dim] += part['result'][dim]['status'] == 'ok'
                    counts[metric] += all(part['result'][dim]['status'] == 'ok' for dim in dimensions)
                else:
                    counts[metric] += part.get('status') == 'ok'
        n = len(manifest['records'])
        return dict(expected=n, completed=counts, api_dimensions=dimensions,
                    ready_to_collect=all(counts[m] == n for m in ('dover_tech', 'aesthetic', 'physics', 'api')),
                    tdino_complete=counts['tdino'] == n, benchmark_complete=False,
                    evaluation_mode=manifest['evaluation_mode'])

    @staticmethod
    def collect(output_dir):
        from .reporting import collect
        return collect(output_dir)
