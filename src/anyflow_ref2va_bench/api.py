"""Model-independent API following the image and T2VA benchmark boundaries."""
import csv
import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .checklists import SOURCE, official_checklist
from .config import load_runtime
from .io import digest, file_hash, read_json, write_json
from .protocol import METRICS, PROTOCOL, api_scores, auto_scores, number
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
    def __init__(self, *, runtime=None, devices=('cuda:0',), metadata_path=None, asset_root=None, cache_dir='experiments/pretrained_models'):
        self.runtime = load_runtime(runtime, cache_dir=cache_dir)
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
        validate_records(records, full=mode != 'diagnostic')
        if mode != 'diagnostic':
            expected = self.generation_samples()
            if {r['case_id'] for r in records} != {r['case_id'] for r in expected}:
                raise ValueError('Full records do not match the frozen benchmark case inventory')
        if 'api' in metrics:
            for record in records:
                official_checklist(record['case_id'])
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
            if any(info[k] != r[k] for k in ('height', 'width', 'num_frames')) or abs(info['fps'] - r['fps']) > .001 or not info['has_audio']:
                raise ValueError(f'Video geometry/frame rate/audio differs from generation protocol: {path}: {info}')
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
                        protocol=PROTOCOL, evaluator_sources=code, worker_environments=environments, evaluation_mode=mode, model=model)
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
        return self.collect(output) if set(metrics) == set(METRICS) else self.status(output)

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
        report = phase(lambda: (self.collect(output) if set(metrics) == set(METRICS) else self.status(output)) if rank == 0 else None)
        payload = [report]
        dist.broadcast_object_list(payload, src=0, group=group)
        return payload[0]

    @staticmethod
    def status(output_dir):
        output = Path(output_dir)
        manifest = read_json(output / 'evaluation_manifest.json')
        counts = {metric: sum((output / 'scores' / metric / (r['id'] + '.json')).is_file() for r in manifest['records']) for metric in METRICS}
        return dict(expected=len(manifest['records']), completed=counts, ready_to_collect=all(n == len(manifest['records']) for n in counts.values()),
                    benchmark_complete=False, evaluation_mode=manifest['evaluation_mode'])

    @staticmethod
    def collect(output_dir):
        output = Path(output_dir)
        manifest = read_json(output / 'evaluation_manifest.json')
        if manifest['protocol'].get('checklist') != SOURCE:
            raise ValueError('Official OmniVBench checklist protocol required; use a new evaluation directory')
        records = manifest['records']
        rows, teacher_hashes = [], {}
        for r in records:
            raw = {}
            for metric in METRICS:
                path = output / 'scores' / metric / (r['id'] + '.json')
                if not path.exists():
                    raise ValueError(f'Missing score: {metric}/{r["id"]}')
                part = read_json(path)
                if part['signature'] != manifest['signature'] or part['id'] != r['id']:
                    raise ValueError(f'Stale or mismatched score: {path}')
                if metric == 'tdino':
                    teacher = Path(manifest['runtime']['teacher_dir']) / (r['id'] + '.mp4')
                    canonical = str(teacher.resolve(strict=True))
                    if canonical not in teacher_hashes:
                        teacher_hashes[canonical] = file_hash(teacher)
                    expected = part.get('teacher_sha256', manifest['files'][r['id']].get('teacher_sha256'))
                    if expected != teacher_hashes[canonical]:
                        raise ValueError(f'T-DINO teacher changed or score has no teacher fingerprint: {r["id"]}')
                raw[metric] = part['result']
            checklist = read_json(output / 'checklists' / (r['id'] + '.json'))
            if checklist != official_checklist(r['case_id']):
                raise ValueError(f'Unofficial or modified checklist: {r["id"]}')
            scores = dict(api_scores(raw['api'], checklist['result']), **auto_scores({m: raw[m] for m in ('dover_tech', 'aesthetic', 'physics')}))
            scores['t_dino'] = number(raw['tdino'], -1, 1)
            for kind in ('gemini', 'auto'):
                values = [scores['rf'], scores['ir'], scores['vq_' + kind]]
                scores['overall_' + kind] = sum(values) / 3 if None not in values else None
            coverage = {}
            for dimension in ('rf', 'ir'):
                items = checklist['result'][dimension + '_items']
                values = [raw['api'].get(dimension, {}).get(item['id']) for item in items]
                values = [v.get('s') if isinstance(v, dict) else v for v in values]
                coverage[dimension] = dict(expected=len(items), scored=sum(isinstance(v, (int, float)) and math.isfinite(v) for v in values))
            scores['item_coverage'] = coverage
            rows.append(dict(id=r['id'], family=r['family'], subtask=r['subtask'], **scores))
        columns = ('rf', 'ir', 'vq_gemini', 'vq_auto', 'overall_gemini', 'overall_auto', 't_dino')

        def aggregate(group):
            result = dict(n=len(group))
            for key in columns:
                values = [r[key] for r in group if r[key] is not None]
                result[key] = sum(values) / len(values) if values else None
            for kind in ('gemini', 'auto'):
                values = [result['rf'], result['ir'], result['vq_' + kind]]
                result['overall_' + kind] = sum(values) / 3 if None not in values else None
            return result

        groups, subtasks = defaultdict(list), defaultdict(list)
        for row in rows:
            groups[row['family']].append(row)
            subtasks[row['subtask']].append(row)
        families = {key: aggregate(group) for key, group in sorted(groups.items())}
        summary = dict(model=manifest['model'], nfes=manifest.get('generation_config', {}).get('actual_nfe'),
                       **{k: v for k, v in aggregate(list(families.values())).items() if k != 'n'})
        report = dict(protocol=PROTOCOL, raw_score_protocol=manifest['protocol'], summary=summary, per_family=families,
                      aggregation_source_sha256=file_hash(Path(__file__)),
                      protocol_source_sha256=file_hash(Path(__file__).with_name('protocol.py')),
                      metric_coverage={key: sum(r[key] is not None for r in rows) for key in columns},
                      item_coverage={dim: {key: sum(r['item_coverage'][dim][key] for r in rows) for key in ('expected', 'scored')} for dim in ('rf', 'ir')},
                      per_subtask={key: aggregate(group) for key, group in sorted(subtasks.items())},
                      n=len(rows), evaluation_mode=manifest['evaluation_mode'], pipeline_complete=True,
                      benchmark_complete=manifest['evaluation_mode'] == 'full' and all(r[key] is not None for r in rows for key in columns),
                      signature=manifest['signature'])
        # Match the released paired, family-stratified bootstrap (single system).
        import numpy as np
        rng = np.random.RandomState(0)
        metrics = ('rf', 'ir', 'vq_auto', 'overall_auto')
        arrays = {key: np.array([r[key] if r[key] is not None else np.nan for r in rows]) for key in ('rf', 'ir', 'vq_auto')}
        indices = {family: np.array([i for i, r in enumerate(rows) if r['family'] == family]) for family in sorted(groups)}
        draws = {key: [] for key in metrics}
        for _ in range(1000):
            sampled = {family: rng.choice(idx, len(idx)) for family, idx in indices.items()}
            means = {}
            for key, values in arrays.items():
                available = [float(np.nanmean(values[idx])) for idx in sampled.values() if not np.all(np.isnan(values[idx]))]
                means[key] = float(np.mean(available)) if available else None
            means['overall_auto'] = sum(means.values()) / 3 if None not in means.values() else None
            for key in metrics:
                draws[key].append(means[key])
        report['ci95'] = {key: [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
                          for key, values in draws.items() if None not in values}
        write_jsonl(output / 'per_case_scores.jsonl', rows)
        write_json(output / 'summary.json', report)
        with (output / 'metrics_summary.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary))
            writer.writeheader()
            writer.writerow(dict(summary, t_dino=100 * summary['t_dino']))
        return report
