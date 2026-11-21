"""CPU orchestration fixture, not real API/GPU scoring. Run with torchrun --nproc-per-node=2."""
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch.distributed as dist

from anyflow_ref2va_bench import Ref2VABench
from anyflow_ref2va_bench.checklists import official_checklist
from anyflow_ref2va_bench.io import file_hash, read_json, write_json


def main():
    dist.init_process_group('gloo')
    rank = dist.get_rank()
    paths = [tempfile.mkdtemp(prefix='ref2va-distributed-') if rank == 0 else None]
    dist.broadcast_object_list(paths, src=0)
    root = Path(paths[0])
    if rank == 0:
        (root / 'samples').mkdir()
        (root / 'teacher').mkdir()
        (root / 'ref.jpg').write_bytes(b'reference')
        for i in range(2):
            (root / 'samples' / f'ovb_character__{i + 1:03}.mp4').write_bytes(b'video')
            (root / 'teacher' / f'ovb_character__{i + 1:03}.mp4').write_bytes(b'teacher')
    dist.barrier()
    records = [dict(id=f'ovb_character__{i + 1:03}', case_id=f'character/{i + 1:03}', caption='H3 caption', instruction='Original',
                    family='Content', subtask='Character', references=[{'type': 'image', 'label': '<Picture 1>', 'path': str(root / 'ref.jpg')}],
                    video_path=f'ovb_character__{i + 1:03}.mp4', seed=0, height=768, width=1344, num_frames=124, fps=24) for i in range(2)]
    bench = Ref2VABench(runtime={'weights_dir': str(root), 'teacher_dir': str(root / 'teacher'), 'ffprobe': 'mock'})
    def task(output, metric, shard, nshards, device):
        manifest = read_json(output / 'evaluation_manifest.json')
        for record in records[shard::nshards]:
            key = record['id']
            checklist = official_checklist(record['case_id'])
            judgment = {dim: {item['id']: {'s': score} for item in checklist['result'][dim + '_items']}
                        for dim, score in (('rf', 4), ('ir', 3))}
            judgment['vq'] = {k: 4 for k in ('sharpness', 'artifacts', 'temporal', 'physics', 'vq_g')}
            if metric == 'api':
                write_json(output / 'checklists' / (key + '.json'), checklist)
            result = {'dover_tech': .15, 'aesthetic': 5, 'physics': 3, 'tdino': 1, 'api': judgment}[metric]
            write_json(output / 'scores' / metric / (key + '.json'), dict(id=key, signature=manifest['signature'], result=result, **({'teacher_sha256': file_hash(root / 'teacher' / (key + '.mp4'))} if metric == 'tdino' else {})))

    options = dict(records=records, model='distributed-fixture', mode='diagnostic')
    with patch('anyflow_ref2va_bench.api.probe', return_value=dict(height=768, width=1344, num_frames=124, fps=24, has_audio=True)), \
            patch.object(bench, '_task', side_effect=task):
        report = bench.evaluate_distributed(root / 'samples', root / 'evaluation', **options)
    assert report['n'] == 2 and report['pipeline_complete'] and not report['benchmark_complete']

    def failure(*args):
        if rank == 1:
            raise ValueError('intentional rank failure')

    with patch('anyflow_ref2va_bench.api.probe', return_value=dict(height=768, width=1344, num_frames=124, fps=24, has_audio=True)), \
            patch.object(bench, '_task', side_effect=failure):
        try:
            bench.evaluate_distributed(root / 'samples', root / 'failure', **options)
        except RuntimeError as exc:
            assert 'intentional rank failure' in str(exc)
        else:
            raise AssertionError('Rank failure was not propagated')
    if rank == 0:
        print('Distributed collection and cross-rank failure propagation passed.', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
