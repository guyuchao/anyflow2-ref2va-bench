"""Two-rank CPU orchestration; synthetic answers, no API or GPU scoring."""
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch.distributed as dist

from anyflow_ref2va_bench import Ref2VABench
from anyflow_ref2va_bench.io import file_hash, read_json, write_json
from anyflow_ref2va_bench.upstream import case_for_record
from test_bench import dimension_result, fixture_record
from anyflow_ref2va_bench.protocol import PROTOCOL


def main():
    dist.init_process_group('gloo')
    rank=dist.get_rank();paths=[tempfile.mkdtemp(prefix='ref2va-distributed-') if rank==0 else None]
    dist.broadcast_object_list(paths,src=0);root=Path(paths[0])
    if rank==0:
        (root/'samples').mkdir();(root/'teacher').mkdir();(root/'ref.jpg').write_bytes(b'reference')
        for i in (1,2):
            (root/'samples'/f'ovb_character__{i:03}.mp4').write_bytes(b'video')
            (root/'teacher'/f'ovb_character__{i:03}.mp4').write_bytes(b'teacher')
    dist.barrier()
    records=[fixture_record(f'character/{i:03}',root/'ref.jpg') for i in (1,2)]
    bench=Ref2VABench(protocol=PROTOCOL['name'],runtime=dict(weights_dir=str(root),teacher_dir=str(root/'teacher'),ffprobe='mock'))
    def task(output,metric,shard,nshards,device):
        manifest=read_json(output/'evaluation_manifest.json')
        for record in records[shard::nshards]:
            key=record['id'];extra={}
            if metric=='api':
                value={dim:dimension_result(record['case_id'],dim,'distributed-fixture',file_hash(root/'samples'/record['video_path']),score)
                       for dim,score in [('RF',4),('IR',2)]}
            else:
                value=dict(dover_tech=.1107,aesthetic=5,physics=3,tdino=1)[metric]
                if metric=='tdino':extra['teacher_sha256']=file_hash(root/'teacher'/record['video_path'])
            write_json(output/'scores'/metric/(key+'.json'),dict(id=key,signature=manifest['signature'],status='ok',result=value,**extra))
    options=dict(records=records,model='distributed-fixture',mode='diagnostic')
    with patch('anyflow_ref2va_bench.api.probe',return_value=dict(height=192,width=320,num_frames=16,fps=8,has_audio=False)), \
            patch('anyflow_ref2va_bench.api.case_for_record',side_effect=lambda r, root: case_for_record(r)), \
            patch.object(bench,'_task',side_effect=task):
        report=bench.evaluate_distributed(root/'samples',root/'evaluation',**options)
    assert report['n']==2 and report['pipeline_complete'] and not report['benchmark_complete']
    def fail(*args):
        if rank==1:raise ValueError('intentional rank failure')
    with patch('anyflow_ref2va_bench.api.probe',return_value=dict(height=192,width=320,num_frames=16,fps=8,has_audio=False)), \
            patch('anyflow_ref2va_bench.api.case_for_record',side_effect=lambda r, root: case_for_record(r)), \
            patch.object(bench,'_task',side_effect=fail):
        try:bench.evaluate_distributed(root/'samples',root/'failure',**options)
        except RuntimeError as exc:assert 'intentional rank failure' in str(exc)
        else:raise AssertionError('Rank failure was not propagated')
    if rank==0:print('Distributed official collection and rank failure propagation passed.',flush=True)
    dist.destroy_process_group()


if __name__=='__main__':main()
