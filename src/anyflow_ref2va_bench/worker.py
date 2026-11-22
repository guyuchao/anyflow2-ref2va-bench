"""Isolated official VQ workers and the retained T-DINO extension."""
import argparse
from pathlib import Path

from .io import file_hash, read_json, write_json
from .records import read_jsonl


def read_frames(path):
    import cv2
    cap, frames = cv2.VideoCapture(path), []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def gpu_scorer(metric, cfg):
    if metric in ('dover_tech', 'aesthetic'):
        from .official.engine.vq import run as official
        official.WEIGHTS = Path(cfg['vq_weights_dir'])
        official.UPSTREAM = Path(cfg['vq_upstream_dir'])
        scorer = (official.make_technical('cuda') if metric == 'dover_tech'
                  else official.make_aesthetic('cuda', 'bfloat16', 8))
        def score(path, record):
            return scorer(Path(path), record['_seed'])
    elif metric == 'physics':
        import tempfile
        from .official.engine.vq.physics import build_messages, extract_frames, parse_physics, request_score
        def score(path, record):
            with tempfile.TemporaryDirectory(prefix='omnivbench-physics-') as directory:
                images, indices, info = extract_frames(Path(path), directory)
                reply = request_score(cfg['physics_url'], build_messages(images), 1800)
                choice = reply['choices'][0]
                if choice.get('finish_reason') != 'stop':
                    raise ValueError('Incomplete Physics response')
                return dict(physics_raw=parse_physics(choice['message']['content']),
                            sampled_indices=indices, metadata=info, response=reply)
    elif metric == 'tdino':
        import torch
        from PIL import Image
        revisions = read_json(Path(__file__).with_name('resources.json'))['models']
        from transformers import AutoImageProcessor, AutoModel
        processor = AutoImageProcessor.from_pretrained('facebook/dinov2-base', revision=revisions['facebook/dinov2-base'])
        model = AutoModel.from_pretrained('facebook/dinov2-base', revision=revisions['facebook/dinov2-base'], dtype=torch.float16).cuda().eval()

        @torch.inference_mode()
        def score(path, record):
            ref = read_frames(str(Path(cfg['teacher_dir']) / (record['id'] + '.mp4')))
            candidate = read_frames(path)
            count = min(len(ref), len(candidate))
            if not count:
                raise ValueError('Empty teacher/candidate video')
            indices = [int(k * count / 16) for k in range(16)]

            def features(frames):
                pixels = processor(images=[Image.fromarray(frames[i]) for i in indices], return_tensors='pt').pixel_values.cuda().half()
                return torch.nn.functional.normalize(model(pixel_values=pixels).last_hidden_state[:, 0].float(), dim=-1)

            return float((features(ref) * features(candidate)).sum(-1).mean())
    return score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--metric', choices=('dover_tech', 'aesthetic', 'physics', 'tdino', 'api'), required=True)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--nshards', type=int, default=1)
    args = parser.parse_args()
    run = args.run.resolve()
    manifest, cfg = read_json(run / 'evaluation_manifest.json'), read_json(run / 'runtime.json')
    records = read_jsonl(run / 'records.jsonl')[args.shard::args.nshards]
    if args.metric == 'api':
        from .judge import run_api
        run_api(run, cfg, records, manifest)
        return
    pending, teacher_hashes = [], {}
    for record in records:
        destination = run / 'scores' / args.metric / (record['id'] + '.json')
        extra = {}
        if args.metric == 'tdino':
            teacher = Path(cfg['teacher_dir']) / (record['id'] + '.mp4')
            canonical = str(teacher.resolve(strict=True))
            if canonical not in teacher_hashes:
                teacher_hashes[canonical] = file_hash(teacher)
            extra['teacher_sha256'] = teacher_hashes[canonical]
        if destination.exists():
            old = read_json(destination)
            if old['signature'] != manifest['signature'] or any(old.get(k) != v for k, v in extra.items()):
                raise ValueError(f'Stale metric score: {destination}')
            if old.get('status') == 'ok':
                continue
        pending.append((record, destination, extra))
    if not pending:
        return
    if args.metric in ('dover_tech', 'aesthetic', 'tdino'):
        import os
        os.environ['HF_HOME'] = str(Path(cfg['weights_dir']) / 'hf')
        os.environ['TORCH_HOME'] = str(Path(cfg['weights_dir']) / 'torch')
    scorer = gpu_scorer(args.metric, cfg)
    for record, destination, extra in pending:
        try:
            if args.metric in ('dover_tech', 'aesthetic'):
                import random
                import numpy as np
                import torch
                from .official.engine.vq.common import seed_for
                from .upstream import source_case
                key = source_case(record['case_id'])['output_suffix'].format(model=manifest['model'])
                seed = seed_for(key, 42)
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                record = dict(record, _seed=seed)
            details = scorer(manifest['files'][record['id']]['path'], record)
            field = {'dover_tech': 'technical_raw', 'aesthetic': 'aes_v25_mean', 'physics': 'physics_raw'}
            value = details[field[args.metric]] if args.metric in field else details
            if args.metric in field:
                from .official.engine.vq.calibration import aesthetic_100, official_technical_100, physics_100
                {'dover_tech': official_technical_100, 'aesthetic': aesthetic_100, 'physics': physics_100}[args.metric](value)
            write_json(destination, dict(id=record['id'], signature=manifest['signature'], status='ok',
                                         result=value, details=details, **extra))
        except Exception as exc:
            write_json(destination, dict(id=record['id'], signature=manifest['signature'], status='error',
                                         error=f'{type(exc).__name__}: {exc}', **extra))
        print(f'{args.metric} {record["id"]}', flush=True)


if __name__ == '__main__':
    main()
