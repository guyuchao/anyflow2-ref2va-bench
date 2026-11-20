"""Isolated GPU/API entry point. Scorer definitions are adapted from yiren release 24b0501."""
import argparse
import json
import os
from pathlib import Path

from .io import file_hash, read_json, write_json
from .records import read_jsonl


def gpu_scorer(metric, cfg):
    import torch
    from PIL import Image
    from .vendor.common import read_frames
    torch.set_num_threads(2)
    torch.manual_seed(42)
    import numpy as np
    import random
    np.random.seed(42)
    random.seed(42)
    os.environ['HF_HOME'] = str(Path(cfg['weights_dir']) / 'hf')
    os.environ['TORCH_HOME'] = str(Path(cfg['weights_dir']) / 'torch')
    os.environ['HF_HUB_OFFLINE'] = '1'
    revisions = read_json(Path(__file__).with_name('resources.json'))['models']

    def images(path, count):
        frames = read_frames(path)
        if not frames:
            raise ValueError(f'Empty video: {path}')
        return [Image.fromarray(frames[int(k * len(frames) / count)]) for k in range(count)]

    if metric == 'dover_tech':
        import sys
        import types
        import yaml
        dd = str(Path(cfg['dover_dir']).resolve())
        sys.path.insert(0, dd)
        os.chdir(dd)
        sys.modules['skvideo'] = types.ModuleType('skvideo')
        sys.modules['skvideo.io'] = types.ModuleType('skvideo.io')
        from dover.datasets import UnifiedFrameSampler, spatial_temporal_view_decomposition
        from dover.models import DOVER
        options = yaml.safe_load(Path('dover.yml').read_text())
        model = DOVER(**options['model']['args']).cuda().eval()
        weights = torch.load('pretrained_weights/DOVER_plus_plus.pth', map_location='cuda', weights_only=False)
        model.load_state_dict(weights.get('state_dict', weights))
        data = options['data']['val-l1080p']['args']
        samplers = {}
        for key, value in data['sample_types'].items():
            samplers[key] = UnifiedFrameSampler(value['clip_len'], value['num_clips'], value['frame_interval']) if 't_frag' not in value else UnifiedFrameSampler(value['clip_len'] // value['t_frag'], value['t_frag'], value['frame_interval'], value['num_clips'])
        mean, std = torch.FloatTensor([123.675, 116.28, 103.53]), torch.FloatTensor([58.395, 57.12, 57.375])

        @torch.inference_mode()
        def score(path, record):
            views, _ = spatial_temporal_view_decomposition(path, data['sample_types'], samplers)
            for key, value in views.items():
                clips = data['sample_types'][key].get('num_clips', 1)
                views[key] = (((value.permute(1, 2, 3, 0) - mean) / std).permute(3, 0, 1, 2).reshape(value.shape[0], clips, -1, *value.shape[2:]).transpose(0, 1).cuda())
            return float(model(views)[0].mean())

    elif metric == 'aesthetic':
        from aesthetic_predictor_v2_5 import convert_v2_5_from_siglip
        model, processor = convert_v2_5_from_siglip(low_cpu_mem_usage=True, trust_remote_code=True)
        model = model.to(torch.bfloat16).cuda().eval()

        @torch.inference_mode()
        def score(path, record):
            inputs = processor(images=images(path, 8), return_tensors='pt').pixel_values.to(torch.bfloat16).cuda()
            return float(model(inputs).logits.float().mean())

    elif metric == 'physics':
        from transformers import AutoModelForImageTextToText, AutoProcessor
        model_id = 'CodeGoat24/UnifiedReward-2.0-qwen3vl-8b'
        model = AutoModelForImageTextToText.from_pretrained(model_id, revision=revisions[model_id], dtype=torch.bfloat16, device_map='cuda').eval()
        processor = AutoProcessor.from_pretrained(model_id, revision=revisions[model_id])

        @torch.inference_mode()
        def score(path, record):
            import re
            prompt = ('You are presented with a generated video and its associated text caption. '
                      'Your task is to analyze the video across multiple dimensions in relation to the caption. Specifically:\n'
                      'Provide overall assessments for the video along the following axes (each rated from 1 to 5):\n'
                      '- Alignment Score: How well the video matches the caption in terms of content.\n'
                      '- Physics Score: How well the gravity, movements, collisions, and interactions make physical sense.\n'
                      '- Style Score: How visually appealing the video looks, regardless of caption accuracy.\n\n'
                      'Output your evaluation using the format below:\n\n'
                      'Alignment Score (1-5): X\nPhysics Score (1-5): Y\nStyle Score (1-5): Z\n\n'
                      'Your task is provided as follows:\n' + f'Text Caption: [{record["instruction"]}]')
            messages = [{'role': 'user', 'content': [{'type': 'image', 'image': image} for image in images(path, 16)] + [{'type': 'text', 'text': prompt}]}]
            inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt').to('cuda')
            result = model.generate(**inputs, max_new_tokens=64, do_sample=False)
            text = processor.batch_decode(result[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
            match = re.search(r'Physics Score \(1-5\):\s*([0-9.]+)', text)
            if match is None:
                raise ValueError('UnifiedReward returned an unparseable physics score')
            return float(match.group(1))

    else:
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
                raise ValueError(f'Stale metric: {destination}')
        else:
            pending.append((record, destination, extra))
    if not pending:
        return
    score = gpu_scorer(args.metric, cfg)
    for record, destination, extra in pending:
        result = score(manifest['files'][record['id']]['path'], record)
        write_json(destination, dict(id=record['id'], signature=manifest['signature'], result=result, **extra))
        print(f'{args.metric} complete {record["id"]}: {result}', flush=True)


if __name__ == '__main__':
    main()
