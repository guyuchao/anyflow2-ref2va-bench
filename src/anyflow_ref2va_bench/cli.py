import argparse
import json
from pathlib import Path

from .api import Ref2VABench
from .config import doctor, load_runtime, setup
from .records import export_far_prompts, read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser(description='Ref2VA scoring with versioned RF/IR protocols and auxiliary T-DINO.')
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('setup', help='Initialize an explicit runtime; install scorer requirements in a separate environment.')
    p.add_argument('--cache-dir', required=True)
    p = commands.add_parser('doctor')
    p.add_argument('--protocol')
    p.add_argument('--runtime')
    p.add_argument('--cache-dir', default='experiments/pretrained_models')
    p.add_argument('--metrics', default='all')
    p = commands.add_parser('samples', help='Export 813 generation records without loading a model.')
    p.add_argument('--runtime')
    p.add_argument('--cache-dir', default='experiments/pretrained_models')
    p.add_argument('--output', required=True)
    p.add_argument('--far-prompts', help='Also export the existing FAR Ref2VADataset format.')
    for name in ('evaluate', 'prepare'):
        p = commands.add_parser(name)
        p.add_argument('--protocol', help='Scoring protocol; e.g. anyflow2-rubric-v1. Defaults to runtime or legacy protocol.')
        p.add_argument('--runtime')
        p.add_argument('--cache-dir', default='experiments/pretrained_models')
        p.add_argument('--records', help='Optional exported records; otherwise use runtime dataset metadata.')
        p.add_argument('--samples', required=True)
        p.add_argument('--output', required=True)
        p.add_argument('--model', required=True)
        p.add_argument('--mode', choices=('full', 'pipeline_validation', 'diagnostic'), default='full')
        p.add_argument('--metrics', default='all')
        if name == 'evaluate':
            p.add_argument('--devices', default='cuda:0')
    p = commands.add_parser('collect')
    p.add_argument('--run', required=True)
    args = parser.parse_args()
    if args.command == 'setup':
        result = {'runtime': str(setup(args.cache_dir))}
    elif args.command == 'doctor':
        result = doctor(load_runtime(args.runtime, cache_dir=args.cache_dir, protocol=args.protocol), metrics=args.metrics)
    elif args.command == 'samples':
        bench = Ref2VABench(runtime=args.runtime, cache_dir=args.cache_dir)
        records = bench.generation_samples()
        write_jsonl(args.output, records)
        if args.far_prompts:
            export_far_prompts(records, args.far_prompts)
        result = {'count': len(records), 'records': str(Path(args.output).resolve())}
    elif args.command == 'collect':
        result = Ref2VABench.collect(args.run)
    else:
        bench = Ref2VABench(runtime=args.runtime, cache_dir=args.cache_dir, devices=getattr(args, 'devices', 'cuda:0'), protocol=args.protocol)
        options = dict(records=read_jsonl(args.records) if args.records else bench.generation_samples(), model=args.model,
                       mode=args.mode)
        if args.command == 'prepare':
            result = {'signature': bench.prepare(args.samples, args.output, metrics=args.metrics, **options)}
        else:
            result = bench.evaluate(args.samples, args.output, metrics=args.metrics, **options)
    print(json.dumps(result, ensure_ascii=False, indent=2))
