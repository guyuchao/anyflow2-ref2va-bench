import argparse
import json
from pathlib import Path

from .api import Ref2VABench
from .config import doctor, load_runtime, setup
from .io import read_json
from .records import export_far_prompts, read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser(description='Standalone dual-VQ Ref2VA benchmark; full 813 cases by default.')
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('setup', help='Initialize an explicit runtime; install scorer requirements in a separate environment.')
    p.add_argument('--cache-dir', required=True)
    p = commands.add_parser('doctor')
    p.add_argument('--runtime', required=True)
    p = commands.add_parser('samples', help='Export 813 generation records without loading a model.')
    p.add_argument('--runtime', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--far-prompts', help='Also export the existing FAR Ref2VADataset format.')
    for name in ('evaluate', 'prepare'):
        p = commands.add_parser(name)
        p.add_argument('--runtime', required=True)
        p.add_argument('--records', required=True)
        p.add_argument('--samples', required=True)
        p.add_argument('--output', required=True)
        p.add_argument('--model', required=True)
        p.add_argument('--generation-config', required=True)
        p.add_argument('--mode', choices=('full', 'pipeline_validation', 'diagnostic'), default='full')
        if name == 'evaluate':
            p.add_argument('--devices', default='cuda:0')
            p.add_argument('--metrics', default='all')
    p = commands.add_parser('collect')
    p.add_argument('--run', required=True)
    args = parser.parse_args()
    if args.command == 'setup':
        result = {'runtime': str(setup(args.cache_dir))}
    elif args.command == 'doctor':
        result = doctor(load_runtime(args.runtime))
    elif args.command == 'samples':
        bench = Ref2VABench(runtime=args.runtime)
        records = bench.generation_samples()
        write_jsonl(args.output, records)
        if args.far_prompts:
            export_far_prompts(records, args.far_prompts)
        result = {'count': len(records), 'records': str(Path(args.output).resolve())}
    elif args.command == 'collect':
        result = Ref2VABench.collect(args.run)
    else:
        bench = Ref2VABench(runtime=args.runtime, devices=getattr(args, 'devices', 'cuda:0'))
        options = dict(records=read_jsonl(args.records), model=args.model,
                       generation_config=read_json(args.generation_config), mode=args.mode)
        if args.command == 'prepare':
            result = {'signature': bench.prepare(args.samples, args.output, **options)}
        else:
            result = bench.evaluate(args.samples, args.output, metrics=args.metrics, **options)
    print(json.dumps(result, ensure_ascii=False, indent=2))
