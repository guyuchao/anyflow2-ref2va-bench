"""Score an already-generated full set."""
import argparse
from anyflow_ref2va_bench import Ref2VABench

parser = argparse.ArgumentParser()
parser.add_argument('--cache-dir', default='experiments/pretrained_models')
parser.add_argument('--runtime')
parser.add_argument('--run', required=True)
args = parser.parse_args()
bench = Ref2VABench(cache_dir=args.cache_dir, runtime=args.runtime, devices=['cuda:0'])
report = bench.evaluate(f'{args.run}/samples', f'{args.run}/evaluation', model='my_model')
print(report['summary'])
