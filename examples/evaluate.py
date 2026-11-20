"""Use an already-generated full set with isolated scorers."""
import argparse
from anyflow_ref2va_bench import Ref2VABench

parser = argparse.ArgumentParser()
parser.add_argument('--runtime', required=True)
parser.add_argument('--run', required=True)
args = parser.parse_args()
bench = Ref2VABench(runtime=args.runtime, devices=['cuda:0'])
report = bench.evaluate(
    samples_dir=f'{args.run}/samples', output_dir=f'{args.run}/evaluation',
    records_path=f'{args.run}/records.jsonl', model='my_model',
    generation_config={'actual_nfe': 4, 'num_inference_steps': 4})
print(report['summary'])
