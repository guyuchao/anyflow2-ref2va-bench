# anyflow2-ref2va-bench

Generate with your native model, then evaluate existing videos in a separate environment.
This standalone package preserves the user's yiren-based Ref2VA protocol:

| Model | NFEs | RF | IR | VQ Gemini | VQ Auto | Overall Gemini | Overall Auto | T-DINO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Your model | recorded | API | API | API | GPU | (RF+IR+VQ Gemini)/3 | (RF+IR+VQ Auto)/3 | GPU |

RF uses `(clip(s,1,5)-1)/4*100`; IR uses `(clip(s,1,3)-1)/2*100`.
Items are averaged within each checklist group, then groups have equal weight.
Gemini VQ uses the returned `vq_g`: `(vq_g-1)/4*100`.
These follow the frozen aggregation released at `a5bf9931543e77901ec00e4d0b9d2edda534c793`.
Missing/non-numeric items are omitted and their coverage is reported; they are never zero-filled.
The live executor retries incomplete responses before saving them.
VQ Auto retains yiren's frozen min-max ranges/clamping and equal average of DOVER++
technical, AestheticV2.5 and UnifiedReward Qwen3-VL 8B physics. T-DINO uses DINOv2-base
on 16 aligned frames against the same-case teacher, and never enters Overall.
T-DINO remains on the 0–1 scale in JSON and is multiplied by 100 in the table CSV.
Case scores are averaged per family, then the seven families have equal weight.
See NOTICE.md: this is not a claim of official OmniVBench leaderboard equivalence.

## Installation and assets

```bash
python -m pip install -e .
ref2va-bench setup --cache-dir /path/to/ref2va-bench-cache
```

Edit the resulting local runtime JSON. Set `worker_python` to an isolated scoring
environment, `weights_dir` to yiren's cache (containing `hf/` and `torch/`),
`dover_dir` to the DOVER checkout with its `pretrained_weights/DOVER_plus_plus.pth`,
`teacher_dir` to videos named `<case_id>.mp4`, `omnivbench_root` to the official
dataset (`task_json/`, `task_assets/`), and `h3_captions` to the 813-case release
`test.json` containing `h3_recaption`. `python` optionally maps individual metrics
to separate worker interpreters. No cluster paths are compiled into the library.

Install requirements-scoring.txt in that scoring environment. Keep the controller
and generation environments separate from GPU dependencies. GPU wheels/CUDA ABI
must match your compute nodes. Scorers run offline and expect these cached models:
facebook/dinov2-base, google/siglip-so400m-patch14-384, the aesthetic v2.5 head and
CodeGoat24/UnifiedReward-2.0-qwen3vl-8b. Newer 9B physics weights are a different
protocol, not a drop-in substitution. Copy environment/model revision receipts to
your experiment archive. `setup` creates configuration; it does not claim to have
installed GPU dependencies or accepted gated-data terms.

Export `OPENAI_API_KEY` securely, then:

```bash
ref2va-bench doctor --runtime /path/to/runtime.json
ref2va-bench samples --runtime /path/to/runtime.json \
  --output run/records.jsonl --far-prompts run/captions.json
```

`samples` enumerates all 813 cases and does not decode media or load a model.
It keeps original case IDs, reference order, H3 generation captions and original
evaluation instructions. FAR can read `captions.json` using Ref2VADataset.
The exported metadata references the existing media cache without copying it.

## Bring your own generator

```python
from pathlib import Path
from anyflow_ref2va_bench import Ref2VABench, write_jsonl

bench = Ref2VABench(runtime='/path/to/runtime.json', devices=['cuda:0'])
records = bench.generation_samples()
write_jsonl('run/records.jsonl', records)
for record in records:
    # Use your native pipeline and actual reference media in record['references'].
    # Save video WITH AUDIO to run/samples/<record['video_path']>.
    pass

report = bench.evaluate(
    samples_dir='run/samples', output_dir='run/evaluation', records=records,
    model='my_model', generation_config={'actual_nfe': 4, 'num_inference_steps': 4})
```

Default generation metadata is 768×1344, 124 frames, 24 fps, seed 0. Each model/NFE
uses its own run directory. The evaluator validates files against the supplied
records; it does not infer NFE from filenames. Record checkpoint/code revisions,
schedule, reference policy and measured actual NFE in generation_config.

```bash
ref2va-bench evaluate --runtime /path/to/runtime.json --records run/records.jsonl \
  --samples run/samples --output run/evaluation --model my_model \
  --generation-config run/generation_config.json --devices cuda:0,cuda:1 --metrics all
ref2va-bench collect --run run/evaluation
```

`evaluate_distributed()` accepts the same arguments in an existing torchrun job;
every rank calls it, GPU metrics shard cases by rank, rank 0 runs the bounded API
queue and collects a common report. GPU workers use separate interpreters and
do not inherit torchrun process-group variables. The caller owns its process group.

## Fixed checklists and resume

Checklists depend on original instructions, ordered references, media hashes,
judge model and the frozen prompt version, never on a candidate model's output.
Each checklist is generated once under a cross-process lock and reused across
models. The yiren prompt requests RF/IR and Gemini VQ in a single judge call.
Reference videos are reduced to 640-pixel bounding boxes for API presentation,
while eight candidate detail frames keep native resolution, following upstream.
Prompts and media payloads are not replaced by text-only reference descriptions.

Completed per-case scores resume only with matching input/reference/teacher
hashes, protocol, runtime and evaluator code. API responses and usage are retained.
Failed requests/parses are retried; missing scores cannot be zero-filled or reported complete. `--metrics api` or individual GPU metrics
can rerun a stage, but collection still requires all five metric groups.

Outputs: evaluation_manifest.json, records.jsonl, per-case scores and raw API
responses, fixed checklists, per_case_scores.jsonl, per-family/subtask summaries,
summary.json (including 1,000-draw family-stratified bootstrap intervals) and metrics_summary.csv. Full results require the exact 813-case
inventory. `--mode pipeline_validation` uses the same full inventory with arbitrary
candidate/teacher videos and labels results as engineering validation; it never
claims a real benchmark score. `diagnostic` is explicitly incomplete and accepts
small fixtures for development. Neither mode selects checkpoints.

## Tests

`python -m unittest discover -s tests -v` exercises identities, formulas, fixed
checklist validation, completeness and cache invalidation using synthetic scores.
These tests do not claim that API or GPU models were executed; real execution
evidence, when available, is recorded separately under validation artifacts.

### Re-aggregate saved raw scores

`ref2va-bench collect --run run/evaluation` applies the current aggregation without
API/GPU calls. The report retains both the raw execution protocol/signature and
current aggregation source hashes. Changing evaluator code still requires a new
directory to execute scorers; collection never relabels old raw artifacts.
The upstream final API report used 812/813 cases (character__008 failed), while
its GPU-only report used 813. This interface requires every requested case;
it does not silently copy that exclusion or claim missing API results succeeded.
For comparisons across systems, use the identical frozen checklists and case set.
