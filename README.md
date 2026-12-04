# anyflow2-ref2va-bench

Score existing Ref2VA videos with the **official OmniVBench evaluation implementation**,
with versioned RF/IR judging and **T-DINO** as a separate metric. Gemini 4 Argon is used throughout; `anyflow2-rubric-v1` is the default scoring protocol.

```python
from anyflow_ref2va_bench import Ref2VABench

bench = Ref2VABench(
    metadata_path='assets/benchmark/ref2va_bench/ref2va_bench_full_info.json',
    asset_root='datasets/AnyFlow2-Dataset/benchmark/omnivbench',
    cache_dir='experiments/pretrained_models',
    devices=['cuda:0'],
)
report = bench.evaluate('run/samples', 'run/evaluation', model='my_model')
```

Candidate paths remain flat: `run/samples/<ovb_case_id>.mp4`. No generator checkpoint,
fixed frame count, fixed resolution, or audio track is required for scoring.
Generation helpers still export H3 captions separately from original judge instructions.
The organized index and per-case `metadata.json` interface remain supported.

## anyflow2-rubric-v1

This is the default protocol. It can also be selected explicitly. The optional
`omnivbench-gemini4-tdino-v1` protocol retains numeric-answer judging with the same
Gemini 4 model. Use a new output directory when changing protocols.

```python
bench = Ref2VABench(
    protocol='anyflow2-rubric-v1',
    metadata_path='assets/benchmark/ref2va_bench/ref2va_bench_full_info.json',
    asset_root='datasets/AnyFlow2-Dataset/benchmark/omnivbench',
    devices=['cpu'],
)
report = bench.evaluate('run/samples', 'run/evaluation-anyflow2-rubric-v1',
                        model='my_model', metrics='api')
```

```bash
ref2va-bench evaluate --protocol anyflow2-rubric-v1 \
  --runtime runtime.json --records records.jsonl --samples run/samples \
  --output run/evaluation-anyflow2-rubric-v1 --model my_model \
  --metrics api --devices cpu
```

`runtime.json` may instead contain `"protocol": "anyflow2-rubric-v1"`. Remove an
old `judge_model` override or set it to `gcp/google/gemini-4-argon`; a mismatched
judge is rejected. For a subset, pass `mode='diagnostic'` / `--mode diagnostic`;
its results are never marked a complete benchmark. `metrics='api'` runs RF/IR
only; VQ and T-DINO retain their existing scorers and can be requested normally.

The frozen specification is `src/anyflow_ref2va_bench/anyflow2_rubric_v1.json`.
It preserves original RF/IR rubric text, checklist questions and aggregation,
with categorical output contracts and independent per-question evidence:

| Dimension | Categories, lowest to highest | Program mapping |
| --- | --- | --- |
| RF | `no_meaningful_correspondence`, `loosely_related`, `recognizable_but_materially_incomplete`, `complete_with_minor_visible_flaw`, `complete_and_clean` | 1, 2, 3, 4, 5 → 0, 25, 50, 75, 100 |
| IR | `not_realized`, `partially_realized`, `fully_realized` | 1, 2, 3 → 0, 50, 100 |

Each answer contains `question_id`, `status`, `scope`, `satisfied_part`,
`unsatisfied_part`, `evidence` and `uncertainty`. The judge never supplies a
numeric score. The parser validates the fields and maps the category, then uses
the original question → criterion → L2 → case aggregation. Highest categories
require an empty unsatisfied part; partial IR requires both parts. These checks
validate the output contract, not the truth of the visual judgment.

There is one RF and one IR request per video on success, each containing all
questions in that dimension. Temperature is 0; at most two attempts use budgets
8192/16384 for failed requests or malformed/incomplete outputs. There is no
routine second review call and no previous score is given to the judge.

Reference videos are sampled only within each record's `start_sec`/`end_sec`:
round to source-frame indices and use an end-exclusive slice, matching the data
loader. Missing start/end means zero/full remainder. No pipeline frame-count
cap is applied. Fixed storyboard anchors outside the window are excluded; an
empty window or no surviving anchors fails explicitly. Image references and
generated-video sampling are unchanged. Evidence stores original frame indices,
source timestamps, clip-relative timestamps and the requested window.

Use a fresh output directory. Protocol, rubric specification, source code,
reference windows and media bytes enter the evaluation fingerprints. Resuming a
run or collecting results with a different protocol fails. Successful cached
answers are revalidated, including the category-to-score mapping.

`summary.json` includes the full protocol. `rubric_answers.json` exports all
per-question categories, mapped scores, evidence and reference windows. The v1
`metrics_summary.csv` includes a `protocol` column. `official_scores.json` retains
the existing combined-report layout; for v1 its RF/IR values use our custom
judging protocol and must not be described as unchanged official evaluation.

## Protocol and provenance

The legacy default scoring backend is pinned to
[OmniVBench `83374978403b3b5e3289eca69ff1a39b56421f90`](https://github.com/wxliii/OmniVBench/tree/83374978403b3b5e3289eca69ff1a39b56421f90/evaluation).
The installation bundles official scoring code, rubrics, 18 question files and criteria:
**12,172 questions, 813 cases**. Original task annotations are pinned to the HF revision
recorded in `anyflow_ref2va_bench/official/source.json`. That file records upstream and
packaged code hashes, annotation hashes and the 274 fixed storyboard JPEG hashes.
Package adaptations cover relative imports, resource locations and FFmpeg-compatible command syntax
for the display-frame fallback; frame selection and scoring functions are unchanged.

- RF and IR use separate calls with the official system prompt, rubric, case notes and
  reference-role annotations. The user-configured API endpoint runs
  `gcp/google/gemini-4-argon` at temperature 0 with the selected protocol's retry token budgets.
- Evidence follows official ordinary/aligned/storyboard/continuation modes. The original
  reference dataset and unchanged storyboard JPEG bundle are required for API scoring.
- RF/IR aggregate question → criterion → L2 → case. The combined report uses each
  dimension's valid cases within a family, then equal weights for the seven families.
- Technical, Aesthetic and Physics use the official scorers and conversions:
  `100*sigmoid((technical_raw-.1107)/.07355)`, `aesthetic_raw*10`, `physics_raw*20`.
- Physics uses the separately deployed **UnifiedReward Qwen3.5 9B** service, the official
  empty caption, 16-frame JPEG presentation and decoding settings.
- `VQ = mean(Technical, Aesthetic, Physics)`, `Overall = mean(RF, IR, VQ)`.
- T-DINO retains DINOv2-base CLS cosine averaged over 16 matched teacher/candidate frames.
  JSON retains 0–1; the main CSV displays ×100. It **never enters Overall**. `teacher_dir/<case_id>.mp4` is needed only
  when running T-DINO; other metrics do not depend on teacher outputs.

Main CSV columns: **Model | RF | IR | VQ | Overall | T-DINO**. `summary.json` additionally
contains component scores, official RF/IR criterion/L2 details, per-case/family results,
coverage and failures. `official_scores.json` preserves the official combined report.
This uses the official scoring procedure with our specified judge; it does not claim to
reproduce the paper's judge or its generation settings.

## Installation and resources

```bash
pip install -e .
pip install -r requirements-scoring.txt
```

Use node-compatible PyTorch/CUDA wheels. Runtime dependencies and assets:

```text
datasets/OmniVBench/task_assets/              # official original references
experiments/pretrained_models/omnivbench_ref2va/
    storyboard_anchors/manifest.json          # official HF bundle, including frames/
    VQ/weights/DOVER_plus_plus.pth
    VQ/weights/aesthetic_predictor_v2_5.pth
    VQ/weights/siglip-so400m-patch14-384/
    VQ/weights/UnifiedReward-2.0-qwen35-9b/     # for the separate Physics service
    VQ/upstream/DOVER/
    VQ/upstream/aesthetic-predictor-v2-5/
    hf/                                      # T-DINO Hugging Face cache
    teacher/<case_id>.mp4                     # T-DINO only
```

Acquire official media, anchors and VQ weights from
[OmniVBench on Hugging Face](https://huggingface.co/datasets/wxli318/OmniVBench), retaining
its resource terms and third-party notices. Follow the official
[VQ dependencies](https://github.com/wxliii/OmniVBench/blob/83374978403b3b5e3289eca69ff1a39b56421f90/evaluation/README.md#environment-and-weights)
and [9B deployment instructions](https://huggingface.co/CodeGoat24/UnifiedReward-2.0-qwen35-9b#vllm-server-deployment).
Physics defaults to `http://127.0.0.1:8080`, with served model name `UnifiedReward`.
For multi-node workers, set a service address reachable from every worker.
On the validated GB200 environment, use a short node-local `TMPDIR` for vLLM sockets.
Its mixed CUDA compiler/runtime installation required `--attention-backend FLASH_ATTN`,
`--mm-encoder-attn-backend FLASH_ATTN` and `VLLM_USE_FLASHINFER_SAMPLER=0` to avoid
FlashInfer compilation conflicts; these are service deployment settings.

An optional runtime dictionary/JSON supplies external paths and endpoints:

```python
bench = Ref2VABench(runtime={
    'reference_root': '/data/OmniVBench',
    'anchors_dir': '/data/OmniVBench/evaluation/RFIR/storyboard_anchors',
    'vq_weights_dir': '/data/OmniVBench/evaluation/VQ/weights',
    'vq_upstream_dir': '/data/omnivbench-upstream',
    'physics_url': 'http://physics-server:8080',
    'base_url': 'https://api.example.com/v1',
})
```

`reference_root` defaults to `datasets/OmniVBench`. `worker_python` and metric-specific
`python` interpreters can be configured for isolated scoring environments. Credentials
are read only from `OPENAI_API_KEY` (or the configured `api_key_env`), never JSON.
Set `OPENAI_BASE_URL` or runtime `base_url` to an endpoint that serves
`gcp/google/gemini-4-argon`; no service address is bundled.

The optional `examples/recaption_h3.py` rewrite/review tool also uses Gemini 4
Argon. It uses the native generateContent API: set `GEMINI_BASE_URL` to the
versioned API root and `GEMINI_API_KEY` in the environment. These credentials
are never written to its configuration or request records.

## CLI, stages and resume

```bash
ref2va-bench doctor --metrics all
ref2va-bench evaluate --samples run/samples --output run/evaluation --model my_model
ref2va-bench evaluate --samples run/samples --output run/evaluation --model my_model --metrics api
ref2va-bench collect --run run/evaluation
```

Stages are `dover_tech,aesthetic,physics,api,tdino`; `all` runs all of them. Metrics can
run independently into the same new-protocol directory with identical runtime settings.
Torchrun shards workers by rank; API calls run on rank 0. Original input signatures,
reference hashes, anchor bytes and T-DINO teacher hashes protect resumed results.
Failed API dimensions and GPU metrics remain missing, retain error artifacts, and can
be retried. RF failures do not discard valid IR or VQ. Reports show per-dimension
coverage; missing scores are never zero-filled or silently removed from the inventory.

Old generated-checklist/dual-VQ scores are unsupported. Use a new evaluation directory;
old results are not migrated or relabeled. Legacy prompts, Gemini VQ and frozen min-max
normalization have been removed.

## Validation

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
torchrun --standalone --nproc-per-node=2 tests/distributed_smoke.py
```

Tests use synthetic metric answers and do not represent real model quality. See
`VALIDATION.md` for separately recorded execution evidence.
