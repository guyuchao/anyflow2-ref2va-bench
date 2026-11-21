# anyflow2-ref2va-bench

Generate videos with your model, then score existing outputs independently.
The interface follows AnyFlow's VABench integration:

```python
from anyflow_ref2va_bench import Ref2VABench

bench = Ref2VABench(
    cache_dir='experiments/pretrained_models', devices=['cuda:0'],
    metadata_path='assets/benchmark/ref2va_bench/ref2va_bench_full_info.json',
    asset_root='datasets/omnivbench_ref2va_bench',
)
report = bench.evaluate('run/samples', 'run/evaluation', model='my_model')
```

No generator checkpoint, generation-config file or separate runtime JSON is
required. Checkpoints are never selected. Records are loaded internally from
813 fixed cases; generation captions and original judge instructions remain
separate. NFE is reported as unknown for existing videos.

| Model | NFEs | RF | IR | VQ Gemini | VQ Auto | Overall Gemini | Overall Auto | T-DINO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Your model | unknown | API | API | API | GPU | (RF+IR+VQ Gemini)/3 | (RF+IR+VQ Auto)/3 | GPU |

## Installation and assets

```bash
python -m pip install -e .
```

Install `requirements-scoring.txt` into your scoring environment. GPU wheels
must match the compute nodes. Default cache layout:

```text
experiments/pretrained_models/omnivbench_ref2va/
    DOVER/pretrained_weights/DOVER_plus_plus.pth
    hf/
    torch/
    teacher/<case_id>.mp4
```

Models are pinned in `resources.json`: DINOv2-base, SigLIP, Aesthetic v2.5 and
UnifiedReward Qwen3-VL 8B. The newer 9B physics model is a different protocol.
Weights, credentials and reference media are not bundled.

An organized dataset uses `{id: {caption, asset}}` in its index. Each asset is a
sample directory containing `metadata.json` with ordered `references`,
`ground_truth` and `benchmark` fields (`id`, `case_id`, `family`, `subtask`,
`instruction`, `reference_mapping`). Reference paths are relative to that sample.
The library resolves dataset paths internally; callers do not mutate runtime.
Constructor dataset arguments override optional runtime settings without changing
the supplied runtime dictionary. The default dataset paths match the FAR example
above; pass explicit paths when running elsewhere.

From the FAR root, with the scoring environment active:

```bash
ref2va-bench doctor
ref2va-bench evaluate --samples run/samples --output run/evaluation \
  --model my_model --devices cuda:0,cuda:1
ref2va-bench collect --run run/evaluation
```

Export `OPENAI_API_KEY` securely for API judging. Auto VQ needs neither an API
key nor teacher videos. Only T-DINO reads `teacher/`. `doctor --metrics` checks
only the chosen dependencies. Score stages separately with
`--metrics dover_tech,aesthetic,physics`, `--metrics api`, or `--metrics tdino`;
use the same evaluation directory and collect when all stages are complete.

An optional `runtime` constructor argument / `--runtime` JSON overrides model
locations, worker interpreters, API endpoint/model/concurrency. Official checklists are bundled and cannot be replaced by a generated cache.
Metric-specific `python` interpreters remain supported. Credentials belong only
in environment variables. `setup --cache-dir ...` writes an optional runtime
file; it is not an installation prerequisite. Existing OmniVBench annotation
and H3 caption caches remain usable through `omnivbench_root` and `h3_captions`.
`samples` can optionally export records and FAR-format captions for generators.

## Execution, resume and reports

`evaluate()` detects torchrun and delegates to `evaluate_distributed()`. Every
rank participates; GPU cases shard by rank and API judging runs on rank 0.
Scorer subprocesses isolate their process-group environment. The caller owns
its process group. API/GPU dependencies are loaded only for requested stages.

The library validates video geometry/audio against records and fingerprints
candidate/reference bytes, protocol, evaluator code and scoring environment.
Changed inputs refuse stale cached scores. Teacher fingerprints belong to
T-DINO scores, so changing a teacher invalidates T-DINO without discarding API
or Auto VQ results. Collection also checks teacher fingerprints. Failed stages
keep completed per-case results for resumption; missing scores are never zero-filled.

The default and only checklist is the official OmniVBench release: **12,172 questions for 813 cases**
(2,628 RF and 9,544 IR), pinned to `83374978403b3b5e3289eca69ff1a39b56421f90`.
The 18 original JSON files and `criteria.csv` are bundled under `anyflow_ref2va_bench/official/`,
with source URLs, SHA-256 hashes and resource terms in `source.json` and `TERMS_OF_USE.md`.
English questions are copied verbatim; IDs retain `criterion:index`, and items retain criterion/L2 labels.
There is no checklist-generation API request, legacy schema, or `checklist_cache` option.
New evaluations require a new output directory; old generated-checklist reports cannot be collected by this version. The judge
receives references, the candidate video and eight full-resolution frames.
Raw API responses and usage remain local. Full collection writes per-case,
per-family/subtask reports, `summary.json` and `metrics_summary.csv`.

Full mode requires 813 cases and seven families. `pipeline_validation` uses the
same inventory with arbitrary videos and explicitly reports
`benchmark_complete=false`. `diagnostic` accepts small incomplete fixtures.
Neither mode claims to reproduce actual model generation quality.

## Frozen scoring protocol

Only the checklist source changes in this version. RF/IR still average official criterion groups equally;
full official criterion-to-L2 aggregation, judge rubrics/evidence and VQ alignment are separate changes.
The remaining scoring behavior follows upstream commit
`a5bf9931543e77901ec00e4d0b9d2edda534c793`:

- RF: `(clip(s,1,5)-1)/4*100`; IR: `(clip(s,1,3)-1)/2*100`.
- Average items within each official criterion, then average active criteria equally (not yet official L2 weighting).
- Gemini VQ: `(returned_vq_g-1)/4*100`.
- Auto VQ: equal mean of frozen range-normalized/clipped DOVER++ technical,
  Aesthetic v2.5 and UnifiedReward physics.
- Average cases within each family, then the seven families equally.
- Overall Gemini / Auto: `(RF + IR + corresponding VQ)/3`.
- T-DINO stays in 0–1 in JSON, displays ×100 in CSV, and never enters Overall.
- Family-stratified bootstrap uses 1,000 draws, seed 0.

Missing/non-numeric API items are omitted and coverage is reported; the live
executor retries incomplete responses. GPU predictions outside nominal model
ranges follow the released min-max/clipping behavior. The released API report
used 812/813 cases after one failed case, while its GPU report used 813; this
interface requires complete requested coverage and never silently excludes that
case. Use identical frozen checklists and case sets when comparing models.

`collect` makes no API/GPU requests and can re-aggregate saved raw artifacts.
Reports retain the raw signature/protocol and current aggregation hashes.
Changing evaluator code requires a new directory to execute scorers; raw artifacts
are never silently relabeled. See `NOTICE.md`: this is the user's frozen yiren
protocol, not the official OmniVBench leaderboard implementation.

## Tests

```bash
python -m unittest discover -s tests -p test_bench.py -v
torchrun --standalone --nproc-per-node=2 tests/distributed_smoke.py
```

Tests use synthetic scorer outputs and do not claim real API/GPU execution.
Historical full real-scorer engineering evidence is documented in `VALIDATION.md`.
