# Official-backend engineering validation — 2026-11-21 (0.3.0)

Scope: the pinned OmniVBench scoring procedure with Gemini 3.5 Flash and auxiliary
T-DINO. These checks validate implementation and execution, not model quality.

- 15 CPU regression tests passed in a Slurm allocation after installing the newly
  declared `requests` dependency. They cover L2 weighting, strict ordinal parsing,
  missing RF/Physics coverage, unmodified component retention, old-protocol rejection,
  input/teacher fingerprints, two separate judge calls, resume, and the official
  sixteen-JPEG/empty-caption Physics HTTP contract.
- Two-rank Gloo collection and cross-rank failure propagation passed.
- A built 0.3.0 wheel was extracted into an isolated import path. It contains the
  official engine/license/rubrics, all 18 task files, 18 question files, 813 cases
  and all 12,172 questions; resource hashes validate after installation.
- All 813 organized cases match official case IDs, reference type/count/order,
  media IDs and the original reference bytes at HF revision
  `97db71ece14cf7fa16b56ee0884e4f82f36a1b9c`.
- Real API smoke: `character/001`, `action_reference/001`, `rough_storyboard/001`.
  All six Gemini 3.5 Flash RF/IR requests succeeded. Before sending requests, the
  catalog, evidence content/manifest and prompt text were compared against a pristine
  checkout of OmniVBench `83374978` and matched exactly. Evidence used 11 generated
  frames for the ordinary case, ten reference/generated pairs for the aligned case,
  and twelve generated frames plus five fixed reference anchors for the storyboard.
- Real DOVER++ and Aesthetic weights were executed on allocated ARM CPUs through
  both the adapter and pristine official functions, with identical sampled indices
  and raw scores on one candidate: technical `-0.05053948238492012`, aesthetic
  `4.275390625`. CUDA parity is separately checked below.
- The T-DINO numerical scoring function's AST and DINOv2 revision are unchanged
  from commit `67d7218`; it remains independent of official Overall. Tests verify
  optional T-DINO, teacher invalidation, 0–1 JSON and ×100 CSV reporting.

- Full-run decoding regression: `action_reference/015` exposed the upstream fallback's
  removed FFmpeg `-vsync 0` option. Replacing it with `-fps_mode passthrough` restores
  the same ten reference/generated display-frame pairs on compute node compute node.
  This one command-syntax adaptation is recorded in `official/source.json`; no
  frame-index, prompt, checklist or scoring changes were made. Evidence:
  `runs/ref2va_official_813_20261121/ffmpeg_regression.json`.

Local evidence is retained under `runs/official_alignment_20261121/` (gitignored).
CPU/API checks used allocation 595028, compute node; final wheel/distributed checks
used allocation 595091, compute node. At the end of these engineering checks, no complete 813-case API/GPU re-evaluation
had started. Subsequently, all three existing model sample sets were re-evaluated;
see `runs/ref2va_official_813_20261121_v2/RESULTS.md` for scores, coverage and job IDs.
Historical reports remain separate.

CUDA validation passed on three real candidates (`character/001`,
`action_reference/001`, `rough_storyboard/001`):

- Job 595277, compute node: Technical and Aesthetic adapter scores and sampled indices
  exactly match the pristine official functions. T-DINO self-comparisons are all
  1.0; these check scorer execution, not model quality. The job then failed during
  Physics service startup, leaving the three successful metric receipts intact.
- Job 595311, compute node: the real UnifiedReward Qwen3.5 9B service scored all three
  candidates through both the adapter and pristine official Physics implementation.
  Raw scores match exactly: `3.0785999298095703`, `3.77839994430542`, `3.0499`.
  The job completed with exit code 0 in 3m54s. Worker/protocol hashes in all four
  metric receipts match the validated source.
- Both used `-N 1-9`, five minutes; Slurm allocated one node to each. The initial
  fixed-node requests were cancelled before execution. Physics retries 595305,
  595306, 595308 and 595309 diagnosed environment startup/compilation failures;
  they did not change benchmark scoring code. The working validation server used
  a short node-local `TMPDIR`, an explicit CUDA toolkit path, FlashAttention for
  text/vision attention, and `VLLM_USE_FLASHINFER_SAMPLER=0`. This avoids this
  environment's mixed CUDA 13.2 compiler/13.0 runtime headers and the long Unix
  socket path. Greedy decoding was fixed on the validation server so repeat calls
  are comparable; the adapter sends the unchanged official HTTP payload.

GPU receipts and per-role logs are under `runs/official_alignment_20261121/gpu/`.
Server shutdown logs can include engine termination messages after all comparisons
finish; the metric receipt and Slurm exit status record successful completion.

---

> Historical evidence for the pre-0.2 generated-checklist protocol. It does not validate
> the official-checklist protocol introduced in 0.2. Run the current tests separately.

# Engineering validation — 2026-11-20

This validates the interface and scorer execution, not model generation quality.
All 813 original cases use their real, ordered OmniVBench references and original
judge instructions. A single arbitrary 768×1344, 124-frame, 24-fps video with audio
is mapped to all candidate paths and all teacher paths. No model NFE is claimed.
Consequently T-DINO self-comparison is uninformative as a quality score.

- Real DOVER++ technical: 813/813 cases.
- Real Aesthetic V2.5: 813/813 cases.
- Real UnifiedReward Qwen3-VL 8B physics: 813/813 cases.
- Real Gemini checklist + RF/IR/VQ judging: 813/813 cases.
- Real DINOv2 teacher comparison: 813/813 cases.
- Eleven unit/integration tests, including parity with the verbatim released
  aggregator for all table metrics and 1,000-draw bootstrap intervals.
- Two-rank Gloo smoke: collection and cross-rank error propagation.
- FAR integration: 23 H3 sampling/pipeline/training regression tests, including
  native reference-conditioned sampling with a tiny transformer, measured four
  forwards, receipt reuse and modified-output rejection.
- Final real-run collection passed twice with identical reports; RF/IR item
  coverage is complete. Scores outside the GPU predictors' nominal ranges follow
  the released min-max/clipping behavior. Final verification job: 592040.
- Wheel builds without scorer dependencies or private runtime/media/credentials.

The real scoring jobs were 592016 (GPU) and 592022 (API). GPU execution used
GB200 nodes and cached, pinned model revisions. The raw run began before the
new upstream aggregator was published: prompts/ranges were unchanged, but that
initial API executor placed media before its prompt and reduced the candidate
video for API transport. The current executor follows the newly released request
ordering and passes the full candidate video. This engineering fixture therefore
does not claim reproduction of the upstream reported evaluation.

Collection uses the aggregation released in upstream commit
`a5bf9931543e77901ec00e4d0b9d2edda534c793`. Reports preserve the original raw-score
manifest and signature alongside the current aggregation protocol/source hashes.
All reports for this fixture explicitly have `evaluation_mode=pipeline_validation`
and `benchmark_complete=false`. Raw responses, usage, frozen checklists, per-case
scores, runtime and model/environment receipts remain local under ignored `runs/`.

## Interface simplification

The original real-run artifacts above are historical evidence. The current FAR
adapter follows VABench: it passes video/output directories and a model label.
Native generation no longer writes generation receipts or generation-config
files and no longer hooks model forwards to count NFE. The library loads records
internally, uses cache defaults without a mandatory runtime JSON and fingerprints
T-DINO teachers separately from API/Auto scores. Regression tests now cover
direct video scoring, metric-specific dependencies and teacher cache invalidation.

## anyflow2-rubric-v1 integration (2026-11-22)

The explicit v1 protocol freezes Gemini 4 Argon, original RF/IR rubric text,
semantic output contracts and deterministic mappings. The legacy default
continues to use numeric Gemini 3.5 answers and full reference media.

- Slurm 596830, compute node: 25 unit/integration tests passed, including the
  legacy suite, categorical schema/mapping, same-run resume, malformed-output
  retry, category/score tampering rejection, metadata windows and protocol
  isolation.
- Slurm 596831, compute node: the public `Ref2VABench.evaluate` API, its worker
  subprocesses and collection completed 15 selected cases × two candidates ×
  RF/IR: 60 successful dimensions, exactly 60 API attempts, no retries. The
  selection is the previous 12 IR review cases plus three RF examples.
- Evidence audit: 36 reference-window checks passed; all 636 generated JPEG
  entries across RF/IR matched the original scoring records byte-for-byte.
  Reference-video sampling is intentionally different where metadata crops it.

The live results and scripts are retained in the FAR workspace under
`results/compare/anyflow2_rubric_v1_validation_20261122T150442Z/`. The
`comparison.json` file records old and v1 per-case RF/IR values; the lazy
review page is `preview/preview_lazy.html`. This is diagnostic coverage, not
a full 813-case benchmark or a guarantee of judge accuracy/repeatability.
VQ and T-DINO were not rerun.
