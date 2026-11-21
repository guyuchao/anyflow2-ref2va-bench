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
