# Gemini 4 protocol validation

## anyflow2-rubric-v1 integration (2026-11-22)

The v1 protocol freezes Gemini 4 Argon, original RF/IR rubric text,
semantic output contracts and deterministic mappings. It is now the default.
The following records describe the original Gemini 4 validation, before the
endpoint configuration was made provider-independent.

- Validation run 596830: 25 unit/integration tests passed, including the
  legacy suite, categorical schema/mapping, same-run resume, malformed-output
  retry, category/score tampering rejection, metadata windows and protocol
  isolation.
- Validation run 596831: the public `Ref2VABench.evaluate` API, its worker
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

## Provider-independent Gemini 4 default

Version 0.3.1 makes `anyflow2-rubric-v1` the default, using Gemini 4 Argon.
The rewrite/review example also selects Gemini 4. Service endpoints and keys
are supplied by the caller; the package contains no deployment address.
The frozen categorical rubric and score mapping are unchanged.

All 26 unit/integration tests and the two-rank collection/failure-propagation
check passed. Requests in these tests are mocked. No new live API evaluation
was performed for this endpoint/default configuration change.
