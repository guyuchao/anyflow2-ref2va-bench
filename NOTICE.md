# Provenance

The evaluation backend, RF/IR rubrics, criteria and questions derive from
wxliii/OmniVBench commit 83374978403b3b5e3289eca69ff1a39b56421f90.
Official code lives under `src/anyflow_ref2va_bench/official/engine/` and retains
its MIT license in `official/LICENSE`. Package adaptations change relative imports,
bundled annotation resource paths and the display-frame fallback command
(`fps_mode passthrough` replaces removed `vsync 0`); frame selection and scoring
functions are unchanged for the legacy protocol. The optional
`anyflow2-rubric-v1` adapter adds categorical RF/IR output and metadata reference
windows; it is a custom judging protocol rather than unchanged official scoring.
`official/source.json` records both upstream and packaged hashes.

Official questions and task annotations retain the benchmark resource terms in
`official/TERMS_OF_USE.md`. Reference media, fixed storyboard JPEGs, pretrained
weights and credentials are external resources, not bundled. Their upstream
terms and third-party notices apply separately. `official/vq_resources.json`
records the official VQ resource origins.

The surrounding model-independent API, organized-dataset adapter, distributed
controller, fingerprints and report wrapper are provided by this repository.
The legacy API judge is Gemini 3.5 Flash through a user-configured endpoint. The explicit
`anyflow2-rubric-v1` protocol uses Gemini 4 Argon. This chosen judge
is explicitly recorded and is not a claim of matching the paper's API service.

T-DINO retains the previous user's extension: DINOv2-base CLS cosine on sixteen
matched frames against supplied teacher videos. It is auxiliary and does not
enter official RF/IR/VQ/Overall scores. The original interface was derived from
songyiren725/Anyflow2-ref2va commit a5bf9931543e77901ec00e4d0b9d2edda534c793
(Apache-2.0); its judge, generated checklists, dual-VQ aggregation and frozen
min-max normalizers have been removed. The repository code outside the separately
licensed official backend retains the accompanying Apache-2.0 license.
