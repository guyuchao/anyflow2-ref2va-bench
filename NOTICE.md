# Provenance

Derived from songyiren725/Anyflow2-ref2va, branch ref2va-data-release,
commit a5bf9931543e77901ec00e4d0b9d2edda534c793 (Apache-2.0).
The upstream LICENSE blob is identical to the accompanying LICENSE.

- vendor/aggregate.py is the verbatim released aggregation source, retained as historical provenance.
- vendor/prompts.py retains the released judge prompt; the generated-checklist prompt has been removed.
- vendor/common.py extracts upstream media presentation helpers (image/video resizing,
  reference labels, eight full-resolution generated frames).
- worker.py adapts vq_metrics.py and tdino.py into isolated callable workers.
- vq_ranges_frozen.json is copied verbatim from scripts/final_eval/vq_ranges_frozen.json.

New code supplies the model-independent API/CLI, records, full-coverage validation,
bundled official checklists, API executor, distributed controller, resume fingerprints and
dual-Overall aggregation. API normalization, group weighting, family weighting,
missing-score handling and bootstrap follow the newly published frozen aggregator.
The live executor validates complete responses more strictly; full reports require
813 cases rather than silently excluding failed cases. T-DINO JSON uses 0–1 and
the CSV displays 0–100. This package evaluates one supplied model run at a time;
it does not silently take an intersection across independent model reports.

Interface references: guyuchao/anyflow2-image-bench at
f87d1f588db2c29c0ad5d5e99c59108cff736c4a and guyuchao/anyflow2-t2va-bench at
2311513e6a3a8400dd078bde6b7a7034de5a4bfb.

This package is not the official OmniVBench evaluator. It now bundles the official manually verified 12,172-item inventory from
wxliii/OmniVBench commit 83374978403b3b5e3289eca69ff1a39b56421f90,
with original questions/criteria unchanged. See official/source.json and official/TERMS_OF_USE.md.
The resource terms apply to these annotations separately from the package code license.
Legacy generated checklists are not supported. Criterion/L2 labels are retained, but
scoring still uses equal criterion weighting until a separate aggregation change.
The bundled strict judge prompt, VQ range normalization and T-DINO are intentionally
retained to match the existing user's evaluation, rather than silently changing protocols.

Reference media, pretrained weights, credentials and generated outputs are not
included. Acquire each dependency under its own upstream terms. No API credentials
may be committed. Original source and model notices remain applicable.
