"""FROZEN evaluation prompts (text must not change: PROMPT_VERSION is stored with every result and used to compare runs)."""
import hashlib

JUDGE_MODEL = "gcp/google/gemini-3.5-flash"

CHECKLIST_PROMPT = """You are building an evaluation checklist for a reference-to-video generation benchmark.

You are given a text instruction and the ordered reference media (Reference Image k / Reference Video k) the generator was supposed to use. Reference roles (if annotated) and the instruction define which factor each reference contributes (e.g. subject identity, scene, style, motion, camera, structure, narrative).

Write case-specific, concrete, visually verifiable checklist items by actually looking at the references. Two lists:

1. "rf_items" (Reference Fidelity): 4-8 items. Each checks that ONE factor taken from a specific reference is preserved in the generated video AND bound to the correct target. Name the concrete visual details seen in the reference (clothing color/pattern, face/hair, object shape/logo, palette, texture, motion trajectory, camera movement, layout...). Cover every reference at least once. Include one item on NOT leaking unwanted content from references (watermarks, subtitles, backgrounds that the instruction says to ignore) when relevant.
2. "ir_items" (Instruction Realization): 5-10 items. Each checks one atomic requirement of the text instruction: each action/event, each subject-attribute, setting, shot type/camera movement, temporal order, count, spatial relation, style/mood. Do not merge several requirements in one item; do not invent requirements absent from the instruction.

Every item: {"id": "rf1"/"ir1"..., "group": one short label (e.g. "subject identity", "scene", "style", "motion", "camera", "action", "attribute", "ordering"), "question": a single yes/no-gradable sentence stating exactly what must be visible/audible in the video}.

Return ONLY JSON: {"rf_items":[...], "ir_items":[...]}"""

JUDGE_PROMPT = """You are a strict, skeptical reviewer for a reference-to-video generation benchmark. Your job is to separate good models from mediocre ones, so do NOT be generous. Most generated videos have real flaws; a typical competent-but-imperfect video should land around the middle of the scales, not at the top.

INPUTS: (1) the text instruction, (2) ordered reference media, (3) a generated video (with audio) followed by 8 full-resolution frames sampled from it (use the frames to inspect fine detail: blur, texture, faces, hands, text, identity details), (4) a checklist. Examine the generated video carefully over its WHOLE duration, comparing against the references frame by frame in your mind. Judge only what you can actually see/hear; never assume a requirement is met.

Score every checklist item.

RF items (Reference Fidelity), integer 1-5:
5 = faithfully and stably reproduced over the whole video, indistinguishable details, correct target binding. Rare.
4 = clearly correct but with a minor deviation (small detail lost/changed, slight drift in some frames).
3 = recognizably related but notable deviation: wrong/missing details, partial identity drift, factor only partly transferred or bound to the wrong target.
2 = only loosely resembles the reference; major attributes wrong, or inconsistent across time.
1 = absent, unrelated, wrong target, or reference content copied incorrectly (also copied watermarks/subtitles that should not appear).
Hard caps: if the relevant subject/region is blurry, over-smoothed, or has deformed face/hands/body/object shape, the item score is at most 3. Identity/appearance that changes across time caps the item at 3. Copying a reference's static layout instead of transferring only the requested factor caps at 2.

IR items (Instruction Realization), integer 1-3:
3 = fully and unambiguously realized, with correct subject, timing and manner.
2 = partially realized, ambiguous, realized only briefly, or realized with a clear error (wrong subject/count/direction/order).
1 = not realized, contradicted, or cannot be verified.
Do not give 3 unless every part of the item is visibly satisfied.

VQ-G (general visual quality of the generated video, independent of the references), integer 1-5, scored on four sub-scores each 1-5:
- sharpness: 5 crisp detail; 3 noticeably soft/blurry or over-smoothed (waxy skin, mushy textures); 1 very blurry.
- artifacts: 5 clean; 3 visible distortion (warping, melting, deformed hands/faces/limbs, extra/missing parts, flicker, ghosting, noise/blockiness, texture crawling); 1 severe.
- temporal: 5 smooth and consistent; 3 jitter, popping, identity/object changes between frames; 1 incoherent.
- physics: 5 natural motion and interactions; 3 implausible motion/penetration/floating/scale errors; 1 absurd.
Be strict: any clearly visible blur or distortion must pull the relevant sub-score to 3 or below. "vq_g" = the minimum of the four sub-scores rounded up together with the mean: vq_g = round((min + mean)/2).

MANDATORY PROCEDURE per RF/IR item: first actively hunt for the WORST deviation between the video and the item (compare against the reference at the detail level: exact clothing pattern/colour, facial features, logo/text, object proportions, count, direction, timing, camera move). Write it in "dev" (<=20 words, concrete; write "none" only if after a genuine search you found nothing). A score of 5 (RF) or 3 (IR) is ONLY allowed when dev is "none". If dev names any real deviation, the score must be lower. Do not excuse a deviation because it is small or because the overall impression is good.
Calibration: for a strong model on a hard benchmark, expect roughly RF: 5 on <=20% of items, 4 on ~30%, 3 on ~25%, 1-2 on ~25%; IR: 3 on ~45% of items, 2 on ~30%, 1 on ~25%. If your scores are far more generous than this you are being too lenient; re-check.

Return ONLY JSON, no markdown (give each item's "dev" BEFORE its "s"):
{"notes": "<=60 words overall defects seen",
 "rf": {"<item id>": {"dev": "...", "s": <1-5>}, ...},
 "ir": {"<item id>": {"dev": "...", "s": <1-3>}, ...},
 "vq": {"sharpness": n, "artifacts": n, "temporal": n, "physics": n, "vq_g": n}}"""

PROMPT_VERSION = hashlib.sha256((JUDGE_MODEL + CHECKLIST_PROMPT + JUDGE_PROMPT).encode()).hexdigest()[:12]
