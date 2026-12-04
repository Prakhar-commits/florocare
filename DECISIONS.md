# DECISIONS

## Research (section 2)
| # | Finding | Result |
|---|---|---|
| R1 | Roboflow Universe has suitable sets (e.g. "Wound Assessment", "wound v2", CC BY 4.0) **but downloading needs an API key I don't have**. Used Hugging Face `rupeshsah/wound` (Apache-2.0, 1,564 PNG 350x350, 10 classes incl. Normal). 410 acute (abrasion/bruise/burn/cut/laceration) + 52 normal. | Licence OK. After dedupe: 462 -> 447 usable; **only 399 kept with masks/negatives** (>=300 passes). Fallback taken. |
| R2 | The set has **image-level labels only - no masks, no boxes**. Fallback: pseudo-masks = skin/wound colour-outlier blob (centre-weighted, border-rejecting) -> SAM 2.1-B box prompt -> keep if IoU(SAM, blob) >= **0.5** (relaxed from 0.6 for yield) and mask not touching the frame. | Hand check of 30 overlays: **~20/30 (67%) clean**. Label noise caps E1; a Roboflow key would give real masks. |
| R3 | ultralytics 8.4.225, `yolo11n-seg.pt` loads (task=segment). | Pass |
| R4 | AZH / FUSeg / Medetec not fetched (not needed for MVP; clinical feet/chronic ulcers = domain gap vs arm cuts). | Note only |
| R5 | mediapipe 1.2.3 has **no legacy `mp.solutions`**; used Tasks API `PoseLandmarker` (lite model, landmarks 13/14 elbow, 15/16 wrist). | Pass; falls back to skin-PCA |

## Choices
- **Single class `wound`** (type kept in manifest for per-type reporting): ~350 images is too few for 5 classes.
- **Domain-gap fix**: first model trained on close-ups fired on a couch and a tattoo. Added `train/synth.py`: wound regions seamless-cloned onto real arm/tattoo backgrounds (3 per train image) + tattoo/non-arm scenes as negatives (train split only; backgrounds de-duplicated vs eval negatives by dHash <=8, but same-source series could still leak - caveat).
- Epochs 60 (not 100) for time; patience 20; degrees=30.
- **detect.conf = 0.3** chosen by max mask-F1 on val (`evals/conf_sweep.json`, val is only 33 images so the F1 curve is flat/noisy). Final model = 2nd synthetic round: 5 composites per train image with wounds at 4-35% of the frame, flips/rot90, 60 epochs.
- Skin region is grown from the colour of a ring around the wound; PCA elongation threshold 1.3. Lighting is computed on a <=192 px copy (full-res inpaint made renders take minutes).
- Known weakness (not fixed): the strip must cover the wound x1.25 in both directions, so band-aids come out much larger than the wound (E10 scale rating 1-2). A squarer pad or 'aligned' rule when it needs less area would help.
- ruff: E501/B905 ignored (long report-template lines); everything else clean.
- Golden set: only **8 images / 10 wounds** hand-labelled (boxes+arm axes by me, SAM refines the edge, overlays checked). Dropped g06 (diffuse burn) and g07 (SAM returned a box). 7/8 are bruises: wound-type variety comes from the held-out test split (pseudo-GT).
- No-wound set: 30 CC-licensed Wikimedia Commons arm photos (tattoos, watches, bare arms) + held-out HF "normal" skin.
- Many variance rows lack real data (V13 partly hidden: none). Reported as not covered, not faked.
- `INTER_AREA` is not supported by `warpAffine`; the asset is drawn supersampled and area-downscaled to its final size, then rotated with bilinear.
- Extra modules beyond the plan layout: `pose.py`, `viz.py`, `evals/{data,metrics}.py`, `train/{download,synth,tune_conf}.py`.
- pytest 9.2.0 crashed internally; pinned 8.3.5. Run the package without `python -I` (isolated mode hides the local package).
- Arm-width cap uses a YCrCb skin mask; E6 uses the same mask function (not independent).
- Skin PCA is ignored when skin fills >85% of the frame or is not elongated -> wound's own axis.
- E10 realism is rated by Claude as LLM judge from the fixed rubric, not by a human.

## Update: wseg added (final model)
- Searched Hugging Face for masked wound data: `subbareddyoota/wseg_dataset` (2,686 AZH chronic-wound images + human masks, **CC BY-NC 4.0 = non-commercial**) was the only suitable one; `makhresearch/skin-lesion-segmentation-classification` is moles/melanoma (not wounds). Added 620 wseg images (500/60/60, dHash-deduped; AZH has repeat shots of the same wound so some split leakage is possible) + 1 composite each. The final weights are therefore **non-commercial-licensed**.
- Retrained 35 epochs; conf 0.2 from val F1 (val now mixes wseg, so F1 is lower and not comparable to before).
- Effect (vs previous model): E2 0.38->0.42, E4 25%->38%, E5 0->50% (n=4) improved; E3 6.7%->10%, E6 9.6%->13.5%, E8 75%->60%, E1 0.56->0.51 got worse (E1 test set changed: now includes 60 wseg ulcer images, so not comparable). Net: not a clear win; chronic-ulcer masks do not transfer cleanly to arm cuts/bruises. Previous weights kept as `models/wound_seg_v3_backup.pt`.

## Update: root-cause fixes after the wseg retrain
Diagnosis from `evals/records.json`: (1) geometry - a fixed 0.32-aspect strip needs length ~4.9x the wound width for its pad to cover a round wound, so it exceeded the arm-width cap and fell through to tiling (tiles are perpendicular to the *wound*, which broke E5/E8 and looked unnatural); (2) false alarms were off-skin blobs (clothing, dark-red background); (3) skin-PCA axis was pulled ~30deg by skin-coloured clothing far from the wound.
- **Variable strip width**: the strip may widen up to aspect 0.6 (a wider patch) before the coverage rule tries aligning/tiling (`geometry.max_aspect`).
- **Skin gate**: drop detections whose surrounding ring is <50% skin-coloured (`detect.min_ring_skin`). A wound sits on skin.
- **Local arm axis**: skin PCA is Gaussian-weighted around the wound (sigma = 25% of image size). Not tuned on golden; one fixed principled value.
- **n30 removed from negatives**: on inspection it shows real scabs/healing lesion - my labelling error, so the detection was correct. E3 now has n=29 (< plan's 30).
- Effect: E3 10%->0%, E5 50%->75% (median err 12.7->9.7deg), E6 13.5%->11.6%, E8 60%->68%, CPU p50 140->~115 ms; E2/E4 unchanged (detection-limited). Remaining E8 failures are mostly g11, where the detector fires on the wrong spot.
- Still open (needs data/training, not geometry): recall on noisy/bright images (noise sigma15: 0/8 detected), big diffuse ulcer in g11 missed, broad bruises on narrow arms still tile.
- E10 re-rated on the current outputs (5 images).

## Update: Roboflow data (final training set)
- With an API key, R1/R2 now **pass**: `capstone-unqay/wound-assessment` (CC BY 4.0, instance segmentation, 2,927 images, real polygons). Fetched with `train/roboflow_fetch.py` (key from env `ROBOFLOW_API_KEY`, never written to disk).
- Used **version 7**, not 8: v8 is grayscale + histogram-equalised with 7x augmentation copies (colour is a key wound cue). v7 = colour, no augmentation, stretched to 640x640.
- Classes: Abrasion/Avulsion/Bite/Bruise/Burn/Cuts/Incision/Laceration/Puncture (acute) + Pressure/Venous (chronic) -> single `wound`; Skin/Hand/Feet/Face/Ear/Bandage region labels dropped. Roboflow's own split kept. ~50% chronic, so a domain gap remains for those.
- **Leakage check**: 8 Roboflow images matched golden/negative eval photos by dHash and were removed from all splits.
- Dropped the HF pseudo-mask set and wseg from training (noisy / non-commercial). Weights are CC BY-compatible again.
- Composites: 1 per acute train image (none for chronic); 30% get Gaussian noise (sigma 5-20), 20% JPEG q25-60 (eval showed 0/8 detected under noise).
- E1 now uses Roboflow's test split (343 images, real masks): not comparable with earlier E1 (pseudo-labels).
- 40 epochs, patience 15.

## Update: silhouette clipping + gallery
- E6 diagnosis: placements genuinely overhung the arm outline (strip centred on an off-centre wound, cap = 1.1x arm width). A real band-aid wraps round the limb, so the renderer now clips the strip alpha to the hole-filled arm silhouette (only when an arm axis was found: pose/skin_pca). E6 now measures the **rendered alpha** (plan wording) instead of the strip rectangle. E6 15.4% -> 7.8%.
- Gallery now prefers a different base image per variance row (it was showing g02 everywhere).
- E10 re-rated on 6 varied current outputs (mean is lower than the previous, less varied set).
- Remaining visible problems: large/diffuse wounds still produce 2-3 stacked strips; when no arm axis is found (wound_axis fallback) nothing is clipped and big patches can spill off the limb.

## Update: post-review fixes (no retraining)
Diagnosis by re-running the golden set at conf 0.01: the "not detected" goldens were mostly **found by the model and then thrown away**.
- **Skin gate rejected pale skin**: `skin_cr` floor 133 (the Chai-Ngan box) excluded type I-II skin at Cr ~131 -> g01 (conf 0.53, Dice 0.85) was dropped by the ring gate (0.48 < 0.5). Floor lowered to **129** (just above neutral 128) - only Cr; widening Cb too let n01 through (ring 0.05 -> 0.57), so it was not done. Negatives' ring fractions barely move (n01 0.05->0.13, n14 0.00->0.01); E3 unchanged.
- **Tiles followed the wound, not the arm** (flagged above, never fixed): when one strip could not cover, tiles were laid across the *wound*, so a rotated copy that fit one arm-perpendicular strip jumped ~25deg (E8 failures on g02). Tiles now lie across the arm, stacked along it; wound-relative tiles remain as a later fallback, so coverage cannot drop. No change when no arm axis is found (arm angle = wound angle).
- **No arm axis -> aligned first**: with `wound_axis`, "perpendicular" just meant "across the wound" and turned g01's long bruise into a frame-sized vertical patch. Aligned is now tried first in that case.
- **Wound angle from moments, not minAreaRect**: minAreaRect minimises box area, and on blobby bruise outlines it snapped to 0/90deg (g01 rotated 15deg still read 0deg). `wound_rect` now uses the principal axis of the blob's second moments; every detected golden stays within 5deg under 15/45/90deg rotation.
- **V13 covered synthetically**: `make_variants.occlude` hides 40% of the largest wound with a fabric-coloured patch; GT = visible part. Synthetic only.
- **`train/tune_conf.py` bug**: it swept `conf=` and read `seg.mp/mr`, but ultralytics reports those at the curve's own max-F1 point, which is why every conf <= 0.2 gave identical P/R. Now one val pass at conf 0.01 and the max of the F1-vs-confidence curve. Re-run on the Roboflow v7 val split: the curve now really varies (R 0.82 @0.05 -> 0.38 @0.6) and peaks at **conf 0.28** (F1 0.715 vs 0.710 @0.25: flat, but it is what the val procedure picks, so it was kept). g04 (0.18-0.20) and g09 (0.12) sit below it; lowering conf to rescue them would be tuning on the golden set, so it was not done.
- Evals/gallery/report now also run without `data/yolo_rf` (skip E1 + test split; E1 is then carried over from the last full run and flagged `carried_over`, valid only while the weights are unchanged). The committed results are a full run with the Roboflow data.
- Effect (full run with the Roboflow data, CPU laptop, conf 0.28): E2 0.456->0.562, E4 50%->62.5%, E5 median err 13.1->10.9deg (frac unchanged 75%), E8 0.84->0.867 (all 4 remaining misses are g08, where the detector fires on the wrong region and rotated copies are not detected), E1/E3/E6/E7 unchanged and passing, E9 CPU p50 232 ms (pass). At conf 0.25 E8 was 0.90 on golden-only runs; the val-chosen 0.28 drops g08_V3_90deg (conf 0.272) - kept, since moving conf for E8 would be tuning on the eval set.
- E9 is noisy on a GPU-less laptop (175-453 ms p50 across runs, worst at the end of a long eval when throttled); a same-machine bench showed this code is not slower than the previous one.
- **E10 not re-rated**: ratings in `evals/e10_ratings.csv` are from the previous code. Visible changes on those 6 images are small (g02 tiles now across the arm; g04_V3_15deg aligned with the bruise instead of spilling). Oversized patches and stacked strips on g08 remain.
