# Wound -> Band-Aid

Finds a wound on an arm photo and draws a band-aid on it. **Demo only - not a medical device.
It never diagnoses anything. Consult a clinician for any real wound.**

## Setup (3 commands)
```
python -m venv .venv && .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # or CPU build
pip install -r requirements.txt
```
Weights are included: `models/wound_seg.pt` (fine-tuned YOLO11n-seg, ~6 MB) and `models/pose_landmarker_lite.task`
(MediaPipe; optional - falls back to skin-PCA if missing). SAM 2 (`models/sam2.1_b.pt`) is only needed to relabel the golden set and auto-downloads.

## Use
```
python -m bandaid.cli photo.jpg -o out/          # -> out/photo_compare.jpg + out/photo.json
python -m bandaid.cli photo.jpg --save-result    # also the band-aid image alone (+ disclaimer strip)
```
No wound found => the image is returned unchanged with status `NO_WOUND`.

## Rebuild everything
```
$env:ROBOFLOW_API_KEY="<your key>"   # PowerShell; never commit it
python train/roboflow_fetch.py capstone-unqay/wound-assessment 7 data/raw/rf_v7
python train/prepare_rf.py ; python train/synth.py
python train/train.py ; python train/tune_conf.py
python -m evals.run_evals --all ; python report/build_report.py ; python video/make_demo.py
pytest evals -q ; ruff check .
```
Evals without the Roboflow data: `python -m evals.run_evals --all` still runs (golden, negatives, variants);
E1 and the test split are skipped and E1 is carried over from the last full run (marked in the report).

See `DECISIONS.md` for every choice/fallback and `report/TEST_REPORT.md` for results.
