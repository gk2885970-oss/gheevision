# GheeVision hybrid dataset rebuild

## What hybrid means here
1. **Public chapati/roti stream:** legally reusable public images with provenance
   and human-checked bounding boxes. This supports generic chapati/roti localization.
2. **GheeVision-owned stream:** controlled photographs with verified ghee labels.
   This trains/evaluates the four-class visible-application classifier.
3. **Legacy images:** five original JPGs from the supplied archive remain in
   `data/raw_unverified/`; they are not silently promoted to verified training data.

A generic public chapati photo cannot tell whether zero, light, moderate or heavy
ghee was applied. Only use public data for ghee classification if the original
 source provides trustworthy sample-specific ghee application records and its
 license permits the use. Otherwise it belongs only in generic detection.

## Existing archive audit
The legacy CSV has 1,462 rows: 15 marked original and 1,447 marked augmented.
It has 200 no_ghee, 300 light, 500 moderate and 462 heavy rows overall. The
15 original-row class distribution is 2, 3, 5 and 5. Only five image files are
included in the supplied Professional archive. Metadata counts are not image
counts and augmented rows are not independent samples. Legacy labels remain
unverified until reviewed against capture records.

## Public source selected
The selected candidate is SOHL Multi-Dish Indian Food Detection Dataset (MIT license
on its Hugging Face dataset card): 377 YOLO-annotated Indian meal images. Its class
0 is `bread_or_Roti_naan` and combines chapati, naan, roti and paratha; it is suitable
for a broad bread-localization step, not a chapati-only or ghee-amount classifier.
See `data/hybrid/public_chapati/PUBLIC_DATASET.md`.

## Workflow
1. Run ``pip install -r scripts/requirements-data.txt` and then run
   `python scripts/download_public_detector_dataset.py`; it downloads and prepares the public detector stream.
2. Add any further licensed public images and YOLO labels under
   `data/hybrid/public_chapati/source_files/`; complete the provenance manifest.
3. Run `scripts/import_public_chapati.py` only if you have additional licensed
   sources in the manual manifest; the SOHL download script handles its own import.
4. Optionally train the generic bread localizer with
   `pip install -r scripts/requirements-detector.txt` and
   `python scripts/train_public_chapati_detector.py`. This detector is not yet wired
   into the FastAPI inference endpoint.
5. Capture controlled GheeVision images into `data/hybrid/own_ghee_images/`.
6. Fill `data/hybrid/labels/verified_ghee_labels.csv` with human-verified classes,
   `capture_group` (unique physical chapati/sample ID), annotator, application method
   and measured grams where available.
7. Run `python scripts/prepare_hybrid_classifier.py`. It rejects unverified rows,
   missing images, invalid classes and too few independent groups. Groups stay intact.
8. Run `python backend/training/train_classifier.py`. Augmentation is online and
   training-only; validation/test images remain unaugmented.
9. Review the held-out test report and test on a separate real-world capture session.

## Commands
```bash
python scripts/audit_metadata.py
python scripts/validate_images.py data/raw_unverified
python scripts/download_public_detector_dataset.py
python scripts/train_public_chapati_detector.py
python scripts/prepare_hybrid_classifier.py
python backend/training/train_classifier.py
```

## Current readiness
The rebuild kit is pipeline-ready, not model-ready. No new verified ghee-level
images were supplied. A suitable public detector dataset is identified in
`data/hybrid/public_chapati/PUBLIC_DATASET.md`, but it is not bundled because
this environment cannot download external files, so the model remains
disabled until those inputs are collected and independently checked.
