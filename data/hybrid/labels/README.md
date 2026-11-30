# Verified label protocol

Copy `verified_ghee_labels_TEMPLATE.csv` to `verified_ghee_labels.csv`.
Allowed categories: `no_ghee`, `light`, `moderate`, `heavy`. `verified` must be
`true`. `capture_group` identifies the independent chapati or capture session/batch
so related images cannot leak across splits. `source_type` for this classifier must
be `own_capture`. Public generic chapati images belong to the detector stream.
Do not infer ghee category from filenames or legacy CSV rows: those labels are
unverified and many rows are augmentation metadata.
