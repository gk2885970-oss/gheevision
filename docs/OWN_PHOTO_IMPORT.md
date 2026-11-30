# User-owned visual Ghee dataset import

Imported 64 original JPG photographs from the user-supplied `ghee_images_only.zip`. Their existing image-level visual labels were carried over unchanged from `labels.csv`.

## Class counts

| Class | Images |
|---|---:|
| no_ghee | 37 |
| light | 4 |
| moderate | 15 |
| heavy | 8 |
| **Total** | **64** |

Images are stored in `data/hybrid/own_ghee_images/`. The original two-column labels are preserved in `data/hybrid/labels/imported_visual_labels.csv`; the training manifest is `data/hybrid/labels/verified_ghee_labels.csv`.

## Capture grouping and training gate

Three visually related pairs were conservatively assigned shared capture groups to reduce leakage between train/validation/test: `517894ef` + `65e99e54`, `6f3cea4d` + `dd88b083`, and `8b4b39ed` + `d8bc9907`. The remaining photographs have provisional individual groups. Confirm that no other images are different views of the same physical meal/chapati or capture session; if they are, give them the same `capture_group`.

After grouping, the light class has only three independent-looking groups. `scripts/prepare_hybrid_classifier.py` requires at least four independent capture groups per class, so it will intentionally stop until at least one additional independent light-class photograph is added. Four groups is only a technical minimum, not a statistically strong dataset. The current class imbalance (37/4/15/8) also means the first model should be treated as a pilot, not a reliable production estimator.

## Important scope

These are meal/thali photographs, not all tight single-chapati close-ups. The imported labels represent the user's visual category judgments. The current classifier is image-level; it does not measure grams of ghee absorbed. For stronger results, add consistent close-up images of the target roti/chapati and keep lighting/background variation balanced across all four classes.
