# Public chapati / roti images (hybrid stream)

This stream is for **chapati/roti localization or generic food pretraining only**.
A public image that merely shows a chapati does not reveal how many grams of ghee
were applied. Do not assign `no_ghee`, `light`, `moderate`, or `heavy` from visual
guesswork. Ghee-level classification must use separately verified, controlled
GheeVision captures in `data/hybrid/own_ghee_images/`.

## Import requirements
- Record exact dataset name, source URL, license and attribution in the manifest.
- Use only images whose license permits intended research/deployment use.
- For object detection, provide YOLO label text files with normalized
  `class_id x_center y_center width height` values (0..1).
- Set `verified=true` only after checking source, license, image and box.
- Import copies files; it does not scrape websites or bypass access controls.

Copy the template to `public_image_manifest.csv`, add actual records, then run:
`python scripts/import_public_chapati.py --manifest data/hybrid/public_chapati/public_image_manifest.csv`

Public data is intentionally separate from the four-class ghee classifier.
