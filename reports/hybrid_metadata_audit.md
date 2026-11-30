# GheeVision legacy metadata audit

- Metadata rows: **1462**
- Rows marked original: **15**
- Rows marked augmented: **1447**
- Image files present by filename: **5**
- Missing referenced files: **1457**
- Actual image files in raw folder: **5**
- Exact duplicate-content groups: **0**

## Class counts in legacy CSV

| Class | All metadata rows | Rows marked original |
|---|---:|---:|
| no_ghee | 200 | 2 |
| light | 300 | 3 |
| moderate | 500 | 5 |
| heavy | 462 | 5 |

**Status: not training-ready.** The metadata rows do not prove the corresponding image files exist, and labels have not been independently verified against controlled ghee application records. Do not treat augmentation metadata as independent samples.

See `HYBRID_DATASET_REBUILD.md` for the recovery workflow.
