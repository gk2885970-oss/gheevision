# Dataset policy and label protocol

## Label definitions (operational visual categories)
- `no_ghee`: no intentional ghee application; no obvious oily sheen.
- `light`: small/localised visible sheen.
- `moderate`: clearly visible sheen across a meaningful surface area.
- `heavy`: strong sheen or visible surface deposits.

These are visual labels. For controlled data collection, record the measured ghee applied (grams), chapati size/weight, capture time after application, lighting, camera and session ID. Decide class thresholds from a written protocol before collecting the full dataset; do not infer exact gram quantities from RGB images.

## Capture guidance
- Capture one chapati per image, near top-down, in focus, with the whole surface visible.
- Vary phones, rooms, lighting and backgrounds intentionally.
- Avoid filters, portrait blur, screenshots and social-media recompression.
- Capture repeated conditions across all classes so the model cannot learn plate/background shortcuts.
- Keep a `session_id`/`batch_id` record. Group related captures in one split.

## Split and leakage
Keep original photographs only in source folders. Split by capture session/batch where possible, not by augmented filename. Apply augmentation to training batches only. Validation and test remain untouched originals. Never report training accuracy as final model performance.
