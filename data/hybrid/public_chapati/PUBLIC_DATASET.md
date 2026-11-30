# Public detector dataset candidate selected for GheeVision

**Dataset:** SOHL Multi-Dish Indian Food Detection Dataset  
**Repository:** https://huggingface.co/datasets/SohlHealth/sohl-multidish-yolo-dataset  
**License shown on dataset card:** MIT  
**Dataset card statistics:** 377 annotated plate images, 16 classes, YOLO image/label format.  
**Relevant class:** ID `0`, `bread_or_Roti_naan` (chapati, naan, roti, paratha and other Indian breads).

This public source is used only for detecting/localizing bread-like objects in mixed
thali images. It does **not** contain ghee application labels and must never be used
to infer the four ghee classes. The class combines several breads, so detector
predictions should be described as `bread_or_roti_naan`, not chapati-only.

## Download and prepare

```bash
pip install huggingface_hub
python scripts/download_public_detector_dataset.py
```

The script downloads the dataset on the user's machine, keeps only bounding boxes
for class 0, remaps them to a single class, and creates deterministic train/val/test
folders. Review the upstream license and attribution requirements before commercial
or redistributed use. The source images are not bundled in this ZIP because this
execution environment has no external network access.

Dataset card: https://huggingface.co/datasets/SohlHealth/sohl-multidish-yolo-dataset
