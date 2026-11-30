#!/usr/bin/env python3
"""Download and prepare SOHL public multi-dish dataset for chapati-like detection.
Requires network access on the user's machine: pip install huggingface_hub.
Only class 0 (bread_or_Roti_naan) is retained and remapped to detector class 0.
"""
from pathlib import Path
import argparse, random, shutil
from huggingface_hub import snapshot_download

REPO_ID = "SohlHealth/sohl-multidish-yolo-dataset"
CLASS_ID = 0  # bread_or_Roti_naan: chapati, naan, roti, paratha and similar breads
EXTS = {".jpg", ".jpeg", ".png", ".webp"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path("data/hybrid/public_chapati/source_dataset"))
    ap.add_argument("--out", type=Path, default=Path("data/hybrid/public_chapati/yolo_dataset"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    src = Path(snapshot_download(repo_id=REPO_ID, repo_type="dataset", local_dir=args.cache_dir))
    image_root = src / "images"
    label_root = src / "labels"
    if not image_root.is_dir() or not label_root.is_dir():
        raise SystemExit(f"Expected images/ and labels/ in downloaded dataset: {src}")
    pairs = []
    for image in sorted(p for p in image_root.rglob("*") if p.is_file() and p.suffix.lower() in EXTS):
        label = label_root / f"{image.stem}.txt"
        if not label.is_file():
            continue
        kept = []
        for line in label.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                raise SystemExit(f"Invalid YOLO label row in {label}: {line}")
            cls = int(parts[0])
            vals = [float(x) for x in parts[1:]]
            if any(v < 0 or v > 1 for v in vals) or vals[2] <= 0 or vals[3] <= 0:
                raise SystemExit(f"Invalid normalized bounding box in {label}: {line}")
            if cls == CLASS_ID:
                kept.append("0 " + " ".join(parts[1:]))
        if kept:
            pairs.append((image, kept))
    if len(pairs) < 10:
        raise SystemExit(f"Only {len(pairs)} images contain class 0. Refusing to create tiny detector split.")
    random.Random(args.seed).shuffle(pairs)
    n = len(pairs)
    n_train = max(1, round(n * .70))
    n_val = max(1, round(n * .15))
    splits = {"train": pairs[:n_train], "val": pairs[n_train:n_train+n_val], "test": pairs[n_train+n_val:]}
    if args.out.exists():
        shutil.rmtree(args.out)
    for split, items in splits.items():
        for image, rows in items:
            (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
            (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, args.out / "images" / split / image.name)
            (args.out / "labels" / split / f"{image.stem}.txt").write_text("\n".join(rows) + "\n")
    (args.out / "dataset.yaml").write_text(
        f"path: {args.out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: bread_or_roti_naan\n",
        encoding="utf-8",
    )
    print(f"Prepared {n} images containing bread_or_Roti_naan: " + ", ".join(f"{k}={len(v)}" for k,v in splits.items()))
    print("Note: class includes chapati, naan, roti and paratha; it is not chapati-only.")

if __name__ == "__main__":
    main()
