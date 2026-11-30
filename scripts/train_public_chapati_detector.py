#!/usr/bin/env python3
"""Train a broad bread_or_roti_naan detector from the prepared public dataset."""
import argparse
from pathlib import Path
from ultralytics import YOLO

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=Path('data/hybrid/public_chapati/yolo_dataset/dataset.yaml'))
    ap.add_argument('--weights', default='yolov8n.pt')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=8)
    args = ap.parse_args()
    if not args.data.is_file():
        raise SystemExit(f'Missing {args.data}. Run scripts/download_public_detector_dataset.py first.')
    model = YOLO(args.weights)
    result = model.train(data=str(args.data), epochs=args.epochs, imgsz=args.imgsz,
                         batch=args.batch, project='runs/detect', name='gheevision_bread_localizer',
                         patience=15, seed=42)
    best = Path(result.save_dir) / 'weights' / 'best.pt'
    if not best.is_file():
        raise SystemExit(f'Training finished but best checkpoint not found: {best}')
    best_model = YOLO(str(best))
    metrics = best_model.val(data=str(args.data), split='test', imgsz=args.imgsz)
    print(f'Best detector weights: {best}')
    print('Test metrics:', metrics.results_dict)
    print('Reminder: this is a bread_or_roti_naan detector, not a ghee-amount model.')

if __name__ == '__main__':
    main()
