#!/usr/bin/env python3
"""Prepare leakage-safe classifier splits from verified independent owned captures."""
import argparse,csv,json,random,shutil
from collections import Counter,defaultdict
from pathlib import Path
from PIL import Image
CLASSES=['no_ghee','light','moderate','heavy']

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--labels',type=Path,default=Path('data/hybrid/labels/verified_ghee_labels.csv'));ap.add_argument('--images',type=Path,default=Path('data/hybrid/own_ghee_images'));ap.add_argument('--out',type=Path,default=Path('data/prepared_classifier'));ap.add_argument('--seed',type=int,default=42);ap.add_argument('--train',type=float,default=.70);ap.add_argument('--val',type=float,default=.15);a=ap.parse_args()
 if not a.labels.is_file():raise SystemExit(f'Create verified label file first: {a.labels}')
 if a.train<=0 or a.val<=0 or a.train+a.val>=1:raise SystemExit('train and val fractions must be positive and sum to less than 1')
 with a.labels.open(newline='',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
 records=[]
 for r in rows:
  if r.get('verified','').strip().lower()!='true':continue
  if r.get('source_type','own_capture').strip()!='own_capture':raise SystemExit('Classifier labels must be own_capture; public generic images are not ghee-level labels.')
  name,cls,group=r.get('filename','').strip(),r.get('ghee_category','').strip(),r.get('capture_group','').strip()
  if cls not in CLASSES:raise SystemExit(f'Invalid class {cls!r} for {name}')
  if not name or not group:raise SystemExit(f'filename and capture_group are required: {r}')
  p=a.images/name
  if not p.is_file():raise SystemExit(f'Image missing: {p}')
  try:
   with Image.open(p) as im:im.verify()
  except Exception as e:raise SystemExit(f'Unreadable image {p}: {e}')
  records.append((p,cls,group))
 if not records:raise SystemExit('No verified labels found. Do not train on legacy synthetic metadata.')
 group_classes=defaultdict(set)
 for _,cls,g in records:group_classes[g].add(cls)
 if any(len(v)>1 for v in group_classes.values()):raise SystemExit('A capture_group contains multiple classes. Use distinct physical-sample groups.')
 by_class=defaultdict(list)
 for g,cs in group_classes.items():by_class[next(iter(cs))].append(g)
 counts={c:len(by_class[c]) for c in CLASSES}
 if any(counts[c]<3 for c in CLASSES):raise SystemExit(f'Need >=4 independent capture_groups per class for train/val/test. Current: {counts}')
 rng=random.Random(a.seed);assignment={}
 for cls,groups in by_class.items():
  rng.shuffle(groups);n=len(groups);nt=max(1,round(n*(1-a.train-a.val)));nv=max(1,round(n*a.val))
  if nt+nv>=n:nt,nv=1,1
  for g in groups[:nt]:assignment[g]='test'
  for g in groups[nt:nt+nv]:assignment[g]='val'
  for g in groups[nt+nv:]:assignment[g]='train'
 if a.out.exists():shutil.rmtree(a.out)
 counts_by_split={s:Counter() for s in ('train','val','test')}
 for p,cls,g in records:
  split=assignment[g];dest=a.out/split/cls/p.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest);counts_by_split[split][cls]+=1
 summary={s:dict(counts_by_split[s]) for s in counts_by_split}
 (a.out/'split_summary.json').write_text(json.dumps({'seed':a.seed,'split_counts':summary,'capture_groups_per_split':{s:sorted(g for g,sp in assignment.items() if sp==s) for s in ('train','val','test')},'augmentation_policy':'No offline augmentation; training-only online augmentation.'},indent=2))
 print(json.dumps(summary,indent=2));print('Prepared leakage-safe splits at',a.out)
if __name__=='__main__':main()
