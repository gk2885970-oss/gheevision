#!/usr/bin/env python3
"""Import locally obtained, license-verified public chapati images + YOLO labels."""
import argparse,csv,shutil
from pathlib import Path

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--source-dir',type=Path,default=Path('data/hybrid/public_chapati/source_files'));ap.add_argument('--dest',type=Path,default=Path('data/hybrid/public_chapati'));a=ap.parse_args()
 if not a.manifest.exists():raise SystemExit(f'Manifest not found: {a.manifest}')
 with a.manifest.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
 copied=0
 for r in rows:
  if r.get('verified','').strip().lower()!='true':continue
  for field in ('filename','source_dataset','source_url','license','attribution','annotation_filename'):
   if not r.get(field,'').strip():raise SystemExit(f'Missing required provenance field {field!r}: {r}')
  src=a.source_dir/r['filename'];lab=a.source_dir/r['annotation_filename']
  if not src.is_file() or not lab.is_file():raise SystemExit(f'Missing image or YOLO label for {r["filename"]}')
  for no,line in enumerate(lab.read_text().splitlines(),1):
   if not line.strip():continue
   parts=line.split()
   if len(parts)!=5:raise SystemExit(f'{lab}:{no}: expected 5 YOLO values')
   cls,*coords=parts;vals=[float(x) for x in coords]
   if int(cls)!=0 or any(v<0 or v>1 for v in vals) or vals[2]<=0 or vals[3]<=0:raise SystemExit(f'{lab}:{no}: invalid class/normalized box')
  (a.dest/'images').mkdir(parents=True,exist_ok=True);(a.dest/'labels').mkdir(parents=True,exist_ok=True)
  shutil.copy2(src,a.dest/'images'/src.name);shutil.copy2(lab,a.dest/'labels'/(src.stem+'.txt'));copied+=1
 print(f'Imported {copied} verified public images. No network scraping performed.')
if __name__=='__main__':main()
