#!/usr/bin/env python3
"""Audit legacy metadata against files actually present; never changes source data."""
import argparse,csv,hashlib,json
from collections import Counter
from pathlib import Path

def sha256(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
 return h.hexdigest()

def audit(csv_path,image_dir):
 with csv_path.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
 present={p.name:p for p in image_dir.rglob('*') if p.is_file()}
 missing=sorted({r.get('filename','') for r in rows if r.get('filename') and r['filename'] not in present})
 originals=[r for r in rows if r.get('is_augmented','').strip().lower() in ('false','0','no')]
 augmented=[r for r in rows if r.get('is_augmented','').strip().lower() in ('true','1','yes')]
 hashes=Counter(sha256(p) for p in present.values() if p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'})
 return {'metadata_csv':str(csv_path),'image_root':str(image_dir),'metadata_rows':len(rows),
 'unique_metadata_filenames':len({r.get('filename','') for r in rows if r.get('filename')}),
 'original_rows':len(originals),'augmented_rows':len(augmented),
 'class_counts_all_rows':dict(Counter(r.get('ghee_category','') for r in rows)),
 'class_counts_original_rows':dict(Counter(r.get('ghee_category','') for r in originals)),
 'files_found_by_name':len({r.get('filename','') for r in rows if r.get('filename') in present}),
 'missing_files_count':len(missing),'missing_files_sample':missing[:100],
 'actual_image_files_in_image_root':sum(1 for p in present.values() if p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'}),
 'duplicate_content_hash_groups':sum(1 for n in hashes.values() if n>1),'training_ready':False,
 'training_readiness_reason':'Legacy metadata is not a verified training label set; confirm labels and acquire independent originals first.'}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--csv',type=Path,default=Path('data/raw_unverified/metadata_full_metadata.csv'));ap.add_argument('--images',type=Path,default=Path('data/raw_unverified'));ap.add_argument('--out',type=Path,default=Path('reports/hybrid_metadata_audit.json'));a=ap.parse_args()
 result=audit(a.csv,a.images);a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2));print('Saved:',a.out)
if __name__=='__main__':main()
