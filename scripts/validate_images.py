#!/usr/bin/env python3
"""Check image readability, dimensions and exact duplicate hashes."""
import argparse,hashlib,json
from collections import defaultdict
from pathlib import Path
from PIL import Image
EXTS={'.jpg','.jpeg','.png','.webp'}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('folder',type=Path);ap.add_argument('--out',type=Path,default=Path('reports/image_validation.json'));a=ap.parse_args()
 files=[p for p in a.folder.rglob('*') if p.is_file() and p.suffix.lower() in EXTS];bad=[];hashes=defaultdict(list);dims=[]
 for p in files:
  try:
   with Image.open(p) as im:im.verify()
   with Image.open(p) as im:dims.append({'file':str(p),'width':im.width,'height':im.height})
   hashes[hashlib.sha256(p.read_bytes()).hexdigest()].append(str(p))
  except Exception as e:bad.append({'file':str(p),'error':str(e)})
 result={'image_count':len(files),'valid_count':len(files)-len(bad),'invalid':bad,'exact_duplicate_groups':[v for v in hashes.values() if len(v)>1],'dimensions':dims}
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='dimensions'},indent=2))
if __name__=='__main__':main()
