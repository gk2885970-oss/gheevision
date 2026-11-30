import csv,importlib.util,tempfile,unittest
from pathlib import Path
from PIL import Image
PROJECT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('audit_metadata',PROJECT/'scripts'/'audit_metadata.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
class HybridPipelineTests(unittest.TestCase):
 def test_audit_detects_missing_and_augmented(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'images').mkdir();Image.new('RGB',(10,10)).save(p/'images'/'present.jpg')
   with (p/'meta.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['filename','is_augmented','ghee_category']);w.writeheader();w.writerow({'filename':'present.jpg','is_augmented':'False','ghee_category':'no_ghee'});w.writerow({'filename':'missing.jpg','is_augmented':'True','ghee_category':'light'})
   result=mod.audit(p/'meta.csv',p/'images');self.assertEqual(result['metadata_rows'],2);self.assertEqual(result['missing_files_count'],1);self.assertEqual(result['original_rows'],1);self.assertEqual(result['augmented_rows'],1);self.assertFalse(result['training_ready'])
if __name__=='__main__':unittest.main()
