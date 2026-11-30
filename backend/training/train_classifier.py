\
"""Train ResNet18 from verified, group-separated hybrid classifier splits.
Run scripts/prepare_hybrid_classifier.py first. Augmentation is training-only.
"""
from pathlib import Path
import json,random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets,transforms,models
from sklearn.metrics import classification_report,confusion_matrix
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT.parent/'data'/'prepared_classifier';OUT=ROOT/'models'/'ghee_resnet18.pth'
CLASSES=['heavy','light','moderate','no_ghee'];SEED=42
random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
train_tf=transforms.Compose([transforms.Resize((256,256)),transforms.RandomResizedCrop(224,scale=(.85,1.0)),transforms.RandomHorizontalFlip(),transforms.RandomRotation(8),transforms.ColorJitter(brightness=.12,contrast=.12,saturation=.08),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
eval_tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
class FolderDS(torch.utils.data.Dataset):
 def __init__(self,folder,tf):
  self.base=datasets.ImageFolder(folder);self.tf=tf
  if self.base.classes!=CLASSES:raise ValueError(f'{folder}: expected {CLASSES}, got {self.base.classes}')
 def __len__(self):return len(self.base)
 def __getitem__(self,i):
  from PIL import Image
  p,y=self.base.samples[i]
  with Image.open(p) as im:x=self.tf(im.convert('RGB'))
  return x,y

def main():
 loaders={}
 for split,tf in [('train',train_tf),('val',eval_tf),('test',eval_tf)]:
  folder=DATA/split
  if not folder.is_dir():raise SystemExit(f'Missing {folder}. Run scripts/prepare_hybrid_classifier.py first.')
  ds=FolderDS(folder,tf);counts={c:sum(1 for _,y in ds.base.samples if y==i) for i,c in enumerate(CLASSES)}
  if min(counts.values()) < 1:
    raise SystemExit(
        f"Missing class images in {split}: {counts}"
    )
  loaders[split]=DataLoader(ds,batch_size=16,shuffle=split=='train',num_workers=0)
 device='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
 model=models.resnet18(weights=models.ResNet18_Weights.DEFAULT);model.fc=nn.Linear(model.fc.in_features,4);model.to(device)
 criterion=nn.CrossEntropyLoss();opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4);best=float('inf')
 for epoch in range(15):
  model.train();total=0;ls=0
  for x,y in loaders['train']:
   x,y=x.to(device),y.to(device);opt.zero_grad();loss=criterion(model(x),y);loss.backward();opt.step();ls+=loss.item()*len(y);total+=len(y)
  model.eval();vl=vn=0
  with torch.inference_mode():
   for x,y in loaders['val']:
    x,y=x.to(device),y.to(device);loss=criterion(model(x),y);vl+=loss.item()*len(y);vn+=len(y)
  vloss=vl/max(vn,1);print(f'Epoch {epoch+1:02d}/15 train_loss={ls/max(total,1):.4f} val_loss={vloss:.4f}')
  if vloss<best:
   best=vloss;OUT.parent.mkdir(parents=True,exist_ok=True);torch.save({'model_state_dict':model.cpu().state_dict(),'classes':CLASSES,'input_size':224},OUT);model.to(device)
 ck=torch.load(OUT,map_location=device,weights_only=True);model.load_state_dict(ck['model_state_dict']);model.eval();ys=[];ps=[]
 with torch.inference_mode():
  for x,y in loaders['test']:
   ps.extend(model(x.to(device)).argmax(1).cpu().tolist());ys.extend(y.tolist())
 report=classification_report(ys,ps,target_names=CLASSES,output_dict=True,zero_division=0);matrix=confusion_matrix(ys,ps).tolist()
 print(classification_report(ys,ps,target_names=CLASSES,zero_division=0));(ROOT/'test_report.json').write_text(json.dumps({'test_report':report,'confusion_matrix':matrix},indent=2))
if __name__=='__main__':main()
