"""Manual PyTorch training loop for custom multi-label CNN."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from dataset import CocoClassificationDataset

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch,out_ch,3,stride=stride,padding=1,bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch,out_ch,3,padding=1,bias=False),
            nn.BatchNorm2d(out_ch)
        )
        self.skip = nn.Identity() if in_ch==out_ch and stride==1 else nn.Sequential(
            nn.Conv2d(in_ch,out_ch,1,stride=stride,bias=False), nn.BatchNorm2d(out_ch))
        self.act = nn.ReLU(inplace=True)
    def forward(self,x): return self.act(self.block(x)+self.skip(x))

class CustomCNN(nn.Module):
    """Small residual CNN built from scratch; no pretrained backbone."""
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3,32,3,stride=2,padding=1,bias=False), nn.BatchNorm2d(32), nn.ReLU(True),
            ConvBlock(32,32), nn.MaxPool2d(2),
            ConvBlock(32,64,stride=2), ConvBlock(64,64),
            ConvBlock(64,128,stride=2), ConvBlock(128,128),
            nn.AdaptiveAvgPool2d(1)
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.25), nn.Linear(128,num_classes))
    def forward(self,x): return self.classifier(self.features(x))

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def run_epoch(model, loader, criterion, optimizer, device, training):
    model.train(training); total_loss=0.0; correct=0; count=0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        if training: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits=model(images); loss=criterion(logits,targets)
            if training: loss.backward(); optimizer.step()
        total_loss += loss.item()*images.size(0)
        predictions=(torch.sigmoid(logits)>=0.5).float()
        correct += (predictions==targets).float().mean(dim=1).sum().item()
        count += images.size(0)
    return total_loss/max(count,1), correct/max(count,1)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--annotations",default="data/annotations/instances.json")
    p.add_argument("--image-dir",default="data/images")
    p.add_argument("--epochs",type=int,default=20); p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--lr",type=float,default=1e-3); p.add_argument("--patience",type=int,default=5)
    p.add_argument("--seed",type=int,default=42); p.add_argument("--image-size",type=int,default=224)
    p.add_argument("--output-dir",default="models"); p.add_argument("--log-dir",default="runs")
    args=p.parse_args(); set_seed(args.seed)
    base=CocoClassificationDataset(args.annotations,args.image_dir,image_size=args.image_size,augment=False)
    if len(base)<2: raise SystemExit("Need at least two annotated images for train/validation split.")
    n_val=max(1,int(0.2*len(base))); n_train=len(base)-n_val
    train_set,val_set=random_split(base,[n_train,n_val],generator=torch.Generator().manual_seed(args.seed))
    train_set.dataset.augment=True
    train_loader=DataLoader(train_set,batch_size=args.batch_size,shuffle=True,num_workers=0)
    val_loader=DataLoader(val_set,batch_size=args.batch_size,shuffle=False,num_workers=0)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=CustomCNN(base.num_classes).to(device)
    criterion=nn.BCEWithLogitsLoss()
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="min",factor=0.5,patience=2)
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    log=Path(args.log_dir); log.mkdir(parents=True,exist_ok=True)
    writer=SummaryWriter(str(log)); metrics_path=log/"training_metrics.jsonl"
    best=float("inf"); stale=0
    with metrics_path.open("w",encoding="utf-8") as metric_file:
        for epoch in range(1,args.epochs+1):
            tr_loss,tr_acc=run_epoch(model,train_loader,criterion,optimizer,device,True)
            va_loss,va_acc=run_epoch(model,val_loader,criterion,None,device,False)
            scheduler.step(va_loss)
            record={"epoch":epoch,"train_loss":tr_loss,"train_accuracy":tr_acc,
                    "val_loss":va_loss,"val_accuracy":va_acc,"lr":optimizer.param_groups[0]["lr"]}
            metric_file.write(json.dumps(record)+"\n"); metric_file.flush()
            for key,value in record.items():
                if key!="epoch": writer.add_scalar(key,value,epoch)
            # Log an actual augmented batch image at each epoch checkpoint.
            sample,_=next(iter(train_loader))
            writer.add_images("augmented_samples",sample[:4],epoch)
            print(record)
            if va_loss<best:
                best=va_loss; stale=0
                torch.save({"model_state_dict":model.state_dict(),"num_classes":base.num_classes,
                            "categories":base.categories,"epoch":epoch,"val_loss":va_loss},
                           out/"best_model.pt")
            else:
                stale+=1
                if stale>=args.patience:
                    print(f"Early stopping at epoch {epoch}."); break
    writer.close()
    print(f"Best validation loss: {best:.5f}; checkpoint: {out/'best_model.pt'}")

if __name__=="__main__": main()
