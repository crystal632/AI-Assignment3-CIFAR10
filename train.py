import argparse, json, os, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from model import CIFAR10CNN

CLASSES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--lr",type=float,default=0.001)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--data-dir",default="./data")
    p.add_argument("--output-dir",default="./outputs")
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    seed_everything(args.seed)
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean=(0.4914,0.4822,0.4465); std=(0.2470,0.2435,0.2616)
    train_tf=transforms.Compose([
        transforms.RandomCrop(32,padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize(mean,std)])
    test_tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize(mean,std)])
    full_train=datasets.CIFAR10(args.data_dir,train=True,download=True,transform=train_tf)
    # Fixed split: 45,000 training and 5,000 validation examples.
    g=torch.Generator().manual_seed(args.seed)
    indices=torch.randperm(len(full_train),generator=g).tolist()
    train_set=Subset(full_train,indices[:45000])
    val_base=datasets.CIFAR10(args.data_dir,train=True,download=True,transform=test_tf)
    val_set=Subset(val_base,indices[45000:])
    test_set=datasets.CIFAR10(args.data_dir,train=False,download=True,transform=test_tf)
    kwargs={"num_workers":args.workers,"pin_memory":device.type=="cuda"}
    train_loader=DataLoader(train_set,batch_size=args.batch_size,shuffle=True,**kwargs)
    val_loader=DataLoader(val_set,batch_size=args.batch_size,shuffle=False,**kwargs)
    test_loader=DataLoader(test_set,batch_size=args.batch_size,shuffle=False,**kwargs)

    model=CIFAR10CNN().to(device)
    criterion=nn.CrossEntropyLoss()
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs)
    best_acc=0.0; best_epoch=0; history=[]
    start=time.time()
    for epoch in range(1,args.epochs+1):
        model.train(); loss_sum=correct=total=0
        for x,y in train_loader:
            x,y=x.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits=model(x); loss=criterion(logits,y)
            loss.backward(); optimizer.step()
            loss_sum += loss.item()*y.size(0)
            correct += (logits.argmax(1)==y).sum().item(); total += y.size(0)
        train_loss=loss_sum/total; train_acc=correct/total
        model.eval(); vl=vc=vt=0
        with torch.no_grad():
            for x,y in val_loader:
                x,y=x.to(device),y.to(device)
                logits=model(x); loss=criterion(logits,y)
                vl += loss.item()*y.size(0); vc += (logits.argmax(1)==y).sum().item(); vt += y.size(0)
        val_loss=vl/vt; val_acc=vc/vt
        scheduler.step()
        row={"epoch":epoch,"train_loss":train_loss,"train_acc":train_acc,
             "val_loss":val_loss,"val_acc":val_acc,"lr":optimizer.param_groups[0]["lr"]}
        history.append(row)
        print(f"Epoch {epoch:02d}/{args.epochs} train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        if val_acc>best_acc:
            best_acc=val_acc; best_epoch=epoch
            torch.save({"model_state":model.state_dict(),"epoch":epoch,"val_acc":val_acc},out/"best_model.pt")
    (out/"history.json").write_text(json.dumps(history,indent=2))
    print(f"Training finished in {(time.time()-start)/60:.1f} min; best validation accuracy={best_acc:.4%} at epoch {best_epoch}")
    # Test exactly once using the best validation checkpoint.
    ckpt=torch.load(out/"best_model.pt",map_location=device)
    model.load_state_dict(ckpt["model_state"]); model.eval()
    all_y=[]; all_pred=[]; all_probs=[]
    with torch.no_grad():
        for x,y in test_loader:
            logits=model(x.to(device)); probs=logits.softmax(1).cpu()
            all_probs.append(probs); all_pred.extend(probs.argmax(1).tolist()); all_y.extend(y.tolist())
    from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
    y_true=np.array(all_y); y_pred=np.array(all_pred)
    acc=float(accuracy_score(y_true,y_pred))
    cm=confusion_matrix(y_true,y_pred,labels=list(range(10)))
    report=classification_report(y_true,y_pred,target_names=CLASSES,output_dict=True,zero_division=0)
    result={"test_accuracy":acc,"best_epoch":int(ckpt["epoch"]),"best_val_accuracy":float(ckpt["val_acc"]),
            "per_class":{c:{"precision":report[c]["precision"],"recall":report[c]["recall"],"f1":report[c]["f1-score"],"support":report[c]["support"]} for c in CLASSES},
            "confusion_matrix":cm.tolist()}
    (out/"metrics.json").write_text(json.dumps(result,indent=2))
    np.savez_compressed(out/"predictions.npz",y_true=y_true,y_pred=y_pred,probs=torch.cat(all_probs).numpy())
    print(f"TEST ACCURACY: {acc:.4%}")
    for c in CLASSES: print(f"{c:12s}: {report[c]['precision']:.3f} precision, {report[c]['recall']:.3f} recall, {report[c]['f1-score']:.3f} F1")
    make_plots(history,cm,y_true,y_pred,test_set,out)
    print(f"All outputs saved to: {out.resolve()}")

def make_plots(history,cm,y_true,y_pred,test_set,out):
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    epochs=[r["epoch"] for r in history]
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    ax[0].plot(epochs,[r["train_loss"] for r in history],label="Train")
    ax[0].plot(epochs,[r["val_loss"] for r in history],label="Validation")
    ax[0].set(xlabel="Epoch",ylabel="Loss",title="Loss curves"); ax[0].legend(); ax[0].grid(alpha=.25)
    ax[1].plot(epochs,[r["train_acc"] for r in history],label="Train")
    ax[1].plot(epochs,[r["val_acc"] for r in history],label="Validation")
    ax[1].set(xlabel="Epoch",ylabel="Accuracy",title="Accuracy curves"); ax[1].legend(); ax[1].grid(alpha=.25)
    fig.tight_layout(); fig.savefig(out/"training_curves.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,7))
    ConfusionMatrixDisplay(cm,display_labels=CLASSES).plot(ax=ax,xticks_rotation=45,cmap="Blues",colorbar=False)
    ax.set_title("CIFAR-10 Test Confusion Matrix"); fig.tight_layout()
    fig.savefig(out/"confusion_matrix.png",dpi=180); plt.close(fig)
    # Save a grid of up to 16 actual misclassified test images.
    bad=np.where(y_true!=y_pred)[0][:16]
    if len(bad):
        fig,axes=plt.subplots(4,4,figsize=(8,8))
        mean=np.array([.4914,.4822,.4465]); std=np.array([.2470,.2435,.2616])
        for ax,idx in zip(axes.flat,bad):
            image,label=test_set[idx]
            img=(image.permute(1,2,0).numpy()*std+mean).clip(0,1)
            ax.imshow(img); ax.set_title(f"T:{CLASSES[y_true[idx]]}\nP:{CLASSES[y_pred[idx]]}",fontsize=8); ax.axis("off")
        for ax in list(axes.flat)[len(bad):]: ax.axis("off")
        fig.suptitle("Misclassified test examples (up to 16)")
        fig.tight_layout(); fig.savefig(out/"misclassified_examples.png",dpi=180); plt.close(fig)

if __name__=="__main__": main()
