import sys, copy, time, os
from pathlib import Path
sys.path.append("/data/mmaciag/research")
OUTPUTS = Path("/data/mmaciag/research/outputs")

SEED = int(sys.argv[1])
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[2]

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import timm
from timm.data import ImageNetInfo  # type: ignore
from defenses import encrypt, make_key  # type: ignore

device = "cuda"
MEAN = (0.485, 0.456, 0.406)
STD  = (0.229, 0.224, 0.225)

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])
in100_val = datasets.ImageFolder("/data/imagenet100/val.X", transform=transform)
in100_dl = DataLoader(Subset(in100_val, range(0, 5000, 10)), batch_size=50, shuffle=False, num_workers=4)

in100_train = datasets.ImageFolder("/data/imagenet100/train", transform=transform)
assert in100_train.classes == in100_val.classes

backbone = timm.create_model("convmixer_768_32.in1k", pretrained=True).eval()
in1k_synsets = ImageNetInfo().label_names()
idx = torch.tensor([in1k_synsets.index(s) for s in in100_val.classes])

class EncModel(nn.Module):
    def __init__(self, backbone, key):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("key", key)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        x = encrypt(x, self.key)
        return self.backbone(x)

def absorb_key(backbone, key):
    m = copy.deepcopy(backbone)
    W = m.stem[0].weight.data
    W = W.permute(0, 2, 3, 1).reshape(768, 147)[:, key.cpu()]
    m.stem[0].weight.data = W.reshape(768, 7, 7, 3).permute(0, 3, 1, 2).contiguous()
    return m

def make_defense(backbone, key, idx):
    m = copy.deepcopy(backbone)
    head = nn.Linear(768, 100)
    head.weight.data = backbone.head.weight.data[idx].clone()
    head.bias.data = backbone.head.bias.data[idx].clone()
    m.head = head
    for p in m.parameters():
        p.requires_grad = False
    for p in list(m.stem.parameters()) + list(m.head.parameters()):
        p.requires_grad = True
    return EncModel(m, key)

@torch.no_grad()
def accuracy(model, dl, cols):
    correct, total = 0, 0
    for x, y in dl:
        x, y = x.to(device), y.to(device)
        logits = model(x)[:, cols]
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return 100 * correct / total

rel = lambda a, b: ((a - b).norm() / b.norm()).item()

def train_key(seed, epochs=1, lr=1e-2):
    torch.manual_seed(seed)
    key = make_key(seed)
    model = make_defense(backbone, key, idx).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    train_dl = DataLoader(in100_train, batch_size=64, shuffle=True, num_workers=8, pin_memory=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(train_dl))

    def snapshot():
        return {"stem": {k: v.detach().clone() for k, v in model.backbone.stem.state_dict().items()},
                "head": {k: v.detach().clone() for k, v in model.backbone.head.state_dict().items()}}

    losses, acc_per_epoch = [], []
    best_acc, best_epoch, best_state = -1.0, 0, None
    skipped = 0
    t0 = time.time()
    for epoch in range(epochs):
        model.eval()
        model.backbone.stem.train()
        for step, (x, y) in enumerate(train_dl):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x), y)
            if not torch.isfinite(loss):
                skipped += 1
                opt.zero_grad()
                sched.step()
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
            if (step + 1) % 500 == 0:
                avg = sum(losses[-500:]) / 500
                print(f"  klucz {seed} ep {epoch+1}  krok {step+1}/{len(train_dl)}  "
                      f"loss (śr. 500) {avg:.3f}  lr {sched.get_last_lr()[0]:.1e}  pominięte {skipped}")

        model.eval()
        acc = accuracy(model, in100_dl, torch.arange(100, device=device))
        acc_per_epoch.append(acc)
        if acc > best_acc:
            best_acc, best_epoch, best_state = acc, epoch + 1, snapshot()
        print(f"  klucz {seed} po epoce {epoch+1}: {acc:.1f}%  (najlepsza: ep {best_epoch}, {best_acc:.1f}%)"
              f"   ({(time.time()-t0)/60:.0f} min)")

    model.backbone.stem.load_state_dict(best_state["stem"])  # type: ignore
    model.backbone.head.load_state_dict(best_state["head"])  # type: ignore

    W_0 = backbone.stem[0].weight.data.to(device)  # type: ignore
    W_K = absorb_key(backbone, key).stem[0].weight.data.to(device)  # type: ignore
    W_new = model.backbone.stem[0].weight.data.float()
    result = {"seed": seed, "acc": best_acc, "best_epoch": best_epoch, "acc_per_epoch": acc_per_epoch,
              "skipped": skipped, "dist_W0": rel(W_new, W_0), "dist_WK": rel(W_new, W_K)}

    torch.save({"key": key, "lr": lr, "epochs": epochs, "losses": losses,
                "recipe": "authors: AdamW lr 0.01, 1 epoch, no aug (+ cosine, clip 1.0)", **result,
                **best_state},  # type: ignore
               OUTPUTS / f"encpe_b2_key{seed}.pt")
    return result


print(f"=== klucz atakującego, seed {SEED} ===")
r = train_key(SEED)
print(r)
