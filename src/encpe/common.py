import sys, copy, time
from pathlib import Path
sys.path.append("/data/mmaciag/research")
OUTPUTS = Path("/data/mmaciag/research/outputs")
OUT = Path("/data/mmaciag/secret-eval/output")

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
in100_full_dl = DataLoader(in100_val, batch_size=50, shuffle=False, num_workers=4)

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
