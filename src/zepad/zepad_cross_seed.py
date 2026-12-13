import sys, os, argparse
from pathlib import Path
SRC = int(sys.argv[1])
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[2]
import torch
import torch.nn as nn
import torch.nn.functional as F

os.chdir("/data/mmaciag/repos/ZePAD")
sys.path.insert(0, "/data/mmaciag/repos/ZePAD")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

from models.triple_model import triple_model  # type: ignore
from utils.data_loder import load_data, normalzie  # type: ignore

_, test_loader = load_data("cifar10", 100, Path("../dataset"))

args = argparse.Namespace(dataset="cifar10", pre_dataset="cifar10", ssl_method="wmse",
                          ft_dataset="cifar10", sup_dataset="cifar10",
                          helper="simclr", confidence="zepad")

class Wrap(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
    def forward(self, x):
        return self.m(normalzie(args, x))

def load_zepad(repo):
    os.chdir(repo)
    m = Wrap(triple_model(args)).to(DEVICE).eval()
    m.requires_grad_(False)
    return m

REPOS = {100: "/data/mmaciag/repos/ZePAD",
         1: "/data/mmaciag/repos/ZePAD_L2_seed1",
         2: "/data/mmaciag/repos/ZePAD_L2_seed2",
         3: "/data/mmaciag/repos/ZePAD_L2_seed3"}
models = {s: load_zepad(r) for s, r in REPOS.items()}
source = models[SRC]

def pgd_ce(model, x, target, eps=10/255, steps=30):
    alpha = 2.5 * eps / steps
    x_adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), target)
        grad, = torch.autograd.grad(loss, x_adv)
        x_adv = x_adv + alpha * grad.sign()
        x_adv = (x + (x_adv - x).clamp(-eps, eps)).clamp(0, 1).detach()
    delta = ((x_adv - x) * 255).round() / 255
    return (x + delta).clamp(0, 1).detach()

torch.manual_seed(0)
clean = {s: 0 for s in models}
robust = {s: 0 for s in models}
total = 0
for data, target in test_loader:
    data, target = data.to(DEVICE), target.to(DEVICE)
    data_adv = pgd_ce(source, data, target)
    with torch.no_grad():
        for s, m in models.items():
            clean[s] += (m(data).argmax(1) == target).sum().item()
            robust[s] += (m(data_adv).argmax(1) == target).sum().item()
    total += len(data)
    print(f"max|δ|·255 = {(data_adv - data).abs().max().item() * 255:.2f}, "
          + ", ".join(f"{s}: {robust[s] / total:.3f}" for s in models))

res = {"source": SRC, "eps": "10/255", "steps": 30, "N": total,
       "clean": {s: clean[s] / total for s in models},
       "robust": {s: robust[s] / total for s in models}}
print(res)
torch.save(res, f"/data/mmaciag/secret-eval/output/zepad_cross_src{SRC}.pt")