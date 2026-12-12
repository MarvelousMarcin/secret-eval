import sys, os, argparse
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]
import torch
import torch.nn as nn
import torch.nn.functional as F

os.chdir("/data/mmaciag/repos/ZePAD")
sys.path.insert(0, "/data/mmaciag/repos/ZePAD")
DEVICE = "cuda"

from models.triple_model import triple_model  # type: ignore
from utils.data_loder import load_data, normalzie  # type: ignore
from utils.load_model import load_encoder, load_dual_classfier  # type: ignore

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

args_base = argparse.Namespace(**vars(args))
args_base.helper = "wmse"
_, head = load_dual_classfier(args_base)
baseline = Wrap(nn.Sequential(load_encoder(args), head)).to(DEVICE).eval()
baseline.requires_grad_(False)

victim = load_zepad("/data/mmaciag/repos/ZePAD")
copies = {"L1": baseline}
for s in [1, 2, 3]:
    copies[f"L2_{s}"] = load_zepad(f"/data/mmaciag/repos/ZePAD_L2_seed{s}")

PARTS = {"A": ["victim", "F1"], "B": ["F2"], "C": ["helper2", "F3"]}
for part, names in PARTS.items():
    m = load_zepad("/data/mmaciag/repos/ZePAD_L2_seed1")
    for name in names:
        setattr(m.m, name, getattr(victim.m, name))
    copies[f"L3_{part}"] = m

def grad_and_pred(model, x, y):
    x = x.clone().requires_grad_(True)
    out = model(x)
    g, = torch.autograd.grad(F.cross_entropy(out, y, reduction="sum"), x)
    return g.flatten(1), out.argmax(1).detach()

sums = {n: [0.0, 0.0] for n in copies}
total = 0
for data, target in test_loader:
    data, target = data.to(DEVICE), target.to(DEVICE)
    g_v, p_v = grad_and_pred(victim, data, target)
    for n, m in copies.items():
        g_c, p_c = grad_and_pred(m, data, target)
        sums[n][0] += (p_c == p_v).sum().item()
        sums[n][1] += F.cosine_similarity(g_c, g_v, dim=1).sum().item()
    total += len(data)
    if total % 2000 == 0:
        print(f"{total}/10000", flush=True)

results = {n: (100 * a / total, c / total) for n, (a, c) in sums.items()}
for n, (agr, cos) in results.items():
    print(f"{n:6s}  zgodność = {agr:.1f}%   kosinus gradientów = {cos:.3f}", flush=True)
torch.save(results, "/data/mmaciag/secret-eval/output/zepad_b1_similarity.pt")
