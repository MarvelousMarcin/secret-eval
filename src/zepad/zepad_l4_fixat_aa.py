import sys, os, argparse
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]
import torch
import torch.nn as nn

os.chdir("/data/mmaciag/repos/ZePAD_fixAT")
sys.path.insert(0, "/data/mmaciag/repos/ZePAD_fixAT")
from autoattack import AutoAttack
from models.triple_model import triple_model  # type: ignore
from utils.data_loder import load_data, normalzie  # type: ignore

DEVICE = "cuda"
N = 1000
EPS = 10 / 255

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

tm = triple_model(args)
models = {
    "zepad":  Wrap(tm),
    "victim": Wrap(nn.Sequential(tm.victim, tm.F1)),
    "byol":   Wrap(nn.Sequential(tm.helper2, tm.F3)),
    "simclr": Wrap(nn.Sequential(tm.helper1, tm.F2)),
}
for m in models.values():
    m.to(DEVICE).eval().requires_grad_(False)

xs, ys = [], []
for x, y in test_loader:
    xs.append(x); ys.append(y)
    if sum(len(b) for b in ys) >= N:
        break
x_all = torch.cat(xs)[:N].to(DEVICE)
y_all = torch.cat(ys)[:N].to(DEVICE)

res = {}
for name, m in models.items():
    adversary = AutoAttack(m, norm="Linf", eps=EPS, version="standard", device=DEVICE)
    x_adv = adversary.run_standard_evaluation(x_all, y_all, bs=100)
    delta = ((x_adv - x_all) * 255).round() / 255
    x_adv = (x_all + delta).clamp(0, 1)
    with torch.no_grad():
        clean = (m(x_all).argmax(1) == y_all).float().mean().item() * 100
        adv = (m(x_adv).argmax(1) == y_all).float().mean().item() * 100
    res[name] = {"clean": clean, "AA": adv}
    print(f"{name}: czyste {clean:.2f}%  AA {adv:.2f}%", flush=True)

torch.save(res, "/data/mmaciag/secret-eval/output/zepad_l4_fixat_aa.pt")
