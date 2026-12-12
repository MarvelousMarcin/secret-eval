import sys, os, argparse
from pathlib import Path

import torchvision.transforms as tt
import torch
import sys, torch
import os
os.chdir("/data/mmaciag/repos/ZePAD")
sys.path.insert(0, "/data/mmaciag/repos/ZePAD")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

from utils.load_model import load_dual_classfier  # type: ignore
from models.triple_model import triple_model  # type: ignore
from utils.data_loder import load_data, normalzie  # type: ignore
from utils.load_model import load_encoder  # type: ignore
import torch.nn as nn

GPU = int(sys.argv[2]) if len(sys.argv) > 2 else 1

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEVICE = f"cuda:{GPU}"
torch.cuda.set_device(GPU)
torch.manual_seed(0)
BATCH = 250
N = 1000
EPS = int(sys.argv[1]) / 255 if len(sys.argv) > 1 else 10/255
N_QUERIES = 5000
from autoattack import AutoAttack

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


_, test_loader = load_data("cifar10", 100, Path("../dataset"))

args_base = argparse.Namespace(**vars(args))
args_base.helper = "wmse"
_, head = load_dual_classfier(args_base)
baseline = Wrap(nn.Sequential(load_encoder(args), head)).to(DEVICE).eval()
baseline.requires_grad_(False)

zepad = Wrap(triple_model(args)).to(DEVICE).eval()
zepad.requires_grad_(False)

models = {
    "victim": zepad,
    "baseline": baseline
}

results = {}
for name, model in models.items():
    seen = 0
    results[name] = {"clean": 0, "adv": 0, "min_psnr": float("inf")}
    sq = AutoAttack(model, norm="Linf", eps=EPS, version="custom",
                                attacks_to_run=["square"], device=DEVICE, verbose=False)
    sq.square.n_queries = N_QUERIES
    sq.square.seed = 0

    for data, target in test_loader:
        data, target = data.to(DEVICE), target.to(DEVICE)
        x_sq = sq.run_standard_evaluation(data, target, bs=125)

        d = x_sq - data
        max_d = d.abs().max().item() * 255
        assert max_d <= EPS * 255 + 1e-3, f"ℓ∞ złamane: {max_d:.4f}"

        on_grid = ((x_sq * 255) - (x_sq * 255).round()).abs().max().item()
        assert on_grid < 1e-3, f"obraz nie w całych stopniach: {on_grid:.4f}"

        mse = (d ** 2).mean(dim=(1, 2, 3))
        psnr = 10 * torch.log10(1 / mse)
        results[name]["min_psnr"] = min(results[name]["min_psnr"], psnr.min().item())

        with torch.no_grad():
            results[name]["clean"] += (model(data).argmax(1) == target).float().sum().item()
            results[name]["adv"] += (model(x_sq).argmax(1) == target).float().sum().item()

        seen += len(data)
        if seen >= N:
            break

for res in results.values():
    res["clean"] /= N
    res["adv"] /= N

print(results)

torch.save(results,
           f"/data/mmaciag/secret-eval/output/zepad_square_q_N{N}_E{round(EPS * 255)}.pt")
