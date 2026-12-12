import sys, os, argparse
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]
import torch
import torch.nn as nn
import torch.nn.functional as F

os.chdir("/data/mmaciag/repos/ZePAD_fixAT")
sys.path.insert(0, "/data/mmaciag/repos/ZePAD_fixAT")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 30

from models.triple_model import triple_model  # type: ignore
from utils.data_loder import load_data, normalzie  # type: ignore
from utils.load_model import load_encoder  # type: ignore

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

surrogate = Wrap(load_encoder(args)).to(DEVICE).eval()
surrogate.requires_grad_(False)
zepad = Wrap(triple_model(args)).to(DEVICE).eval()
zepad.requires_grad_(False)

from utils.load_model import load_dual_classfier  # type: ignore

args_base = argparse.Namespace(**vars(args))
args_base.helper = "wmse"
_, head = load_dual_classfier(args_base)
baseline = Wrap(nn.Sequential(load_encoder(args), head)).to(DEVICE).eval()
baseline.requires_grad_(False)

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

correct = {"zepad": 0, "baseline": 0, "clean_zepad": 0, "clean_baseline": 0}
total = 0
for data, target in test_loader:
    data, target = data.to(DEVICE), target.to(DEVICE)
    data_adv = pgd_ce(zepad, data, target, steps=STEPS)
    data_adv_base = pgd_ce(baseline, data, target, steps=STEPS)

    with torch.no_grad():
        correct["clean_zepad"] += (zepad(data).argmax(1) == target).sum().item()
        correct["clean_baseline"] += (baseline(data).argmax(1) == target).sum().item()
        correct["zepad"] += (zepad(data_adv).argmax(1) == target).sum().item()
        correct["baseline"] += (baseline(data_adv_base).argmax(1) == target).sum().item()
    total += len(data)

print(f"Final Acc ZePAD on clean: {correct['clean_zepad'] / total:.4f}, Final Acc baseline on clean: {correct['clean_baseline'] / total:.4f}")
print(f"Final Acc ZePAD: {correct['zepad'] / total:.4f}, Final Acc baseline: {correct['baseline'] / total:.4f}")

torch.save({k: v/total for k, v in correct.items()},
           f"/data/mmaciag/secret-eval/output/zepad_l4_fixat_steps{STEPS}.pt")
