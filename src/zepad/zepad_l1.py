import sys, os, argparse
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch
import torch.nn as nn
import torch.nn.functional as F

os.chdir("/data/mmaciag/repos/ZePAD")
sys.path.insert(0, "/data/mmaciag/repos/ZePAD")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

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

def pgd_feat(model, x, eps=10/255, steps=30):
    alpha = 2.5 * eps / steps
    with torch.no_grad():
        feat_clean = model(x)
    x_adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        cos = F.cosine_similarity(model(x_adv), feat_clean, dim=1).mean()
        grad, = torch.autograd.grad(cos, x_adv)
        x_adv = x_adv - alpha * grad.sign()
        x_adv = (x + (x_adv - x).clamp(-eps, eps)).clamp(0, 1).detach()
    delta = ((x_adv - x) * 255).round() / 255
    return (x + delta).clamp(0, 1).detach()

correct = {"zepad": 0, "baseline": 0, "clean_zepad": 0, "clean_baseline": 0}
total = 0
for data, target in test_loader:
    data, target = data.to(DEVICE), target.to(DEVICE)
    data_adv = pgd_feat(surrogate, data)
    with torch.no_grad():
        pred_zepad = zepad(data_adv).argmax(dim=1)
        pred_baseline = baseline(data_adv).argmax(dim=1)
        pred_clean_zepad = zepad(data).argmax(dim=1)
        pred_clean_baseline = baseline(data).argmax(dim=1)
    acc_zepad = (pred_zepad == target).float().mean().item()
    acc_baseline = (pred_baseline == target).float().mean().item()
    correct["zepad"] += (pred_zepad == target).sum().item()
    correct["baseline"] += (pred_baseline == target).sum().item()
    correct["clean_zepad"] += (pred_clean_zepad == target).sum().item()
    correct["clean_baseline"] += (pred_clean_baseline == target).sum().item()
    total += len(data)

    with torch.no_grad():
        cos_adv = F.cosine_similarity(surrogate(data_adv), surrogate(data), dim=1).mean().item()
        print(f"max|δ|·255 = {(data_adv - data).abs().max().item() * 255:.2f}, cos = {cos_adv:.3f}, "f"acc ZePAD = {acc_zepad:.3f}, acc baseline = {acc_baseline:.3f}")

print(f"Final Acc ZePAD on clean: {correct['clean_zepad'] / total:.4f}, Final Acc baseline on clean: {correct['clean_baseline'] / total:.4f}")
print(f"Final Acc ZePAD: {correct['zepad'] / total:.4f}, Final Acc baseline: {correct['baseline'] / total:.4f}")

torch.save({k: v/total for k, v in correct.items()}, "/data/mmaciag/secret-eval/output/zepad_l1.pt")
