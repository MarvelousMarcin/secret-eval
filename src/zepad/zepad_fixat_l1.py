import sys, os, argparse
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]
import torch
import torch.nn as nn
import torch.nn.functional as F

os.chdir("/data/mmaciag/repos/ZePAD_fixAT")
sys.path.insert(0, "/data/mmaciag/repos/ZePAD_fixAT")
from models.triple_model import triple_model  # type: ignore
from utils.data_loder import load_data, normalzie  # type: ignore
from utils.load_model import load_encoder  # type: ignore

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

surrogate = Wrap(load_encoder(args)).to(DEVICE).eval().requires_grad_(False)
victim = Wrap(triple_model(args)).to(DEVICE).eval().requires_grad_(False)

def pgd_feat(model, x, eps=EPS, steps=30):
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

torch.manual_seed(0)
correct = {"clean_victim": 0, "victim": 0}
total = 0
for data, target in test_loader:
    data, target = data.to(DEVICE), target.to(DEVICE)
    data_adv = pgd_feat(surrogate, data)
    with torch.no_grad():
        correct["clean_victim"] += (victim(data).argmax(1) == target).sum().item()
        correct["victim"] += (victim(data_adv).argmax(1) == target).sum().item()
    total += len(data)
    print(f"{total}: max|δ|·255 = {(data_adv - data).abs().max().item() * 255:.2f}, "
          f"victim = {correct['victim'] / total:.3f}", flush=True)
    if total >= N:
        break

res = {**{k: v / total for k, v in correct.items()}, "eps": "10/255", "steps": 30, "N": total}
print(res)
torch.save(res, "/data/mmaciag/secret-eval/output/zepad_fixat_l1.pt")