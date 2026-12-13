import sys, os, argparse
from pathlib import Path
SEED = int(sys.argv[1])
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[2]
import torch
import torch.nn as nn
import torch.nn.functional as F

os.chdir("/data/mmaciag/repos/ZePAD_fixAT")
sys.path.insert(0, "/data/mmaciag/repos/ZePAD_fixAT")
from autoattack.autopgd_base import APGDAttack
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

def load_zepad(repo):
    os.chdir(repo)
    return Wrap(triple_model(args)).to(DEVICE).eval().requires_grad_(False)

victim = load_zepad("/data/mmaciag/repos/ZePAD_fixAT")
attacker = load_zepad(f"/data/mmaciag/repos/ZePAD_fixAT_L2_seed{SEED}")

def rounded(x_adv, x):
    delta = ((x_adv - x) * 255).round() / 255
    return (x + delta).clamp(0, 1).detach()

def pgd_ce(model, x, target, eps=EPS, steps=30):
    alpha = 2.5 * eps / steps
    x_adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), target)
        grad, = torch.autograd.grad(loss, x_adv)
        x_adv = x_adv + alpha * grad.sign()
        x_adv = (x + (x_adv - x).clamp(-eps, eps)).clamp(0, 1).detach()
    return rounded(x_adv, x)

apgd = APGDAttack(attacker, n_iter=100, norm="Linf", eps=EPS, loss="ce", seed=0, device=DEVICE)

def apgd_ce(x, target):
    return rounded(apgd.perturb(x, target, best_loss=True), x)

torch.manual_seed(0)
keys = ["clean_victim", "clean_attacker", "pgd_victim", "pgd_attacker", "apgd_victim", "apgd_attacker"]
correct = {k: 0 for k in keys}
total = 0
for data, target in test_loader:
    data, target = data.to(DEVICE), target.to(DEVICE)
    adv = {"pgd": pgd_ce(attacker, data, target), "apgd": apgd_ce(data, target)}
    with torch.no_grad():
        correct["clean_victim"] += (victim(data).argmax(1) == target).sum().item()
        correct["clean_attacker"] += (attacker(data).argmax(1) == target).sum().item()
        for a, x_adv in adv.items():
            correct[f"{a}_victim"] += (victim(x_adv).argmax(1) == target).sum().item()
            correct[f"{a}_attacker"] += (attacker(x_adv).argmax(1) == target).sum().item()
    total += len(data)
    print(f"{total}: max|δ|·255 = {max((x - data).abs().max().item() for x in adv.values()) * 255:.2f}, "
          + ", ".join(f"{k} = {correct[k] / total:.3f}" for k in keys[2:]), flush=True)
    if total >= N:
        break

res = {**{k: v / total for k, v in correct.items()}, "eps": "10/255", "pgd_steps": 30,
       "apgd_iter": 100, "N": total, "attacker_seed": SEED, "victim": "ZePAD_fixAT"}
print(res)
torch.save(res, f"/data/mmaciag/secret-eval/output/zepad_fixat_l2_seed{SEED}.pt")