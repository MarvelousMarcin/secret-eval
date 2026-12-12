import sys, os, argparse
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]
import torch
import torch.nn as nn
import torch.nn.functional as F

os.chdir("/data/mmaciag/repos/ZePAD")
sys.path.insert(0, "/data/mmaciag/repos/ZePAD")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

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

victim = Wrap(triple_model(args)).to(DEVICE).eval()
victim.requires_grad_(False)

args_base = argparse.Namespace(**vars(args))
args_base.helper = "wmse"
_, head = load_dual_classfier(args_base)
attacker = Wrap(nn.Sequential(load_encoder(args), head)).to(DEVICE).eval()
attacker.requires_grad_(False)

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

correct = {"clean_victim": 0, "clean_attacker": 0, "victim": 0, "attacker": 0}
total = 0
for data, target in test_loader:
    data, target = data.to(DEVICE), target.to(DEVICE)
    data_adv = pgd_ce(attacker, data, target)

    with torch.no_grad():
        correct["clean_victim"] += (victim(data).argmax(1) == target).sum().item()
        correct["clean_attacker"] += (attacker(data).argmax(1) == target).sum().item()
        correct["victim"] += (victim(data_adv).argmax(1) == target).sum().item()
        correct["attacker"] += (attacker(data_adv).argmax(1) == target).sum().item()
    total += len(data)
    print(f"max|δ|·255 = {(data_adv - data).abs().max().item() * 255:.2f}, "
          f"victim = {correct['victim'] / total:.3f}, attacker = {correct['attacker'] / total:.3f}",
          flush=True)

print({k: round(v / total, 4) for k, v in correct.items()})

torch.save({**{k: v / total for k, v in correct.items()}, "eps": "10/255", "steps": 30,
            "N": total, "attacker": "public W-MSE + clean head", "victim_seed": 100},
           "/data/mmaciag/secret-eval/output/zepad_l1_task.pt")
