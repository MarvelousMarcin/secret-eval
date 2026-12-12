import sys, os, argparse
from pathlib import Path
SEED = int(sys.argv[1])
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[2]
import torch
import torch.nn as nn
import torch.nn.functional as F

os.chdir("/data/mmaciag/repos/ZePAD")
sys.path.insert(0, "/data/mmaciag/repos/ZePAD")
DEVICE = "cuda"

from models.triple_model import triple_model  # type: ignore
from utils.data_loder import load_data, normalzie  # type: ignore
from utils.confidence import self_confidence  # type: ignore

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

attacker = load_zepad(f"/data/mmaciag/repos/ZePAD_L2_seed{SEED}")
victim = load_zepad("/data/mmaciag/repos/ZePAD")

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

BRANCHES = ["W-MSE (victim)", "SimCLR", "BYOL"]

@torch.no_grad()
def branches(model, x):
    m = model.m
    x = normalzie(args, x)
    logits = [m.F1(m.victim(x)), m.F2(m.helper1(x)), m.F3(m.helper2(x))]
    conf = [self_confidence(torch.softmax(l, dim=1).max(1)[0], 3) for l in logits]
    total = sum(conf)
    weights = [c / total for c in conf]
    fused = sum(w.unsqueeze(1) * l for w, l in zip(weights, logits))
    return logits, weights, fused

stats = {kind: {"acc": [0] * 3, "weight": [0.0] * 3, "fused": 0} for kind in ["clean", "adv"]}
total = 0
torch.manual_seed(0)
for data, target in test_loader:
    data, target = data.to(DEVICE), target.to(DEVICE)
    data_adv = pgd_ce(attacker, data, target)
    for kind, x in [("clean", data), ("adv", data_adv)]:
        logits, weights, fused = branches(victim, x)
        assert torch.allclose(fused, victim(x), atol=1e-4)
        for b in range(3):
            stats[kind]["acc"][b] += (logits[b].argmax(1) == target).sum().item()
            stats[kind]["weight"][b] += weights[b].sum().item()
        stats[kind]["fused"] += (fused.argmax(1) == target).sum().item()
    total += len(data)

for kind in ["clean", "adv"]:
    s = stats[kind]
    print(f"{kind}: ofiara = {100 * s['fused'] / total:.2f}%", flush=True)
    for b, name in enumerate(BRANCHES):
        print(f"   {name:15s} dokładność = {100 * s['acc'][b] / total:5.1f}%   "
              f"średnia waga = {s['weight'][b] / total:.3f}", flush=True)

torch.save({"stats": stats, "total": total, "attacker_seed": SEED},
           f"/data/mmaciag/secret-eval/output/zepad_b5_fusion_seed{SEED}.pt")
