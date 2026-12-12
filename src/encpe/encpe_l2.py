import sys, os
SEED = int(sys.argv[1])
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[2]
sys.path.insert(0, "/data/mmaciag/secret-eval/src/encpe")
from common import *

EPS = 4 / 255
STEPS = 30

def load_key(seed):
    ck = torch.load(OUTPUTS / f"encpe_v2_key{seed}.pt", map_location="cpu", weights_only=False)
    model = make_defense(backbone, ck["key"], idx)
    model.backbone.stem.load_state_dict(ck["stem"])
    model.backbone.head.load_state_dict(ck["head"])
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model

attacker = load_key(SEED)
victims = {k: load_key(k) for k in range(5)}

def pgd_ce(model, x, target, eps=EPS, steps=STEPS):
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

names = ["attacker"] + [f"key{k}" for k in range(5)]
correct = {n: {"clean": 0, "adv": 0} for n in names}
total = 0
torch.manual_seed(0)
for data, target in in100_full_dl:
    data, target = data.to(device), target.to(device)
    data_adv = pgd_ce(attacker, data, target)

    max_d = (data_adv - data).abs().max().item() * 255
    assert max_d <= EPS * 255 + 1e-3, f"ℓ∞ złamane: {max_d:.4f}"

    with torch.no_grad():
        for n, m in [("attacker", attacker)] + [(f"key{k}", v) for k, v in victims.items()]:
            correct[n]["clean"] += (m(data).argmax(1) == target).sum().item()
            correct[n]["adv"] += (m(data_adv).argmax(1) == target).sum().item()
    total += len(data)

    vic = sum(correct[f"key{k}"]["adv"] for k in range(5)) / (5 * total)
    print(f"{total}/5000  max|δ|·255 = {max_d:.2f}  attacker = {correct['attacker']['adv'] / total:.3f}  "
          f"ofiara (śr. 5 kluczy) = {vic:.3f}")

res = {n: {k: v / total * 100 for k, v in c.items()} for n, c in correct.items()}
vic_adv = torch.tensor([res[f"key{k}"]["adv"] for k in range(5)])
vic_clean = torch.tensor([res[f"key{k}"]["clean"] for k in range(5)])
print(res)
print(f"ofiara: czyste {vic_clean.mean():.2f} ± {vic_clean.std():.2f}   "
      f"L2 {vic_adv.mean():.2f} ± {vic_adv.std():.2f}")

torch.save({"per_model": res, "victim_clean_mean": vic_clean.mean().item(),
            "victim_L2_mean": vic_adv.mean().item(), "victim_L2_std": vic_adv.std().item(),
            "eps": EPS, "steps": STEPS, "N": total, "attacker_seed": SEED},
           OUT / f"encpe_l2_seed{SEED}_N{total}.pt")
