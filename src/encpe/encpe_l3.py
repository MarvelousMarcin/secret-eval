import sys, os
SHARD = int(sys.argv[1])
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[2]
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 20
LOSS = sys.argv[4] if len(sys.argv) > 4 else "margin"
KAPPA = float(sys.argv[5]) if len(sys.argv) > 5 else 30.0
sys.path.insert(0, "/data/mmaciag/secret-eval/src/encpe")
from common import *

EPS = 4 / 255
STEPS = 30
N_SHARDS = 4
PER_SHARD = 5000 // N_SHARDS
KEYS = [0, 1, 2, 3, 4]
TAG = "ce" if LOSS == "ce" else f"margin{int(KAPPA)}"

def load_ck(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = make_defense(backbone, ck["key"], idx)
    model.backbone.stem.load_state_dict(ck["stem"])
    model.backbone.head.load_state_dict(ck["head"])
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model

attackers = [load_ck(OUTPUTS / f"encpe_l3_key{k}_seed{SEED}.pt") for k in KEYS]
victims = [load_ck(OUTPUTS / f"encpe_v2_key{k}.pt") for k in KEYS]
for a, v in zip(attackers, victims):
    assert torch.equal(a.key, v.key), "kopia L3 ma inny klucz niż ofiara"  # type: ignore

def margin_loss(logits, target):
    correct = logits.gather(1, target[:, None]).squeeze(1)
    other = logits.clone()
    other.scatter_(1, target[:, None], float("-inf"))
    return (other.max(1).values - correct).clamp(max=KAPPA).mean()

def pgd_eot(models, x, target, eps=EPS, steps=STEPS):
    alpha = 2.5 * eps / steps
    x_adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        grad = torch.zeros_like(x)
        for m in models:
            x_in = x_adv.clone().requires_grad_(True)
            out = m(x_in)
            loss = (F.cross_entropy(out, target) if LOSS == "ce" else margin_loss(out, target)) / len(models)
            g, = torch.autograd.grad(loss, x_in)
            grad += g
        x_adv = x_adv + alpha * grad.sign()
        x_adv = (x + (x_adv - x).clamp(-eps, eps)).clamp(0, 1).detach()
    delta = ((x_adv - x) * 255).round() / 255
    return (x + delta).clamp(0, 1).detach()

shard = Subset(in100_val, range(SHARD * PER_SHARD, (SHARD + 1) * PER_SHARD))
dl = DataLoader(shard, batch_size=50, shuffle=False, num_workers=4)

names = [f"att{k}" for k in KEYS] + [f"key{k}" for k in KEYS]
models = dict(zip(names, attackers + victims))
correct = {n: {"clean": 0, "adv": 0} for n in names}
any_correct = 0
total = 0
torch.manual_seed(SHARD)
for data, target in dl:
    data, target = data.to(device), target.to(device)
    data_adv = pgd_eot(attackers, data, target)

    max_d = (data_adv - data).abs().max().item() * 255
    assert max_d <= EPS * 255 + 1e-3, f"ℓ∞ złamane: {max_d:.4f}"

    with torch.no_grad():
        ok_any = torch.zeros_like(target, dtype=torch.bool)
        for n, m in models.items():
            correct[n]["clean"] += (m(data).argmax(1) == target).sum().item()
            ok = m(data_adv).argmax(1) == target
            correct[n]["adv"] += ok.sum().item()
            if n.startswith("key"):
                ok_any |= ok
        any_correct += ok_any.sum().item()
    total += len(data)

    vic = sum(correct[f"key{k}"]["adv"] for k in KEYS) / (len(KEYS) * total)
    att = sum(correct[f"att{k}"]["adv"] for k in KEYS) / (len(KEYS) * total)
    print(f"L3 {TAG} część {SHARD}: {total}/{PER_SHARD}  max|δ|·255 = {max_d:.2f}  "
          f"zespół L3 = {att:.3f}  ofiara (śr. 5 kluczy) = {vic:.3f}  "
          f"przy którymś kluczu = {any_correct / total:.3f}")

torch.save({"correct": correct, "any_correct": any_correct, "total": total, "shard": SHARD,
            "eps": EPS, "steps": STEPS, "loss": LOSS, "kappa": KAPPA, "attacker_seed": SEED},
           OUT / f"encpe_l3_seed{SEED}_{TAG}_shard{SHARD}.pt")
