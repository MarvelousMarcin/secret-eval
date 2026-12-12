import sys, os
K = int(sys.argv[1])
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[2]
sys.path.insert(0, "/data/mmaciag/secret-eval/src/encpe")
from common import *

EPS = 4 / 255
STEPS = 30
KAPPA = 30.0
L3_SEED = 20
OWN_SEEDS = [10, 11, 12]
KEYS = [0, 1, 2, 3, 4]
KNOWN = KEYS[:K]
UNKNOWN = KEYS[K:]

def load_ck(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = make_defense(backbone, ck["key"], idx)
    model.backbone.stem.load_state_dict(ck["stem"])
    model.backbone.head.load_state_dict(ck["head"])
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model

attackers = [load_ck(OUTPUTS / f"encpe_l3_key{k}_seed{L3_SEED}.pt") for k in KNOWN] \
          + [load_ck(OUTPUTS / f"encpe_v2_key{s}.pt") for s in OWN_SEEDS]
victims = [load_ck(OUTPUTS / f"encpe_v2_key{k}.pt") for k in KEYS]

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
            loss = margin_loss(m(x_in), target) / len(models)
            g, = torch.autograd.grad(loss, x_in)
            grad += g
        x_adv = x_adv + alpha * grad.sign()
        x_adv = (x + (x_adv - x).clamp(-eps, eps)).clamp(0, 1).detach()
    delta = ((x_adv - x) * 255).round() / 255
    return (x + delta).clamp(0, 1).detach()

subset = Subset(in100_val, list(range(0, 5000, 5)))
dl = DataLoader(subset, batch_size=50, shuffle=False, num_workers=4)

clean = [0] * 5
adv = [0] * 5
any_correct = 0
total = 0
torch.manual_seed(0)
for data, target in dl:
    data, target = data.to(device), target.to(device)
    data_adv = pgd_eot(attackers, data, target)
    assert (data_adv - data).abs().max().item() <= EPS + 1e-6

    with torch.no_grad():
        ok_any = torch.zeros_like(target, dtype=torch.bool)
        for k, m in enumerate(victims):
            clean[k] += (m(data).argmax(1) == target).sum().item()
            ok = m(data_adv).argmax(1) == target
            adv[k] += ok.sum().item()
            ok_any |= ok
        any_correct += ok_any.sum().item()
    total += len(data)

    per = [100 * a / total for a in adv]
    known = sum(per[k] for k in KNOWN) / len(KNOWN)
    unknown = sum(per[k] for k in UNKNOWN) / len(UNKNOWN) if UNKNOWN else float("nan")
    print(f"k={K}: {total}/1000  znane = {known:.1f}  nieznane = {unknown:.1f}  "
          f"pula = {sum(per) / 5:.2f}  przy którymś kluczu = {100 * any_correct / total:.1f}",
          flush=True)

torch.save({"K": K, "known": KNOWN, "clean": clean, "adv": adv, "any_correct": any_correct,
            "total": total, "eps": EPS, "steps": STEPS, "kappa": KAPPA,
            "l3_seed": L3_SEED, "own_seeds": OWN_SEEDS},
           OUT / f"encpe_l3_partial_k{K}.pt")
