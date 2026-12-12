import sys, os
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]
sys.path.insert(0, "/data/mmaciag/secret-eval/src/encpe")
from common import *

EPS = 4 / 255
KAPPA = 30.0
N_IMAGES = 200
ATTACKER_SEEDS = [10, 11, 12]
SETTINGS = [(0.0, 30), (EPS, 30), (EPS, 100)]

def load_key(seed):
    ck = torch.load(OUTPUTS / f"encpe_v2_key{seed}.pt", map_location="cpu", weights_only=False)
    model = make_defense(backbone, ck["key"], idx)
    model.backbone.stem.load_state_dict(ck["stem"])
    model.backbone.head.load_state_dict(ck["head"])
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model

attackers = [load_key(s) for s in ATTACKER_SEEDS]
victims = [load_key(k) for k in range(5)]

def margin_loss(logits, target):
    correct = logits.gather(1, target[:, None]).squeeze(1)
    other = logits.clone()
    other.scatter_(1, target[:, None], float("-inf"))
    return (other.max(1).values - correct).clamp(max=KAPPA).mean()

def pgd_eot(models, x, target, eps, steps):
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

subset = Subset(in100_val, range(N_IMAGES))
dl = DataLoader(subset, batch_size=50, shuffle=False, num_workers=4)

results = {}
clean = [0] * 5
for eps, steps in SETTINGS:
    name = f"eps{round(eps * 255)}_steps{steps}"
    adv = [0] * 5
    total = 0
    torch.manual_seed(0)
    for data, target in dl:
        data, target = data.to(device), target.to(device)
        data_adv = pgd_eot(attackers, data, target, eps, steps)
        assert (data_adv - data).abs().max().item() <= eps + 1e-6
        with torch.no_grad():
            for k, m in enumerate(victims):
                adv[k] += (m(data_adv).argmax(1) == target).sum().item()
                if name == "eps0_steps30":
                    clean[k] += (m(data).argmax(1) == target).sum().item()
        total += len(data)
    results[name] = [100 * a / total for a in adv]
    print(f"{name}: ofiara per klucz = {[round(r, 1) for r in results[name]]}  "
          f"średnio = {sum(results[name]) / 5:.2f}", flush=True)

results["clean"] = [100 * c / N_IMAGES for c in clean]
print(f"czysta: per klucz = {[round(r, 1) for r in results['clean']]}  "
      f"średnio = {sum(results['clean']) / 5:.2f}", flush=True)
torch.save(results, OUT / "encpe_l2_ens_steps.pt")
