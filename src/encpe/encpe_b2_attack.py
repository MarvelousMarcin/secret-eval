import sys, os
RECIPE = sys.argv[1]
MODE = sys.argv[2]
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[3]
sys.path.insert(0, "/data/mmaciag/secret-eval/src/encpe")
from common import *

EPS = 4 / 255
STEPS = 30
KAPPA = 5.0 if MODE == "L4" else 30.0
VICTIM_SEED, ATTACKER_SEED = 0, 10

def load_ck(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = make_defense(backbone, ck["key"], idx)
    model.backbone.stem.load_state_dict(ck["stem"])
    model.backbone.head.load_state_dict(ck["head"])
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model

victim = load_ck(OUTPUTS / f"encpe_{RECIPE}_key{VICTIM_SEED}.pt")
if MODE == "L1":
    source = make_defense(backbone, torch.arange(147), idx).to(device).eval()
    source.requires_grad_(False)
elif MODE == "L2":
    source = load_ck(OUTPUTS / f"encpe_{RECIPE}_key{ATTACKER_SEED}.pt")
else:
    source = victim

def margin_loss(logits, target):
    correct = logits.gather(1, target[:, None]).squeeze(1)
    other = logits.clone()
    other.scatter_(1, target[:, None], float("-inf"))
    return (other.max(1).values - correct).clamp(max=KAPPA).mean()

def pgd(model, x, target, eps=EPS, steps=STEPS):
    alpha = 2.5 * eps / steps
    x_adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        g, = torch.autograd.grad(margin_loss(model(x_adv), target), x_adv)
        x_adv = x_adv + alpha * g.sign()
        x_adv = (x + (x_adv - x).clamp(-eps, eps)).clamp(0, 1).detach()
    delta = ((x_adv - x) * 255).round() / 255
    return (x + delta).clamp(0, 1).detach()

subset = Subset(in100_val, list(range(0, 5000, 5)))
dl = DataLoader(subset, batch_size=50, shuffle=False, num_workers=4)

c = {"victim_clean": 0, "victim_adv": 0, "source_clean": 0, "source_adv": 0}
total = 0
torch.manual_seed(0)
for data, target in dl:
    data, target = data.to(device), target.to(device)
    data_adv = pgd(source, data, target)
    assert (data_adv - data).abs().max().item() <= EPS + 1e-6
    with torch.no_grad():
        c["victim_clean"] += (victim(data).argmax(1) == target).sum().item()
        c["victim_adv"] += (victim(data_adv).argmax(1) == target).sum().item()
        c["source_clean"] += (source(data).argmax(1) == target).sum().item()
        c["source_adv"] += (source(data_adv).argmax(1) == target).sum().item()
    total += len(data)
    print(f"{RECIPE} {MODE}: {total}/1000  ofiara czysta = {100 * c['victim_clean'] / total:.1f}  "
          f"ofiara po ataku = {100 * c['victim_adv'] / total:.2f}  "
          f"źródło po ataku = {100 * c['source_adv'] / total:.2f}", flush=True)

torch.save({k: 100 * v / total for k, v in c.items()} | {"recipe": RECIPE, "mode": MODE, "kappa": KAPPA},
           OUT / f"encpe_b2_attack_{RECIPE}_{MODE}.pt")
