import sys, os
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]
sys.path.insert(0, "/data/mmaciag/secret-eval/src/encpe")
from common import *

KEYS = [0, 1, 2, 3, 4]
OWN_SEEDS = [10, 11, 12]
L3_SEED = 20

def load_ck(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = make_defense(backbone, ck["key"], idx)
    model.backbone.stem.load_state_dict(ck["stem"])
    model.backbone.head.load_state_dict(ck["head"])
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model

public = make_defense(backbone, torch.arange(147), idx).to(device).eval()
public.requires_grad_(False)
victims = [load_ck(OUTPUTS / f"encpe_v2_key{k}.pt") for k in KEYS]
own = {s: load_ck(OUTPUTS / f"encpe_v2_key{s}.pt") for s in OWN_SEEDS}
l3 = [load_ck(OUTPUTS / f"encpe_l3_key{k}_seed{L3_SEED}.pt") for k in KEYS]

def grad_and_pred(model, x, y):
    x = x.clone().requires_grad_(True)
    out = model(x)
    g, = torch.autograd.grad(F.cross_entropy(out, y, reduction="sum"), x)
    return g.flatten(1), out.argmax(1).detach()

subset = Subset(in100_val, list(range(0, 5000, 5)))
dl = DataLoader(subset, batch_size=50, shuffle=False, num_workers=4)

pairs = [(k, n) for k in KEYS for n in ["L1"] + [f"L2_{s}" for s in OWN_SEEDS] + ["L3"]]
sums = {p: [0.0, 0.0] for p in pairs}
total = 0
for data, target in dl:
    data, target = data.to(device), target.to(device)
    g_pub, p_pub = grad_and_pred(public, data, target)
    g_own = {s: grad_and_pred(m, data, target) for s, m in own.items()}
    for k in KEYS:
        g_v, p_v = grad_and_pred(victims[k], data, target)
        copies = {"L1": (g_pub, p_pub), "L3": grad_and_pred(l3[k], data, target),
                  **{f"L2_{s}": g_own[s] for s in OWN_SEEDS}}
        for n, (g_c, p_c) in copies.items():
            sums[(k, n)][0] += (p_c == p_v).sum().item()
            sums[(k, n)][1] += F.cosine_similarity(g_c, g_v, dim=1).sum().item()
    total += len(data)
    print(f"{total}/1000", flush=True)

results = {p: (100 * a / total, c / total) for p, (a, c) in sums.items()}
for n in ["L1"] + [f"L2_{s}" for s in OWN_SEEDS] + ["L3"]:
    agr = [results[(k, n)][0] for k in KEYS]
    cos = [results[(k, n)][1] for k in KEYS]
    print(f"{n:6s}  zgodność = {sum(agr) / 5:.1f}%   kosinus gradientów = {sum(cos) / 5:.3f}", flush=True)
torch.save(results, OUT / "encpe_b1_similarity.pt")
