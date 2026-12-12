import sys, os
SHARD = int(sys.argv[1])
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[2]
TARGET = sys.argv[3] if len(sys.argv) > 3 else "pool"
M = int(sys.argv[4]) if len(sys.argv) > 4 else 1
QUERIES = int(sys.argv[5]) if len(sys.argv) > 5 else 5000
sys.path.insert(0, "/data/mmaciag/secret-eval/src/encpe")
from common import *
from autoattack.square import SquareAttack

EPS = 4 / 255
N_SHARDS = 4

def load_key(seed):
    ck = torch.load(OUTPUTS / f"encpe_v2_key{seed}.pt", map_location="cpu", weights_only=False)
    model = make_defense(backbone, ck["key"], idx)
    model.backbone.stem.load_state_dict(ck["stem"])
    model.backbone.head.load_state_dict(ck["head"])
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model

class PublicIN100(nn.Module):
    def __init__(self, backbone, idx):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("idx", idx)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
    def forward(self, x):
        return self.backbone((x - self.mean) / self.std)[:, self.idx]

class RandomKey(nn.Module):
    def __init__(self, models, m):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.m = m
    @torch.no_grad()
    def forward(self, x):
        out = torch.zeros(x.size(0), 100, device=x.device)
        for _ in range(self.m):
            k = torch.randint(len(self.models), (x.size(0),), device=x.device)
            for i, model in enumerate(self.models):
                mask = k == i
                if mask.any():
                    out[mask] += model(x[mask])
        return out / self.m

victims = [load_key(k) for k in range(5)]
if TARGET == "pool":
    attacked = RandomKey(victims, M)
elif TARGET.startswith("key"):
    attacked = victims[int(TARGET[3:])]
else:
    attacked = PublicIN100(copy.deepcopy(backbone), idx.clone()).to(device).eval()
    attacked.requires_grad_(False)


subset = list(range(0, 5000, 5))[SHARD::N_SHARDS]
xs, ys = zip(*[in100_val[i] for i in subset])
x_all, y_all = torch.stack(xs).to(device), torch.tensor(ys).to(device)

torch.manual_seed(SHARD)
sq = SquareAttack(attacked, p_init=0.8, n_queries=QUERIES, eps=EPS, norm="Linf",
                  n_restarts=1, seed=SHARD, verbose=False, device=device, resc_schedule=False)
x_adv = sq.perturb(x_all, y_all)

delta = ((x_adv - x_all) * 255).round() / 255
x_adv = (x_all + delta).clamp(0, 1)
max_d = (x_adv - x_all).abs().max().item() * 255
assert max_d <= EPS * 255 + 1e-3, f"ℓ∞ złamane: {max_d:.4f}"

res = {"N": len(y_all), "target": TARGET, "M": M, "queries": QUERIES, "shard": SHARD}
with torch.no_grad():
    if TARGET == "pool" or TARGET.startswith("key"):
        ok_any = torch.zeros_like(y_all, dtype=torch.bool)
        for k, m in enumerate(victims):
            res[f"key{k}"] = {"clean": (m(x_all).argmax(1) == y_all).sum().item(),
                              "adv": (m(x_adv).argmax(1) == y_all).sum().item()}
            ok_any |= m(x_adv).argmax(1) == y_all
        res["any_correct"] = ok_any.sum().item()
        vic = sum(res[f"key{k}"]["adv"] for k in range(5)) / (5 * len(y_all))
        cln = sum(res[f"key{k}"]["clean"] for k in range(5)) / (5 * len(y_all))
        print(f"{TARGET} M={M} część {SHARD}: max|δ|·255 = {max_d:.2f}  czyste {cln:.3f}  "
              f"po Square {vic:.3f}  poprawne przy którymś kluczu {res['any_correct'] / len(y_all):.3f}")
    else:
        res["public"] = {"clean": (attacked(x_all).argmax(1) == y_all).sum().item(),
                         "adv": (attacked(x_adv).argmax(1) == y_all).sum().item()}
        print(f"public część {SHARD}: max|δ|·255 = {max_d:.2f}  "
              f"czyste {res['public']['clean'] / len(y_all):.3f}  po Square {res['public']['adv'] / len(y_all):.3f}")

torch.save(res, OUT / f"encpe_q_{TARGET}_M{M}_q{QUERIES}_shard{SHARD}.pt")
