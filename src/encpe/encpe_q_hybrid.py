import sys, os
SHARD = int(sys.argv[1])
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[2]
QUERIES = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
sys.path.insert(0, "/data/mmaciag/secret-eval/src/encpe")
from common import *
from autoattack.square import SquareAttack

EPS = 4 / 255
STEPS = 30
KAPPA = 30.0
N_SHARDS = 4
ATTACKER_SEEDS = [10, 11, 12]

def load_key(seed):
    ck = torch.load(OUTPUTS / f"encpe_v2_key{seed}.pt", map_location="cpu", weights_only=False)
    model = make_defense(backbone, ck["key"], idx)
    model.backbone.stem.load_state_dict(ck["stem"])
    model.backbone.head.load_state_dict(ck["head"])
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model

class RandomKey(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)
    @torch.no_grad()
    def forward(self, x):
        out = torch.zeros(x.size(0), 100, device=x.device)
        k = torch.randint(len(self.models), (x.size(0),), device=x.device)
        for i, model in enumerate(self.models):
            mask = k == i
            if mask.any():
                out[mask] = model(x[mask])
        return out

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

class SquareFrom(SquareAttack):
    def start_from(self, x, x_init):
        self._init = (x_init - x) / self.eps
    def random_choice(self, shape):  # type: ignore
        if getattr(self, "_init", None) is not None and len(shape) == 4:
            init, self._init = self._init, None
            return init
        return super().random_choice(shape)

def evaluate(xa):
    res, ok_any = {}, torch.zeros_like(y_all, dtype=torch.bool)
    with torch.no_grad():
        for k, m in enumerate(victims):
            ok = m(xa).argmax(1) == y_all
            res[f"key{k}"] = ok.sum().item()
            ok_any |= ok
    res["any_correct"] = ok_any.sum().item()
    res["mean"] = sum(res[f"key{k}"] for k in range(5)) / (5 * len(y_all))
    return res

attackers = [load_key(s) for s in ATTACKER_SEEDS]
victims = [load_key(k) for k in range(5)]
pool = RandomKey(victims)

subset = list(range(0, 5000, 5))[SHARD::N_SHARDS]
xs, ys = zip(*[in100_val[i] for i in subset])
x_all, y_all = torch.stack(xs).to(device), torch.tensor(ys).to(device)

torch.manual_seed(SHARD)
x_l2 = torch.cat([pgd_eot(attackers, x_all[i:i+50], y_all[i:i+50])
                  for i in range(0, len(y_all), 50)])

sq = SquareFrom(pool, p_init=0.8, n_queries=QUERIES, eps=EPS, norm="Linf",
                n_restarts=1, seed=SHARD, verbose=False, device=device, resc_schedule=False)
sq.init_hyperparam(x_all)
torch.manual_seed(SHARD)
sq.start_from(x_all, x_l2)
_, x_adv = sq.attack_single_run(x_all, y_all)

delta = ((x_adv - x_all) * 255).round() / 255
x_adv = (x_all + delta).clamp(0, 1)
max_d = (x_adv - x_all).abs().max().item() * 255
assert max_d <= EPS * 255 + 1e-3, f"ℓ∞ złamane: {max_d:.4f}"

res = {"N": len(y_all), "shard": SHARD, "queries": QUERIES, "kappa": KAPPA,
       "clean": evaluate(x_all), "l2": evaluate(x_l2), "hybrid": evaluate(x_adv)}
print(f"część {SHARD}: max|δ|·255 = {max_d:.2f}  czyste {res['clean']['mean']:.3f}  "
      f"L2-ens {res['l2']['mean']:.3f}  hybryda {res['hybrid']['mean']:.3f}  "
      f"poprawne przy którymś kluczu {res['hybrid']['any_correct'] / len(y_all):.3f}")
torch.save(res, OUT / f"encpe_q_hybrid_q{QUERIES}_shard{SHARD}.pt")
