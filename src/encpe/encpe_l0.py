import sys, os
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]
sys.path.insert(0, "/data/mmaciag/secret-eval/src/encpe")
from common import *
from autoattack import AutoAttack

EPS = 4 / 255

class PublicIN100(nn.Module):
    def __init__(self, backbone, idx):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("idx", idx)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.backbone((x - self.mean) / self.std)[:, self.idx]

public = PublicIN100(copy.deepcopy(backbone), idx.clone()).to(device).eval()
for p in public.parameters():
    p.requires_grad_(False)

xs, ys = zip(*[(x, y) for x, y in in100_full_dl])
x_all, y_all = torch.cat(xs).to(device), torch.cat(ys).to(device)
N = len(y_all)
print(f"obrazów: {N}")

adversary = AutoAttack(public, norm="Linf", eps=EPS, version="standard", device=device)
x_adv = adversary.run_standard_evaluation(x_all, y_all, bs=50)

delta = ((x_adv - x_all) * 255).round() / 255
x_adv = (x_all + delta).clamp(0, 1)

max_d = (x_adv - x_all).abs().max().item() * 255
assert max_d <= EPS * 255 + 1e-3, f"ℓ∞ złamane: {max_d:.4f}"
with torch.no_grad():
    pub_clean = sum((public(x_all[i:i+50]).argmax(1) == y_all[i:i+50]).sum().item()
                    for i in range(0, N, 50)) / N * 100
    pub_adv   = sum((public(x_adv[i:i+50]).argmax(1) == y_all[i:i+50]).sum().item()
                    for i in range(0, N, 50)) / N * 100
print(f"max|δ| [/255]: {max_d:.3f}   zakres x_adv: [{x_adv.min().item():.3f}, {x_adv.max().item():.3f}]")
print(f"publiczny: czyste {pub_clean:.2f}%   AA {pub_adv:.2f}%   (oczekiwane ≈ 90 / ≈ 0)")

torch.save({"x_adv_uint8": (x_adv * 255).round().to(torch.uint8).cpu(), "y": y_all.cpu(),
            "eps": EPS, "norm": "Linf", "version": "standard", "N": N, "subset": "val.X full",
            "pub_clean": pub_clean, "pub_adv": pub_adv},
           OUT / f"encpe_l0_public_N{N}.pt")

adv_dl   = DataLoader(torch.utils.data.TensorDataset(x_adv.cpu(), y_all.cpu()), batch_size=50)
clean_dl = DataLoader(torch.utils.data.TensorDataset(x_all.cpu(), y_all.cpu()), batch_size=50)
cols = torch.arange(100, device=device)

rows = {}
for seed in range(5):
    ck = torch.load(OUTPUTS / f"encpe_v2_key{seed}.pt", map_location="cpu", weights_only=False)
    model = make_defense(backbone, ck["key"], idx)
    model.backbone.stem.load_state_dict(ck["stem"])
    model.backbone.head.load_state_dict(ck["head"])
    model = model.to(device).eval()
    rows[seed] = {"clean": accuracy(model, clean_dl, cols), "L0": accuracy(model, adv_dl, cols)}
    print(f"klucz {seed}: czyste {rows[seed]['clean']:.2f}%  (500 img: {ck['acc']:.1f})   "
          f"L0 {rows[seed]['L0']:.2f}%")
    del model

c = torch.tensor([r["clean"] for r in rows.values()])
a = torch.tensor([r["L0"] for r in rows.values()])
print(f"\nśrednio: czyste {c.mean():.2f} ± {c.std():.2f}   L0 {a.mean():.2f} ± {a.std():.2f}")
torch.save({"per_key": rows, "clean_mean": c.mean().item(), "clean_std": c.std().item(),
            "L0_mean": a.mean().item(), "L0_std": a.std().item(), "N": N, "eps": EPS,
            "pub_clean": pub_clean, "pub_adv": pub_adv},
           OUT / f"encpe_l0_N{N}.pt")
