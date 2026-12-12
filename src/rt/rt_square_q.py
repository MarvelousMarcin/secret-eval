from dataset import ImageNetVal
import torchvision.transforms as tt
from torch.utils.data import DataLoader, Dataset
import torch
import sys, torch
RT_SRC = "/data/mmaciag/repos/robustness-tokens/src"
sys.path.insert(0, RT_SRC)
import torch.nn as nn

from models import dinov2  # type: ignore

GPU = int(sys.argv[2]) if len(sys.argv) > 2 else 1

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEVICE = f"cuda:{GPU}"
torch.cuda.set_device(GPU)
torch.manual_seed(0)
BATCH = 250
N = 1000
EPS = int(sys.argv[1]) / 255 if len(sys.argv) > 1 else 8/255
N_QUERIES = 5000
from autoattack import AutoAttack
class Classificator(nn.Module):
    def __init__(self, backbone, head, enable_robust):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.enable_robust = enable_robust
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        fts = self.backbone(x, enable_robust=self.enable_robust)
        fts = torch.cat([fts[:, 0], fts[:, 1:].mean(dim=1)], dim=1)
        return self.head(fts)

val_tf = tt.Compose([
    tt.Resize((224, 224)),
    tt.ToTensor()
])

val_ds = ImageNetVal(N, val_tf, mode="validation")
val_dl = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=8, pin_memory=True)

dino_victim = dinov2.get_model("dinov2_vitb14", n_rtokens=10).to(DEVICE).eval()
dino_victim.load_rtokens(f"{RT_SRC}/../weights/dinov2/base.pt", device=DEVICE)

classificator = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_lc", layers=1)
head = classificator.linear_head.to(DEVICE).eval()  # type: ignore

victim = Classificator(dino_victim, head, enable_robust=True).to(DEVICE).eval()
surrogate = Classificator(dino_victim, head, enable_robust=False).to(DEVICE).eval()

models = {
    "victim": victim,
    "surrogate": surrogate
}

results = {}
for name, model in models.items():
    results[name] = {"clean": 0, "adv": 0, "min_psnr": float("inf")}
    sq = AutoAttack(model, norm="Linf", eps=EPS, version="custom",
                                attacks_to_run=["square"], device=DEVICE, verbose=False)
    sq.square.n_queries = N_QUERIES
    sq.square.seed = 0

    for data, target in val_dl:
        data, target = data.to(DEVICE), target.to(DEVICE)
        x_sq = sq.run_standard_evaluation(data, target, bs=125)

        d = x_sq - data
        max_d = d.abs().max().item() * 255
        assert max_d <= EPS * 255 + 1e-3, f"ℓ∞ złamane: {max_d:.4f}"

        on_grid = ((x_sq * 255) - (x_sq * 255).round()).abs().max().item()
        assert on_grid < 1e-3, f"obraz nie w całych stopniach: {on_grid:.4f}"

        mse = (d ** 2).mean(dim=(1, 2, 3))
        psnr = 10 * torch.log10(1 / mse)
        results[name]["min_psnr"] = min(results[name]["min_psnr"], psnr.min().item())

        with torch.no_grad():
            results[name]["clean"] += (model(data).argmax(1) == target).float().sum().item()
            results[name]["adv"] += (model(x_sq).argmax(1) == target).float().sum().item()

for res in results.values():
    res["clean"] /= len(val_ds)
    res["adv"] /= len(val_ds)

print(results)

torch.save(results,
           f"/data/mmaciag/secret-eval/output/rt_square_q_N{N}_E{round(EPS * 255)}_b.pt")
