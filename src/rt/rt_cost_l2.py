import pyarrow.parquet as pq
import io
from PIL import Image
import torchvision.transforms as tt
import torch
import sys, torch
import glob
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
import torch.nn.functional as F
from dataset import ImageNetVal

RT_SRC = "/data/mmaciag/repos/robustness-tokens/src"
sys.path.insert(0, RT_SRC)

SEED = int(sys.argv[1])
GPU = int(sys.argv[2])
STEPS = int(sys.argv[3])


from models import dinov2  # type: ignore

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

VAL = "/data/imagenet1k/data/validation-00000-of-00014.parquet"
N = 5000
DEVICE = f"cuda:{GPU}"
BATCH = 128
torch.cuda.set_device(GPU)
torch.manual_seed(0)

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

squash_tf = tt.Compose([
    tt.Resize((224, 224)),
    tt.ToTensor()
])

def pgd(model, data, target, epsilon=8/255, steps=30, psnr_limit=False):
    data = data.clone().detach()
    adv_img = data.clone()

    alpha = 2.5 * epsilon / steps
    adv_img = adv_img + torch.empty_like(adv_img).uniform_(-epsilon, epsilon)
    adv_img = adv_img.clamp(0, 1)

    for _ in range(steps):
        adv_img.requires_grad_(True)
        output = model(adv_img)
        loss = F.cross_entropy(output, target)

        grad, = torch.autograd.grad(loss, adv_img)

        adv_img = adv_img + alpha * grad.sign()
        adv_img = (data + (adv_img - data).clamp(-epsilon, epsilon)).clamp(0, 1).detach()

        if psnr_limit:
            delta = adv_img - data
            l2 = delta.flatten(1).norm(dim=1)
            limit = (1e-4 * delta[0].numel()) ** 0.5
            factor = (limit / l2).clamp(max=1)
            adv_img = (data + delta * factor.view(-1, 1, 1, 1)).detach()

    delta = adv_img - data
    while True:
        delta_q = (delta * 255).round() / 255
        if not psnr_limit:
            break
        mse = (delta_q ** 2).mean(dim=(1, 2, 3))
        too_big = 10 * torch.log10(1 / mse) < 40
        if not too_big.any():
            break
        shrink = 1 - 0.01 * too_big.float()
        delta = delta * shrink.view(-1, 1, 1, 1)
    return (data + delta_q).detach()


val_ds = ImageNetVal(N, squash_tf, mode="validation")
val_dl = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=8)

dino_victim = dinov2.get_model("dinov2_vits14", n_rtokens=10).to(DEVICE).eval()
dino_victim.load_rtokens(f"{RT_SRC}/../weights/dinov2/small.pt", device=DEVICE)

dino_l2 = dinov2.get_model("dinov2_vits14", n_rtokens=10).to(DEVICE).eval()
dino_l2.load_rtokens(f"/data/mmaciag/secret-eval/output/rt_cost_tokens_s_seed{SEED}_steps{STEPS}.pt", device=DEVICE)


classificator = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_lc", layers=1)
head = classificator.linear_head.to(DEVICE).eval()  # type: ignore

victim = Classificator(dino_victim, head, enable_robust=True).to(DEVICE)
own = Classificator(dino_l2, head, enable_robust=True).to(DEVICE)
surrogate = Classificator(dino_victim, head, enable_robust=False).to(DEVICE)

total = 0
correct = {"victim": 0, "surrogate": 0, "own": 0, "clean": 0}

for data, target in val_dl:
    data, target = data.to(DEVICE), target.to(DEVICE)
    adv_img = pgd(own, data, target, psnr_limit=True)

    with torch.no_grad():
        correct["own"] += (own(adv_img).argmax(dim=1) == target).sum().item()
        correct["victim"] += (victim(adv_img).argmax(dim=1) == target).sum().item()
        correct["surrogate"] += (surrogate(adv_img).argmax(dim=1) == target).sum().item()
        correct["clean"] += (own(data).argmax(dim=1) == target).sum().item()

    total += data.size(0)

results = {name: c / total for name, c in correct.items()}
print(results)

torch.save({"eps": "8/255", "steps": 30, "psnr_limit": True,
            "tokens": f"rt_cost_tokens_s_seed{SEED}_steps{STEPS}.pt", "train_steps": STEPS, **results},
           f"/data/mmaciag/secret-eval/output/rt_cost_l2_s_N{N}_seed{SEED}_steps{STEPS}.pt")
