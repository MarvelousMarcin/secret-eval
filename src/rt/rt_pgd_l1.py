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

RT_SRC = "/data/mmaciag/repos/robustness-tokens/src"
sys.path.insert(0, RT_SRC)

from models import dinov2  # type: ignore
from attacks.pgd import pgd_attack  # type: ignore

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

VAL = "/data/imagenet1k/data/validation-00000-of-00014.parquet"
N = 50_000
DEVICE = "cuda:2"
BATCH = 128
torch.cuda.set_device(2)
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

class ImageNetVal(Dataset):
    def __init__(self, N, tf):
        super().__init__()
        self.tf = tf

        files = sorted(glob.glob("/data/imagenet1k/data/validation-*.parquet"))
        self.images = []
        self.labels = []
        for file in files:
            table = pq.read_table(file).to_pylist()
            self.images += [row['image']['bytes'] for row in table]
            self.labels += [row['label'] for row in table]

            if len(self.images) >= N:
                break

        self.images = self.images[:N]
        self.labels = self.labels[:N]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.tf(Image.open(io.BytesIO(self.images[i])).convert("RGB")), self.labels[i]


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


imagenet_ds_squash = ImageNetVal(N, squash_tf)
imagenet_squash_dl = DataLoader(imagenet_ds_squash, batch_size=BATCH, shuffle=False, num_workers=8)

dino = dinov2.get_model("dinov2_vitb14", n_rtokens=10).to(DEVICE).eval()
dino.load_rtokens(f"{RT_SRC}/../weights/dinov2/base.pt", device=DEVICE)
classificator = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_lc", layers=1)
head = classificator.linear_head.to(DEVICE).eval()  # type: ignore

victim = Classificator(dino, head, enable_robust=True).to(DEVICE)
surrogate = Classificator(dino, head, enable_robust=False).to(DEVICE)

models = {"victim": victim, "surrogate": surrogate}
correct = {"victim": 0, "surrogate": 0}
total = 0
for data, target in imagenet_squash_dl:
    data, target = data.to(DEVICE), target.to(DEVICE)
    adv_img = pgd(surrogate, data, target, psnr_limit=False)
    adv_img_psrn = pgd(surrogate, data, target, psnr_limit=True)

    print(f"ADV IMG {(adv_img - data).abs().max().item()*255}")
    print(f"ADV IMG PSRN {(adv_img_psrn - data).abs().max().item()*255}")

    mse = ((adv_img_psrn - data) ** 2).mean(dim=(1, 2, 3))
    psnr = 10 * torch.log10(1 / mse)
    print(f"PSNR ADV IMG PSRN = {psnr.min().item()}")

    mse = ((adv_img - data) ** 2).mean(dim=(1, 2, 3))
    psnr = 10 * torch.log10(1 / mse)
    print(f"PSNR ADV IMG  = {(psnr < 40).sum().item()}")

    for model_name, model in models.items():
        with torch.no_grad():
            correct[model_name] += (model(adv_img_psrn).argmax(1) == target).sum().item()
    total += len(target)


print(f"victim = {correct['victim'] / total} surrogate = {correct['surrogate'] / total}")

torch.save({"eps": "8/255", "steps": 30, "psnr_limit": True,
            "victim": correct['victim'] / total, "surrogate": correct['surrogate'] / total},
           f"/data/mmaciag/secret-eval/output/rt_pgd_l1_N{N}_b.pt")
