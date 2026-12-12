import pyarrow.parquet as pq
import io
from PIL import Image
import torchvision.transforms as tt
import torch
import typing
import sys, torch
import glob
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
from tqdm import tqdm
import json

RT_SRC = "/data/mmaciag/repos/robustness-tokens/src"
sys.path.insert(0, RT_SRC)

from models import dinov2  # type: ignore
from attacks.pgd import pgd_attack  # type: ignore

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

VAL = "/data/imagenet1k/data/validation-00000-of-00014.parquet"
N = 50_000
DEVICE = "cuda:1"
BATCH = 128
torch.cuda.set_device(1)
torch.manual_seed(0)

class Classificator(nn.Module):
    def __init__(self, backbone, head, enable_robust):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.enable_robust = enable_robust

    def forward(self, x):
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
    tt.ToTensor(),
    tt.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])

crop_tf = tt.Compose([
    tt.Resize(256),
    tt.CenterCrop(224),
    tt.ToTensor(),
    tt.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])

imagenet_ds_squash = ImageNetVal(N, squash_tf)
imagenet_squash_dl = DataLoader(imagenet_ds_squash, batch_size=BATCH, shuffle=False, num_workers=8)

imagenet_ds_crop = ImageNetVal(N, crop_tf)
imagenet_crop_dl = DataLoader(imagenet_ds_crop, batch_size=BATCH, shuffle=False, num_workers=8)

dino = dinov2.get_model("dinov2_vitb14", n_rtokens=10).to(DEVICE).eval()
dino.load_rtokens(f"{RT_SRC}/../weights/dinov2/base.pt", device=DEVICE)
classificator = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_lc", layers=1)
head = classificator.linear_head.to(DEVICE).eval()  # type: ignore

victim = Classificator(dino, head, enable_robust=True)
surrogate = Classificator(dino, head, enable_robust=False)

models = {"victim": victim, "surrogate": surrogate}
correct = {"victim": 0, "surrogate": 0}
total = 0
for data, target in tqdm(imagenet_squash_dl):
    data, target = data.to(DEVICE), target.to(DEVICE)
    adv_img = pgd_attack(surrogate, data, target=target)
    for model_name, model in models.items():
        with torch.no_grad():
            correct[model_name] += (model(adv_img).argmax(1) == target).sum().item()
    total += len(target)

print(f"attak on victim = {correct['victim'] / total} attak on surrogate = {correct['surrogate'] / total}")

torch.save({"steps": 30, "lr":1e-2, "max_mse":"1e-4", "victim": correct['victim'] / total , "surrogate": correct['surrogate'] / total}, f"secret-eval/output/rt_pgd_attack_l0_N{N}_b.pt")
