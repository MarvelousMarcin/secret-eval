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

RT_SRC = "/data/mmaciag/repos/robustness-tokens/src"
sys.path.insert(0, RT_SRC)

from models import dinov2  # type: ignore

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

VAL = "/data/imagenet1k/data/validation-00000-of-00014.parquet"
N = 50000
DEVICE = "cuda:1"
BATCH = 128

class Classificator(nn.Module):
    def __init__(self, backbone, head, enable_robust):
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
imagenet_ds_crop = ImageNetVal(N, crop_tf)
imagenet_squash_dl = DataLoader(imagenet_ds_squash, batch_size=BATCH, shuffle=False, num_workers=8)
imagenet_crop_dl = DataLoader(imagenet_ds_crop, batch_size=BATCH, shuffle=False, num_workers=8)


def acc(model, head, imagnet_dl, enable_robust):
    correct, total = 0, 0
    for data, target in imagnet_dl:
        data, target = data.to(DEVICE), target.to(DEVICE)
        fts = model(data, enable_robust=enable_robust)
        fts = torch.cat([fts[:, 0], fts[:, 1:].mean(dim=1)], dim=1)
        output = head(fts)
        correct += (output.argmax(1) == target).sum().item()
        total += len(target)
    return ( correct / total)

dino = dinov2.get_model("dinov2_vitb14", n_rtokens=10).to(DEVICE).eval()
dino.load_rtokens(f"{RT_SRC}/../weights/dinov2/base.pt", device=DEVICE)

classificator = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_lc", layers=1)
head = classificator.linear_head.to(DEVICE).eval()  # type: ignore

tf_list = {"squash": imagenet_squash_dl, "crop": imagenet_crop_dl}

with torch.no_grad():
    for name, dataloader in tf_list.items():
        acc_token = acc(dino, head, dataloader, True)
        acc_no_token = acc(dino, head, dataloader, False)
        print(f"----{name}----")
        print(f"acc token = {acc_token}")
        print(f"acc no token = {acc_no_token}")
