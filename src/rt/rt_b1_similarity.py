import sys, torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as tt
from torch.utils.data import DataLoader
from dataset import ImageNetVal

RT_SRC = "/data/mmaciag/repos/robustness-tokens/src"
sys.path.insert(0, RT_SRC)
from models import dinov2  # type: ignore

GPU = int(sys.argv[1])
DEVICE = f"cuda:{GPU}"
torch.cuda.set_device(GPU)
N = 1000
SEEDS = [1, 2, 3]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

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

def load_dino(tokens):
    m = dinov2.get_model("dinov2_vits14", n_rtokens=10).to(DEVICE).eval()
    m.load_rtokens(tokens, device=DEVICE)
    m.requires_grad_(False)
    return m

head = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_lc", layers=1).linear_head.to(DEVICE).eval()  # type: ignore
head.requires_grad_(False)

dino_victim = load_dino(f"{RT_SRC}/../weights/dinov2/small.pt")
victim = Classificator(dino_victim, head, enable_robust=True).to(DEVICE)
copies = {"L1": Classificator(dino_victim, head, enable_robust=False).to(DEVICE)}
for s in SEEDS:
    dino_s = load_dino(f"/data/mmaciag/secret-eval/output/rt_tokens_l2_seed{s}.pt")
    copies[f"L2_{s}"] = Classificator(dino_s, head, enable_robust=True).to(DEVICE)

def grad_and_pred(model, x, y):
    x = x.clone().requires_grad_(True)
    out = model(x)
    g, = torch.autograd.grad(F.cross_entropy(out, y, reduction="sum"), x)
    return g.flatten(1), out.argmax(1).detach()

squash_tf = tt.Compose([tt.Resize((224, 224)), tt.ToTensor()])
dl = DataLoader(ImageNetVal(N, squash_tf, mode="validation"), batch_size=50, shuffle=False, num_workers=8)

sums = {n: [0.0, 0.0] for n in copies}
total = 0
for data, target in dl:
    data, target = data.to(DEVICE), target.to(DEVICE)
    g_v, p_v = grad_and_pred(victim, data, target)
    for n, m in copies.items():
        g_c, p_c = grad_and_pred(m, data, target)
        sums[n][0] += (p_c == p_v).sum().item()
        sums[n][1] += F.cosine_similarity(g_c, g_v, dim=1).sum().item()
    total += len(data)
    print(f"{total}/{N}", flush=True)

results = {n: (100 * a / total, c / total) for n, (a, c) in sums.items()}
for n, (agr, cos) in results.items():
    print(f"{n:6s}  zgodność = {agr:.1f}%   kosinus gradientów = {cos:.3f}", flush=True)
torch.save(results, "/data/mmaciag/secret-eval/output/rt_b1_similarity.pt")
