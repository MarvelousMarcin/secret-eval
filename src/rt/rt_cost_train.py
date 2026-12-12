from dataset import ImageNetVal
import torchvision.transforms as tt
from torch.utils.data import DataLoader, Dataset
import torch
import sys, torch
RT_SRC = "/data/mmaciag/repos/robustness-tokens/src"
sys.path.insert(0, RT_SRC)
import torch.nn as nn

from models import dinov2  # type: ignore
from attacks.pgd import pgd_attack  # type: ignore

SEED = int(sys.argv[1])
GPU = int(sys.argv[2])
STEPS = int(sys.argv[3])

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEVICE = f"cuda:{GPU}"
torch.cuda.set_device(GPU)
torch.manual_seed(SEED)
BATCH = 8
N = 1600

train_tf = tt.Compose([
    tt.Resize((224, 224)),
    tt.ToTensor(),
    tt.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

train_ds = ImageNetVal(N, train_tf, mode="train")
train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=8, pin_memory=True)

model = dinov2.get_model("dinov2_vits14", n_rtokens=10).to(DEVICE)
model.model.requires_grad_(False)

optim = torch.optim.Adam(model.get_trainable_parameters(), lr=1e-3, maximize=True)
criterion = nn.CosineSimilarity()


for i, (data, _) in enumerate(train_dl):
    if i == STEPS:
        break
    data = data.to(DEVICE)
    model.enable_robust = False

    data_adv = pgd_attack(model, data)

    with torch.no_grad():
        output = model(data)

    model.enable_robust = True
    loss = criterion(model(data), output).mean() + criterion(model(data_adv), output).mean()
    optim.zero_grad()
    loss.backward()
    optim.step()

    if i % 20 == 0:
        print(f"Step {i}, loss: {loss.item()}")

model.store_rtokens(f"/data/mmaciag/secret-eval/output/rt_cost_tokens_s_seed{SEED}_steps{STEPS}.pt")
