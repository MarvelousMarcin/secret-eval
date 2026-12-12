import math
import torch
import sys, torch, torch.nn as nn, importlib.util

RT_SRC = "/data/mmaciag/repos/robustness-tokens/src"
sys.path.insert(0, RT_SRC)
spec = importlib.util.spec_from_file_location("rt_pgd", f"{RT_SRC}/attacks/pgd.py")
rt_pgd = importlib.util.module_from_spec(spec); spec.loader.exec_module(rt_pgd)  # type: ignore

for e in [2, 8]:
    mse = (e / 255) ** 2
    psnr = 10 * math.log10(1 / mse)
    print(f"mse={mse:.1e} psnr={psnr: .1f} dB")


x_pix = (torch.rand(8, 3, 224, 224) * 255).round().div(255).cuda()
x = rt_pgd.normalize(x_pix)

model = nn.Sequential(nn.Flatten(), nn.Linear(3*224*224, 10)).cuda()
y = torch.randint(0, 10, (8,)).cuda()

torch.manual_seed(0)
a = rt_pgd.pgd_attack(model, x, target=y)
torch.manual_seed(0)
b = rt_pgd.pgd_attack(model, x, target=y, max_mse=None)
print("identyczne:", torch.equal(a, b))

mse = ((rt_pgd.unnormalize(a) - rt_pgd.unnormalize(x))** 2).mean(dim=(1, 2, 3))
print("PSNR na obraz [dB]:", (10 * torch.log10(1 / mse)).tolist())


torch.manual_seed(0)
c = rt_pgd.pgd_attack(model, x, target=y, eps=8 / 255 / 0.225)
mse = ((rt_pgd.unnormalize(c) - rt_pgd.unnormalize(x)) ** 2).mean(dim=(1, 2, 3))
print("8/255 + limit autorów, PSNR na obraz [dB]:", (10 * torch.log10(1 / mse)).tolist())
