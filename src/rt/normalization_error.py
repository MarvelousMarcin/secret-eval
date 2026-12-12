import sys, torch, torch.nn as nn, importlib.util

RT_SRC = "/data/mmaciag/repos/robustness-tokens/src"
sys.path.insert(0, RT_SRC)
spec = importlib.util.spec_from_file_location("rt_pgd", f"{RT_SRC}/attacks/pgd.py")
rt_pgd = importlib.util.module_from_spec(spec); spec.loader.exec_module(rt_pgd)  # type: ignore

x_pix = (torch.rand(8, 3, 224, 224) * 255).round().div(255).cuda()
x = rt_pgd.normalize(x_pix)

model = nn.Sequential(nn.Flatten(), nn.Linear(3*224*224, 10)).cuda()
y = torch.randint(0, 10, (8,)).cuda()

x_adv = rt_pgd.pgd_attack(model, x, target=y, max_mse=None)

d = (rt_pgd.unnormalize(x_adv) - rt_pgd.unnormalize(x)).abs()
print("max |δ| [/255]:", (d.max() * 255).item())
