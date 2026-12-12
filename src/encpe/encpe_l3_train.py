import sys, os
SEED = int(sys.argv[1])
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[2]
KEY = int(sys.argv[3])
sys.path.insert(0, "/data/mmaciag/secret-eval/src/encpe")
from common import *

victim_ck = torch.load(OUTPUTS / f"encpe_v2_key{KEY}.pt", map_location="cpu", weights_only=False)
assert torch.equal(victim_ck["key"].cpu(), make_key(KEY).cpu()), "klucz ofiary ≠ make_key(KEY)"

def train_l3(seed, key_id, epochs=2, lr=1e-3):
    torch.manual_seed(seed)
    key = make_key(key_id)
    model = make_defense(backbone, key, idx).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    train_dl = DataLoader(in100_train, batch_size=64, shuffle=True, num_workers=8, pin_memory=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(train_dl))

    def snapshot():
        return {"stem": {k: v.detach().clone() for k, v in model.backbone.stem.state_dict().items()},
                "head": {k: v.detach().clone() for k, v in model.backbone.head.state_dict().items()}}

    losses, acc_per_epoch = [], []
    best_acc, best_epoch, best_state = -1.0, 0, None
    skipped = 0
    t0 = time.time()
    for epoch in range(epochs):
        model.eval()
        model.backbone.stem.train()
        for step, (x, y) in enumerate(train_dl):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x), y)
            if not torch.isfinite(loss):
                skipped += 1
                opt.zero_grad()
                sched.step()
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
            if (step + 1) % 500 == 0:
                avg = sum(losses[-500:]) / 500
                print(f"  L3 klucz {key_id} seed {seed} ep {epoch+1}  krok {step+1}/{len(train_dl)}  "
                      f"loss {avg:.3f}  lr {sched.get_last_lr()[0]:.1e}  pominięte {skipped}")

        model.eval()
        acc = accuracy(model, in100_dl, torch.arange(100, device=device))
        acc_per_epoch.append(acc)
        if acc > best_acc:
            best_acc, best_epoch, best_state = acc, epoch + 1, snapshot()
        print(f"  L3 klucz {key_id} seed {seed} po epoce {epoch+1}: {acc:.1f}%  "
              f"(najlepsza: ep {best_epoch}, {best_acc:.1f}%)   ({(time.time()-t0)/60:.0f} min)")

    model.backbone.stem.load_state_dict(best_state["stem"])  # type: ignore
    model.backbone.head.load_state_dict(best_state["head"])  # type: ignore

    W_K = absorb_key(backbone, key).stem[0].weight.data.to(device)  # type: ignore
    W_new = model.backbone.stem[0].weight.data.float()
    W_vic = victim_ck["stem"]["0.weight"].to(device).float()
    result = {"seed": seed, "key_id": key_id, "acc": best_acc, "best_epoch": best_epoch,
              "acc_per_epoch": acc_per_epoch, "skipped": skipped,
              "dist_WK": rel(W_new, W_K),
              "dist_victim": rel(W_new, W_vic)}

    torch.save({"key": key, "lr": lr, "epochs": epochs, "losses": losses,
                "recipe": "L3: klucz ofiary, własny seed; AdamW + cosine + clip 1.0 + best epoch",
                **result, **best_state},  # type: ignore
               OUTPUTS / f"encpe_l3_key{key_id}_seed{seed}.pt")
    return result

print(f"=== L3: klucz ofiary {KEY}, seed atakującego {SEED} ===")
print(train_l3(SEED, KEY))
