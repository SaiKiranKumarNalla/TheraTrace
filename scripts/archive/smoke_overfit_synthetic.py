"""Smoke test 1 (free, Mac CPU): can the converted MONAI model overfit synthetic PET 'lesions'?
Hot spheres in the PET channel + matching mask; CT channel = noise. Pass = loss falls and Dice > 0.7."""
import sys, time, numpy as np, torch
sys.path.insert(0, "src")
from petct import seg
torch.manual_seed(0); rng = np.random.default_rng(0)
S = 48
def sample():
    pet = rng.normal(0.8, 0.2, (S, S, S)).clip(0); lab = np.zeros((S, S, S), np.uint8)
    zz, yy, xx = np.mgrid[:S, :S, :S]
    for _ in range(rng.integers(1, 4)):  # 1-3 hot spheres
        c = rng.integers(8, S - 8, 3); r = rng.integers(3, 7)
        m = (zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2 <= r * r
        pet[m] = rng.uniform(5, 15); lab[m] = 1
    ct = rng.normal(0, 200, (S, S, S)).astype(np.float32)
    return seg.preprocess_arrays(ct, pet.astype(np.float32)), lab
data = [sample() for _ in range(8)]
m = seg.build_model(sys.argv[1] if len(sys.argv) > 1 else None)
loss_fn = seg.loss_fn()
for stage, iters, lr in [("A", 20, 1e-3), ("B", 80, 2e-4)]:
    seg.set_stage(m, stage)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr)
    for i in range(iters):
        idx = rng.integers(0, 8, 2)
        x = torch.from_numpy(np.stack([data[j][0] for j in idx])); y = torch.from_numpy(np.stack([data[j][1][None] for j in idx]))
        loss = loss_fn(m(x), y); opt.zero_grad(); loss.backward(); opt.step()
        if i % 20 == 0 or i == iters - 1:
            print(stage, i, round(float(loss), 4), flush=True)
m.eval()
with torch.no_grad():
    d = [seg.dice_score(m(torch.from_numpy(x[None])).argmax(1)[0].numpy(), y) for x, y in data]
print("TRAIN_DICE", round(float(np.mean(d)), 3), "PASS" if np.mean(d) > 0.7 else "FAIL")
