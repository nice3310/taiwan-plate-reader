import sys
import os
import time
import numpy as np
import cv2
import torch
import torch.nn.functional as F

import plate as P
import sim as S
from models import CharNet

cv2.setNumThreads(1)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
mode = sys.argv[1]
STEPS = int(sys.argv[2])
IDX = {c: i for i, c in enumerate(P.ALL)}


def sample(rng, mode):
    t = S.rand_text(rng)
    im = P.render(
        t,
        2,
        bg=tuple(rng.integers(205, 250, 3).tolist()),
        fg=tuple(rng.integers(10, 50, 3).tolist()),
    )
    hard = mode == "hard"
    w = rng.uniform(130, 260) if not hard else np.exp(rng.uniform(np.log(34), np.log(260)))
    if hard:
        if rng.random() < 0.55:
            im = S.add_dirt(
                im,
                S.dirt_field(rng, 160, 380),
                rng.beta(1.3, 2.2) * 0.75,
                tone=tuple(rng.integers(30, 120, 3).tolist()),
            )
        if rng.random() < 0.2:
            im = S.glare(
                im, rng.random(), rng.random(), rng.uniform(0.06, 0.35), rng.uniform(0.4, 1.5)
            )
    y, p, r = (
        (rng.normal(0, 8), rng.normal(0, 5), rng.normal(0, 2))
        if not hard
        else (rng.uniform(-68, 68), rng.uniform(-30, 30), rng.uniform(-12, 12))
    )
    q = S.quad(w, y, p, r)
    mn = q.min(0) - 12
    q = q - mn
    sz = (q.max(0) + 12).astype(int)
    cam = S.shoot(
        im, q, (int(sz[0]), int(sz[1])), np.full((sz[1], sz[0], 3), rng.integers(20, 200), np.uint8)
    )
    if hard:
        if rng.random() < 0.4:
            cam = S.motion(cam, rng.uniform(1, w * 0.075), rng.uniform(0, 180))
        if rng.random() < 0.3:
            cam = cv2.GaussianBlur(cam, (0, 0), rng.uniform(0.3, w * 0.012 + 0.35))
        if rng.random() < 0.35:
            cam = S.dark(cam, 10 ** rng.uniform(-2.4, 0), rng)
        if rng.random() < 0.4:
            cam = cv2.imdecode(cv2.imencode(".jpg", cam, [1, int(rng.integers(25, 90))])[1], 1)
    cam = (
        (cam.astype(np.float32) * rng.uniform(0.55, 1.1) + rng.normal(0, 3, cam.shape))
        .clip(0, 255)
        .astype(np.uint8)
    )
    q = q + rng.normal(0, w * (0.004 if not hard else 0.007), q.shape)
    return S.slots(S.rectify(cam, q)), [IDX[c] for c in t]


class DS(torch.utils.data.IterableDataset):
    def __iter__(s):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(1000 + (wi.id if wi else 0) + (7 if mode == "hard" else 0))
        while True:
            a = [sample(rng, mode) for _ in range(48)]
            yield np.concatenate([x[0] for x in a])[:, None], np.array([i for x in a for i in x[1]])


if __name__ == "__main__":
    net = CharNet().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.02)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, STEPS)
    t0 = time.time()
    log = []
    for i, (x, y) in enumerate(
        torch.utils.data.DataLoader(DS(), batch_size=None, num_workers=9, prefetch_factor=4)
    ):
        if i >= STEPS:
            break
        x, y = x.to(DEV), y.to(DEV)
        l = F.cross_entropy(net(x), y, label_smoothing=0.02)
        opt.zero_grad()
        l.backward()
        opt.step()
        sch.step()
        if i % 200 == 0:
            a = (net(x).argmax(1) == y).float().mean().item()
            log.append((i, l.item(), a))
            print(i, round(l.item(), 3), round(a, 3), round(time.time() - t0), flush=True)
    torch.save(net.state_dict(), f"weights/char_{mode}.pt")
    import json

    json.dump(log, open(f"weights/char_{mode}.json", "w"))
    print("done", sum(p.numel() for p in net.parameters()))
