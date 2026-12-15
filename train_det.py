import sys
import os
import time
import glob
import numpy as np
import cv2
import torch
import torch.nn.functional as F

import plate as P
import sim as S
from models import Det

cv2.setNumThreads(1)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
STEPS = int(sys.argv[1])
BG = sorted(glob.glob("backgrounds/*.jpg"))
WW, HH = 384, 216


def sample(rng):
    b = cv2.imread(BG[rng.integers(len(BG))])
    h, w = b.shape[:2]
    s = max(WW / w, HH / h) * rng.uniform(1, 2.2)
    b = cv2.resize(b, (int(w * s) + 1, int(h * s) + 1))
    y = rng.integers(0, b.shape[0] - HH + 1)
    x = rng.integers(0, b.shape[1] - WW + 1)
    b = b[y : y + HH, x : x + WW].copy()
    for _ in range(rng.integers(0, 3)):  # distractors: text in other fonts, plain boxes
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        p = (int(rng.integers(0, WW)), int(rng.integers(10, HH)))
        if rng.random() < 0.6:
            cv2.putText(
                b,
                "".join(
                    rng.choice(list("abcdefghiklmnorstuwxyzABCDEFG 0123456789"), rng.integers(3, 9))
                ),
                p,
                int(rng.integers(0, 8)),
                rng.uniform(0.4, 1.6),
                c,
                int(rng.integers(1, 4)),
                cv2.LINE_AA,
            )
        else:
            cv2.rectangle(
                b, p, (p[0] + int(rng.integers(15, 90)), p[1] + int(rng.integers(8, 50))), c, -1
            )
    hm = np.zeros((54, 96), np.float32)
    off = np.zeros((8, 54, 96), np.float32)
    ok = rng.random() < 0.82
    if ok:
        im = P.render(
            S.rand_text(rng, rng.random() < 0.8),
            1,
            bg=tuple(rng.integers(170, 250, 3).tolist()),
            fg=tuple(rng.integers(5, 60, 3).tolist()),
        )
        if rng.random() < 0.5:
            im = S.add_dirt(
                im,
                S.dirt_field(rng, 80, 190),
                rng.beta(1.2, 2) * 0.8,
                tone=tuple(rng.integers(30, 120, 3).tolist()),
            )
        if rng.random() < 0.15:
            im = S.glare(
                im, rng.random(), rng.random(), rng.uniform(0.06, 0.4), rng.uniform(0.4, 1.5)
            )
        q = S.quad(
            np.exp(rng.uniform(np.log(24), np.log(250))),
            rng.uniform(-65, 65),
            rng.uniform(-30, 30),
            rng.uniform(-12, 12),
        )
        half = (q.max(0) - q.min(0)) / 2
        ctr = np.array(
            [
                rng.uniform(min(half[0] + 2, WW / 2), max(WW - half[0] - 2, WW / 2)),
                rng.uniform(min(half[1] + 2, HH / 2), max(HH - half[1] - 2, HH / 2)),
            ]
        )
        q = q - q.mean(0) + ctr
        if rng.random() < 0.6:  # dark bumper patch behind it
            o = (q - ctr) * rng.uniform(1.1, 2.6) + ctr
            cv2.fillPoly(
                b, [o.astype(np.int32)], tuple(int(v) for v in rng.integers(0, 200, 3)), cv2.LINE_AA
            )
        b = S.shoot(
            (im * rng.uniform(0.5, 1.05)).astype(np.uint8), q.astype(np.float32), (WW, HH), b
        )
        c = q.mean(0) / 4
        gx, gy = np.meshgrid(np.arange(96) + 0.5, np.arange(54) + 0.5)
        sg = max(1.2, np.linalg.norm(q[1] - q[0]) / 4 * 0.07)
        hm = np.exp(-((gx - c[0]) ** 2 + (gy - c[1]) ** 2) / (2 * sg * sg)).astype(np.float32)
        hm[min(53, int(c[1])), min(95, int(c[0]))] = 1
        for k in range(4):
            off[2 * k] = (q[k, 0] / 4 - gx) / 24
            off[2 * k + 1] = (q[k, 1] / 4 - gy) / 24
    if rng.random() < 0.3:
        b = S.motion(b, rng.uniform(1, 9), rng.uniform(0, 180))
    if rng.random() < 0.3:
        b = S.dark(b, 10 ** rng.uniform(-2.2, 0), rng)
    if rng.random() < 0.4:
        b = cv2.imdecode(cv2.imencode(".jpg", b, [1, int(rng.integers(30, 90))])[1], 1)
    g = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    g = (
        (g.astype(np.float32) * rng.uniform(0.6, 1.2) + rng.normal(0, rng.uniform(0, 6), g.shape))
        .clip(0, 255)
        .astype(np.uint8)
    )
    return g, hm, off


class DS(torch.utils.data.IterableDataset):
    def __iter__(s):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(50 + (wi.id if wi else 0))
        while True:
            a = [sample(rng) for _ in range(24)]
            yield np.stack([x[0] for x in a])[:, None], np.stack([x[1] for x in a]), np.stack(
                [x[2] for x in a]
            )


if __name__ == "__main__":
    net = Det().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.02)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, STEPS)
    t0 = time.time()
    for i, (x, h, o) in enumerate(
        torch.utils.data.DataLoader(DS(), batch_size=None, num_workers=10, prefetch_factor=4)
    ):
        if i >= STEPS:
            break
        x, h, o = x.to(DEV), h.to(DEV), o.to(DEV)
        with torch.autocast(DEV, torch.bfloat16):
            y = net(x)
        y = y.float()
        p = y[:, 0].sigmoid().clamp(1e-4, 1 - 1e-4)
        pos = (h >= 0.999).float()
        lh = -(
            pos * (1 - p) ** 2 * p.log() + (1 - pos) * (1 - h) ** 4 * p**2 * (1 - p).log()
        ).sum() / pos.sum().clamp(min=1)
        m = (h > 0.35).float()[:, None]
        lo = ((y[:, 1:] - o).abs() * m).sum() / (m.sum() * 8 + 1)
        l = lh + 6 * lo
        opt.zero_grad()
        l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
        opt.step()
        sch.step()
        if i % 200 == 0:
            print(
                i,
                round(lh.item(), 3),
                "px err",
                round(lo.item() * 96, 2),
                round(time.time() - t0),
                flush=True,
            )
    torch.save(net.state_dict(), "weights/det.pt")
    print("done", sum(p.numel() for p in net.parameters()))
