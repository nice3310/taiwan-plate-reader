"""Find the plate -> straighten it -> cut it into 7 cells -> guess each character."""

import os

import numpy as np
import cv2
import torch
import torch.nn.functional as F
import plate as P
import sim as S
from models import Det, CharNet

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
det = Det().to(DEV).eval()
det.load_state_dict(torch.load(os.path.join(D, "det.pt"), map_location=DEV))
NET = {}
for k in ("clean", "hard"):
    NET[k] = CharNet().to(DEV).eval()
    NET[k].load_state_dict(torch.load(os.path.join(D, f"char_{k}.pt"), map_location=DEV))
WW, HH = 384, 216
ALL = P.ALL


@torch.no_grad()
def _det(g):
    y = det(torch.from_numpy(g)[None, None].to(DEV))[0].float().cpu().numpy()
    hm = 1 / (1 + np.exp(-y[0]))
    i = int(hm.argmax())
    gy, gx = divmod(i, 96)
    w = hm[max(0, gy - 1) : gy + 2, max(0, gx - 1) : gx + 2]
    q = np.zeros((4, 2))
    W = 0
    for yy in range(max(0, gy - 1), min(54, gy + 2)):
        for xx in range(max(0, gx - 1), min(96, gx + 2)):
            p = hm[yy, xx] ** 2
            W += p
            q += p * np.stack(
                [(y[1:9:2, yy, xx] * 24 + xx + 0.5) * 4, (y[2:9:2, yy, xx] * 24 + yy + 0.5) * 4], 1
            )
    return hm, float(hm.max()), (q / W).astype(np.float32)


def find(img, refine=2):
    """full frame BGR -> heat, score, quad in frame px"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    s = min(WW / w, HH / h)
    c = np.zeros((HH, WW), np.uint8)
    r = cv2.resize(g, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    c[: r.shape[0], : r.shape[1]] = r
    hm, sc, q = _det(c)
    q0 = q = q / s
    scs = [sc]
    for _ in range(refine):
        ctr = q.mean(0)
        pw = max(q[:, 0].max() - q[:, 0].min(), (q[:, 1].max() - q[:, 1].min()) * 1.6, 8)
        k = 190 / pw
        M = np.float32([[k, 0, WW / 2 - ctr[0] * k], [0, k, HH / 2 - ctr[1] * k]])
        c = cv2.warpAffine(
            g,
            M,
            (WW, HH),
            flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        _, sc, qq = _det(c)
        scs.append(sc)
        q = ((qq - [M[0, 2], M[1, 2]]) / k).astype(np.float32)
    return hm, scs, q0, q


@torch.no_grad()
def probs(cells, net="hard"):
    return F.softmax(NET[net](torch.from_numpy(cells)[:, None].to(DEV)), 1).cpu().numpy()


LM = np.array([c in P.LET for c in ALL], float)
DM = np.array([c in P.DIG for c in ALL], float)


def decode(p, rule=False):
    """rule=True uses the format of new-style plates: 3 letters, then 4 digits"""
    if rule:
        p = p * np.array([LM] * 3 + [DM] * 4)
    i = p.argmax(1)
    return "".join(ALL[k] for k in i), p[np.arange(len(p)), i]


def read(img, net="hard", rule=True):
    """BGR image -> dict(text, conf per character, score of the finder, quad of the 4 corners)"""
    _, scores, _, quad = find(img)
    text, conf = decode(probs(S.slots(S.rectify(img, quad)), net), rule)
    return dict(text=text, conf=conf, score=scores[0], quad=quad)
