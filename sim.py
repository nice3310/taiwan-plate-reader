"""Camera + damage simulator. Everything is BGR uint8 in/out unless noted. All randomness from an np Generator."""

import numpy as np
import cv2
import plate as P


def rand_text(rng, valid=False):
    if valid:
        return "".join(rng.choice(list(P.LET), 3)) + "".join(rng.choice(list(P.DIG), 4))
    return "".join(rng.choice(list(P.ALL), 7))


def noise2(rng, h, w, cells, octv=4):
    o = np.zeros((h, w), np.float32)
    a = 1
    for k in range(octv):
        c = cells * 2**k
        g = rng.random((max(2, int(c * h / w) + 2), int(c) + 2)).astype(np.float32)
        o += a * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        a *= 0.5
    return o


def dirt_field(rng, h, w):
    """height field 0..1 rank-normalised, so threshold t covers exactly fraction t"""
    f = noise2(rng, h, w, 5) + 0.25 * noise2(rng, h, w, 40, 2)
    yy = np.linspace(-0.25, 0.25, h)[:, None]
    f = f + yy
    r = np.empty(h * w, np.float32)
    r[np.argsort(f.ravel())] = np.linspace(1, 0, h * w)
    return r.reshape(h, w)


def add_dirt(im, field, cov, rng=None, tone=(52, 74, 98)):
    """cov = fraction of the plate covered by mud"""
    if cov <= 0:
        return im
    h, w = im.shape[:2]
    f = cv2.resize(field, (w, h))
    a = np.clip((cov - f) / 0.035 + 0.5, 0, 1)[..., None] * 0.97
    tex = 0.82 + 0.36 * cv2.resize(field, (w, h))[..., None]
    mud = np.array(tone, np.float32) * tex
    return (im * (1 - a) + mud * a).clip(0, 255).astype(np.uint8)


def motion(im, L, ang=0):
    L = int(round(L))
    if L < 2:
        return im
    k = np.zeros((L, L), np.float32)
    c = (L - 1) / 2
    dx, dy = np.cos(np.radians(ang)) * c, np.sin(np.radians(ang)) * c
    cv2.line(
        k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1
    )
    k /= k.sum()
    return cv2.filter2D(im, -1, k, borderType=cv2.BORDER_REPLICATE)


def glare(im, x, y, rad, str_):
    h, w = im.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d2 = ((xx - x * w) ** 2 + (yy - y * h) ** 2) / (rad * w) ** 2
    g = np.exp(-d2 * 1.2) * str_
    return (im.astype(np.float32) + 255 * g[..., None]).clip(0, 255).astype(np.uint8)


def dark(im, expo, rng, read=5.0, full=9000):
    """expo 1=day. photon noise + read noise then digital gain back up (what a cheap night camera does)"""
    l = (im.astype(np.float32) / 255) ** 2.2 * full * expo * 0.02
    n = rng.poisson(np.maximum(l, 0)).astype(np.float32) + rng.normal(0, read, im.shape)
    g = n / (full * expo * 0.02)
    return (np.clip(g, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


def quad(wpx, yaw=0, pitch=0, roll=0, f=6.0):
    """corner pixels (TL,TR,BR,BL) of a plate seen at ~wpx wide, centred on 0,0"""
    a = np.array([[-190, -80, 0], [190, -80, 0], [190, 80, 0], [-190, 80, 0]], float) / 380
    y, p, r = np.radians([yaw, pitch, roll])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    q = (Rz @ Rx @ Ry @ a.T).T
    z = f + q[:, 2]
    return (q[:, :2] * f / z[:, None] * wpx).astype(np.float32)


def shoot(pim, q, size, bg=None):
    """project plate image to camera canvas size=(w,h) with quad q (absolute px), area-ish sampling"""
    w, h = size
    H, Wp = pim.shape[:2]
    src = np.float32([[0, 0], [Wp, 0], [Wp, H], [0, H]])
    ss = 3
    m = cv2.getPerspectiveTransform(src, (q * ss).astype(np.float32))
    scale = Wp / (max(np.linalg.norm(q[1] - q[0]), 8) * ss)
    if scale > 1.5:
        pim = cv2.GaussianBlur(pim, (0, 0), scale * 0.45)
    out = cv2.warpPerspective(pim, m, (w * ss, h * ss), flags=cv2.INTER_LINEAR)
    ma = cv2.warpPerspective(np.full((H, Wp), 255, np.uint8), m, (w * ss, h * ss))
    out = cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    ma = cv2.resize(ma, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
    if bg is None:
        bg = np.full((h, w, 3), 70, np.uint8)
    return (out + bg.astype(np.float32) * (1 - ma)).clip(0, 255).astype(np.uint8)


def rectify(cam, q, s=1.0):
    W_, H_ = int(380 * s), int(160 * s)
    m = cv2.getPerspectiveTransform(
        q.astype(np.float32), np.float32([[0, 0], [W_, 0], [W_, H_], [0, H_]])
    )
    return cv2.warpPerspective(
        cam, m, (W_, H_), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def slots(rec, n=7, n_left=3, m=3):
    """cut the seven cells from a 1px/mm rectified grey plate -> n x 64 x 36"""
    g = cv2.cvtColor(rec, cv2.COLOR_BGR2GRAY) if rec.ndim == 3 else rec
    s = g.shape[1] / 380
    o = []
    for i in range(n):
        x = P.char_x(i, n_left, n)
        a = g[
            max(0, int((46 - m) * s)) : int((136 + m) * s),
            max(0, int((x - m) * s)) : int((x + 45 + m) * s),
        ]
        o.append(
            cv2.resize(a, (36, 64), interpolation=cv2.INTER_AREA if s >= 1 else cv2.INTER_LINEAR)
        )
    return np.stack(o)
