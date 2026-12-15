"""Make random background pictures for training the plate finder.

The weights in this repo were trained on frames from my own video projects, which I can't publish.
This script draws abstract ones instead. Better: put your own photos (without plates) in backgrounds/.
"""

import os
import sys

import cv2
import numpy as np

import sim as S


def draw(rng, w=640, h=360):
    im = np.stack([S.noise2(rng, h, w, rng.integers(2, 9)) for _ in range(3)], 2)
    im = (im - im.min()) / (np.ptp(im) + 1e-6) * rng.uniform(80, 255)
    im = im.astype(np.uint8).copy()
    for _ in range(rng.integers(5, 40)):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        p = rng.integers(0, [w, h], (4, 2)).astype(np.int32)
        kind = rng.integers(4)
        if kind == 0:
            cv2.line(
                im,
                tuple(map(int, p[0])),
                tuple(map(int, p[1])),
                c,
                int(rng.integers(1, 14)),
                cv2.LINE_AA,
            )
        elif kind == 1:
            q = p[0] + rng.integers(10, 160, 2)
            cv2.rectangle(im, tuple(map(int, p[0])), tuple(map(int, q)), c, -1)
        elif kind == 2:
            cv2.circle(im, tuple(map(int, p[0])), int(rng.integers(5, 90)), c, -1, cv2.LINE_AA)
        else:
            cv2.fillPoly(im, [p], c, cv2.LINE_AA)
    return cv2.GaussianBlur(im, (0, 0), rng.uniform(0.3, 2.5))


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    os.makedirs("backgrounds", exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        cv2.imwrite(f"backgrounds/gen_{i:05d}.jpg", draw(rng))
    print(n, "pictures in backgrounds/")
