"""How much damage can it take? 300 random plates per level.   python benchmark.py [plates per level]"""

import sys

import cv2
import numpy as np

import alpr
import plate as P
import sim as S
from backgrounds import draw

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
SIZE = (1280, 720)


def scene(rng, w=220, yaw=0, dirt=0, glare=0):
    text = S.rand_text(rng, True)
    im = S.add_dirt(P.render(text, 3), S.dirt_field(rng, 160, 380), dirt)
    if glare:
        im = S.glare(im, rng.uniform(0.15, 0.85), rng.uniform(0.4, 0.7), glare, 1.6)
    at = [rng.uniform(w * 0.6, SIZE[0] - w * 0.6), rng.uniform(w * 0.4, SIZE[1] - w * 0.4)]
    quad = (S.quad(w, yaw, 8) + at).astype(np.float32)
    return text, S.shoot(im, quad, SIZE, cv2.resize(draw(rng), SIZE))


def blur(rng, px):
    text, im = scene(rng)
    return text, S.motion(im, px)


def night(rng, light):
    text, im = scene(rng)
    return text, S.dark(im, light, rng)


TESTS = {
    "dirt": ([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], lambda r, v: scene(r, dirt=v)),
    "yaw": ([0, 15, 30, 45, 55, 65, 72, 78], lambda r, v: scene(r, yaw=v)),
    "width": ([200, 120, 80, 60, 45, 35, 28, 20], lambda r, v: scene(r, w=v)),
    "blur": ([0, 5, 10, 15, 20, 30, 40], blur),
    "light": ([1, 0.1, 0.03, 0.01, 0.004], night),
    "glare": ([0, 0.05, 0.1, 0.15, 0.2, 0.3], lambda r, v: scene(r, glare=v)),
}
print(f"whole plate correct, {N} plates per level\n{'':14}v1 clean  v2 damaged  v3 +rule")
for name, (levels, make) in TESTS.items():
    for v in levels:
        rng = np.random.default_rng(777)
        ok = np.zeros(3)
        for _ in range(N):
            text, im = make(rng, v)
            cells = S.slots(S.rectify(im, alpr.find(im)[3]))
            hard = alpr.probs(cells, "hard")
            ok += [
                alpr.decode(alpr.probs(cells, "clean"))[0] == text,
                alpr.decode(hard)[0] == text,
                alpr.decode(hard, True)[0] == text,
            ]
        print(f"{name:6}{v:>6}  " + "".join(f"{x:>10.0%}" for x in ok / N), flush=True)
