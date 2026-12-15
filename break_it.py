"""Draw a plate, damage it, and see if the program can still read it.

python break_it.py ABC5678 --dirt 0.4
python break_it.py --yaw 70
python break_it.py --dark 0.01 --width 120
"""

import argparse

import cv2
import numpy as np

import alpr
import plate as P
import sim as S

ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
ap.add_argument("text", nargs="?", default="VBD8035", help="3 letters + 4 digits")
ap.add_argument("--dirt", type=float, default=0, help="part covered by mud, 0-1")
ap.add_argument("--yaw", type=float, default=0, help="seen from the side, degrees")
ap.add_argument("--width", type=float, default=220, help="plate width in pixels")
ap.add_argument("--blur", type=float, default=0, help="motion blur in pixels")
ap.add_argument("--glare", type=float, default=0, help="size of the reflection, 0-0.4")
ap.add_argument("--dark", type=float, default=1, help="light left, 1 = day, 0.01 = very dark")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("-o", "--out", default="broken.jpg")
a = ap.parse_args()

text = a.text.upper().replace("-", "").replace("O", "0")
if len(text) != 7 or any(c not in P.ALL for c in text):
    ap.error("the plate needs 7 letters/digits, for example VBD8035")
rng = np.random.default_rng(a.seed)
im = P.render(text, 3)
im = S.add_dirt(im, S.dirt_field(rng, 160, 380), a.dirt)
if a.glare:
    im = S.glare(im, rng.uniform(0.2, 0.8), 0.5, a.glare, 1.6)
quad = (S.quad(a.width, a.yaw, 8) + [640, 360]).astype(np.float32)
bg = np.full((720, 1280, 3), (78, 100, 14), np.uint8)
img = S.motion(S.shoot(im, quad, (1280, 720), bg), a.blur)
if a.dark < 1:
    img = S.dark(img, a.dark, rng)
cv2.imwrite(a.out, img)

print(f"real plate         : {text}   (picture: {a.out})")
for name, net, rule in (
    ("v1 clean training  ", "clean", False),
    ("v2 damaged training", "hard", False),
    ("v3 = v2 + rule     ", "hard", True),
):
    r = alpr.read(img, net, rule)
    ok = "OK   " if r["text"] == text else "WRONG"
    print(f"{name}: {r['text']}  {ok}  average confidence {r['conf'].mean():.0%}")
