"""Read the plate in a picture.   python read.py examples/clean_car.jpg"""

import argparse

import cv2
import numpy as np

import alpr

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("image")
ap.add_argument("-o", "--out", default="out.jpg", help="picture with the result drawn on it")
ap.add_argument("--min-score", type=float, default=0.3, help="below this: no plate found")
ap.add_argument("--force", action="store_true", help="read it even if no plate was found")
ap.add_argument("--no-rule", action="store_true", help="don't assume 3 letters + 4 digits")
a = ap.parse_args()

img = cv2.imread(a.image)
if img is None:
    raise SystemExit(f"can't open {a.image}")
r = alpr.read(img, rule=not a.no_rule)
print(f"plate score : {r['score']:.2f}")
if r["score"] < a.min_score and not a.force:
    raise SystemExit("no plate found (use --force to read it anyway)")
print(f"text        : {r['text']}")
print("confidence  :", "  ".join(f"{c} {p:.0%}" for c, p in zip(r["text"], r["conf"])))
cv2.polylines(img, [np.round(r["quad"]).astype(np.int32)], True, (60, 60, 255), 3, cv2.LINE_AA)
x, y = int(max(r["quad"][:, 0].min(), 5)), int(max(r["quad"][:, 1].min() - 14, 40))
cv2.putText(img, r["text"], (x, y), 0, 1.3, (0, 0, 0), 8, cv2.LINE_AA)
cv2.putText(img, r["text"], (x, y), 0, 1.3, (0, 255, 255), 3, cv2.LINE_AA)
cv2.imwrite(a.out, img)
print(f"saved       : {a.out}")
