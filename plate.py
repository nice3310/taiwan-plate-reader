"""Taiwan 2014-style plate (380x160 mm) drawn from my own stroke glyphs (45x90 mm cell, 10 mm stroke)."""

import math
import numpy as np
import cv2
from shapely.geometry import LineString, Polygon, Point, box
from shapely.ops import unary_union

W = 10.0


def arc(cx, cy, rx, ry, a0, a1, n=48):
    return [
        (
            cx + rx * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
            cy + ry * math.sin(math.radians(a0 + (a1 - a0) * i / n)),
        )
        for i in range(n + 1)
    ]


L, R, T, B, M = 5, 40, 5, 85, 45
CX = 22.5
r = 17.5
S = {
    "0": [
        arc(CX, T + r, r, r, 180, 360) + arc(CX, B - r, r, r, 0, 180) + [(L, T + r), (L, T + r - 1)]
    ],
    "1": [[(CX, 0), (CX, 90)]],
    "2": [arc(CX, T + r, r, r, 185, 375) + [(L + 2, B), (L + 1, B)], [(0, B), (45, B)]],
    "3": [[(2, T), (R - 2, T), (19, 42), (21, 42)] + arc(CX, B - 21, r, 21, -85, 168)],
    "4": [[(32, 90), (32, 0)], [(32, 4), (5, 62), (45, 62)]],
    "5": [[(R + 2, T), (L + 3, T), (L + 1.5, 45)] + arc(CX, B - 21.5, r, 21.5, -130, 168)],
    "6": [[(36, -7), (7.5, 55)], arc(CX, B - 20, r, 20, 0, 380)],
    "7": [[(0, T), (R - 1, T), (12, 97)]],
    "8": [arc(CX, T + 17, 15.5, 17, 0, 380), arc(CX, B - 21, r, 21, 0, 380)],
    "9": [arc(CX, T + 20, r, 20, 0, 380), [(37.5, 35), (9, 97)]],
    "A": [[(3.8, 98), (5 + 13, T), (27, T), (41.2, 98)], [(9, 62), (36, 62)]],
    "B": [
        [(L, M - 2), (L, T), (24, T)] + arc(23, T + 19, 15, 19, -90, 90) + [(L, M - 2)],
        [(L, M - 2), (L, B), (24, B)] + arc(23, B - 21, r - 1, 21, 90, -90) + [(L, M - 2)],
    ],
    "C": [arc(CX, T + r, r, r, 0, -180) + arc(CX, B - r, r, r, 180, 0)],
    "D": [
        [(L, T), (22, T)]
        + arc(CX, T + r, r, r, -90, 0)
        + arc(CX, B - r, r, r, 0, 90)
        + [(L, B), (L, T), (L + 1, T)]
    ],
    "E": [[(45, T), (L, T), (L, B), (45, B)], [(L, M), (36, M)]],
    "F": [[(45, T), (L, T), (L, 90)], [(L, M), (36, M)]],
    "G": [arc(CX, T + r, r, r, -5, -180) + arc(CX, B - r, r, r, 180, 0) + [(R, 50), (22, 50)]],
    "H": [[(L, 0), (L, 90)], [(R, 0), (R, 90)], [(L, M), (R, M)]],
    "I": [[(CX, 0), (CX, 90)], [(8, T), (37, T)], [(8, B), (37, B)]],
    "J": [[(R, 0), (R, B - r)] + arc(CX, B - r, r, r, 0, 180)],
    "K": [[(L, 0), (L, 90)], [(45, -6), (8, 50)], [(16, 38), (45, 98)]],
    "L": [[(L, 0), (L, B), (45, B)]],
    "M": [[(4, 90), (4, 3), (CX, 50), (41, 3), (41, 90)]],
    "N": [[(L, 90), (L, 2), (R, 88), (R, 0)]],
    "P": [[(L, 90), (L, T), (22, T)] + arc(22, T + 22, 18, 22, -90, 90) + [(L, T + 44)]],
    "Q": [
        arc(CX, T + r, r, r, 180, 360)
        + arc(CX, B - r, r, r, 0, 180)
        + [(L, T + r), (L, T + r - 1)],
        [(24, 60), (47, 95)],
    ],
    "R": [
        [(L, 90), (L, T), (22, T)] + arc(22, T + 21, 18, 21, -90, 90) + [(L, T + 42)],
        [(20, 48), (44, 98)],
    ],
    "S": [arc(CX, T + 20, r, 20, -12, -200) + [(R - 6, 52)] + arc(CX, B - 20, r, 20, -30, 168)],
    "T": [[(0, T), (45, T)], [(CX, T), (CX, 90)]],
    "U": [[(L, 0), (L, B - r)] + arc(CX, B - r, r, r, 180, 0) + [(R, 0)]],
    "V": [[(2.2, -8), (CX, 84), (42.8, -8)]],
    "W": [[(3, 0), (10, 85), (CX, 36), (35, 85), (42, 0)]],
    "X": [[(0.7, -8), (44.3, 98)], [(44.3, -8), (0.7, 98)]],
    "Y": [[(0.9, -8), (CX, 48), (44.1, -8)], [(CX, 44), (CX, 90)]],
    "Z": [[(2, T), (R - 1, T), (6, B), (45, B)]],
}
S["O"] = S["0"]


def glyph(c):
    w = 8.6 if c in "MW" else W
    g = unary_union(
        [LineString(p).buffer(w / 2, cap_style=2, join_style=2, mitre_limit=2.2) for p in S[c]]
    )
    return g.intersection(box(0, 0, 45, 90))


G = {c: glyph(c) for c in S}
PITCH = 50.0


def svg_path(c):
    g = G[c]
    d = ""
    for p in (g.geoms if hasattr(g, "geoms") else [g]):
        for ring in [p.exterior, *p.interiors]:
            d += "M" + "L".join(f"{x:.2f} {y:.2f}" for x, y in ring.coords[:-1]) + "Z"
    return d


def raster(c, s=8):
    im = np.zeros((90 * s, 45 * s), np.uint8)
    g = G[c]
    for p in (g.geoms if hasattr(g, "geoms") else [g]):
        cv2.fillPoly(
            im,
            [(np.array(r.coords) * s).round().astype(np.int32) for r in [p.exterior, *p.interiors]],
            255,
            cv2.LINE_AA,
        )
    return im


_R = {c: raster(c) for c in S}


def char_x(i, n_left=3, n=7):
    """left mm of character i; total = n cells pitch 50 + dash gap"""
    total = n * 45 + (n - 2) * 4.0 + 14
    x = (380 - total) / 2
    for k in range(i):
        x += 45 + (14 if k == n_left - 1 else 4)
    return x


def render(text, s=4, bg=(244, 244, 240), fg=(22, 22, 24), n_left=3, full=True, color=True):
    """BGR plate image s px/mm."""
    im = np.full((160 * s, 380 * s, 3), bg[::-1], np.uint8).astype(np.float32)
    n = len(text)
    y = 46
    for i, c in enumerate(text):
        a = (
            cv2.resize(_R[c], (45 * s, 90 * s), interpolation=cv2.INTER_AREA).astype(np.float32)[
                ..., None
            ]
            / 255
        )
        x = int(round(char_x(i, n_left, n) * s))
        sl = im[y * s : (y + 90) * s, x : x + 45 * s]
        sl[:] = (
            sl * (1 - a[:, : sl.shape[1]]) + np.array(fg[::-1], np.float32) * a[:, : sl.shape[1]]
        )
    if 0 < n_left < n:
        x = char_x(n_left, n_left, n) - 7
        cv2.rectangle(
            im,
            (int((x - 4) * s), int((y + 41) * s)),
            (int((x + 4) * s), int((y + 49) * s)),
            [float(v) for v in fg[::-1]],
            -1,
        )
    if full:
        for cx in (95, 285):
            cv2.rectangle(
                im,
                (int((cx - 13) * s), 17 * s),
                (int((cx + 13) * s), 25 * s),
                (60, 60, 60),
                -1,
                cv2.LINE_AA,
            )
        cv2.rectangle(
            im, (3 * s, 3 * s), (377 * s, 157 * s), (176, 176, 172), max(1, s // 2), cv2.LINE_AA
        )
    return im.clip(0, 255).astype(np.uint8)


LET = "ABCDEFGHJKLMNPQRSTUVWXYZ"
DIG = "012356789"
ALL = "0123456789ABCDEFGHIJKLMNPQRSTUVWXYZ"  # O shares the glyph of 0
