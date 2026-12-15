import torch
import torch.nn as nn
import torch.nn.functional as F


def cb(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.SiLU())


class CharNet(nn.Module):
    """one glyph crop 64x36 -> 35 classes (O is drawn exactly like 0, so they share a class)"""

    def __init__(s, c=32, n=35):
        super().__init__()
        s.f = nn.Sequential(
            cb(1, c),
            cb(c, c),
            nn.MaxPool2d(2),
            cb(c, 2 * c),
            cb(2 * c, 2 * c),
            nn.MaxPool2d(2),
            cb(2 * c, 4 * c),
            cb(4 * c, 4 * c),
            nn.MaxPool2d(2),
        )
        s.h = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(4 * c * 8 * 4, 160), nn.SiLU(), nn.Linear(160, n)
        )

    def forward(s, x):
        x = x.float() / 255
        x = (x - x.mean((2, 3), True)) / (x.std((2, 3), keepdim=True) + 0.04)
        return s.h(s.f(x).flatten(1))


class Det(nn.Module):
    """plate finder: 216x384 grey -> centre heatmap + 4 corner offsets on a 54x96 grid"""

    def __init__(s, c=24):
        super().__init__()
        s.a = nn.Sequential(cb(1, c), cb(c, c, 2))
        s.b = nn.Sequential(cb(c, 2 * c, 2), cb(2 * c, 2 * c))
        s.c = nn.Sequential(cb(2 * c, 4 * c, 2), cb(4 * c, 4 * c))
        s.d = nn.Sequential(cb(4 * c, 6 * c, 2), cb(6 * c, 6 * c), cb(6 * c, 6 * c))
        s.u1 = cb(10 * c, 4 * c)
        s.u2 = cb(6 * c, 3 * c)
        s.o = nn.Conv2d(3 * c, 9, 1)
        s.o.bias.data[0] = -4

    def forward(s, x):
        x = x.float() / 255
        x = (x - x.mean((2, 3), True)) / (x.std((2, 3), keepdim=True) + 0.04)
        b = s.b(s.a(x))
        c = s.c(b)
        d = s.d(c)
        u = s.u1(torch.cat([F.interpolate(d, size=c.shape[2:]), c], 1))
        u = s.u2(torch.cat([F.interpolate(u, size=b.shape[2:]), b], 1))
        return s.o(u)
