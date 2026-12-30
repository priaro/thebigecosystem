"""night.py: engine for the NIGHTFALL style. Painted layers that move on every frame, plus moonlit weather. See references/nightfall.md.
A picture is a float32 premultiplied RGBA array, 0..1, 1920x1080, as in toon.py, so toon.render, check.py, motion.py and sfx.py work with it.
Places are world pixels (1920x1080). Matrices are 3x3 and are joined with @, the outermost first:  draw(im, coat, view(960, 540, 1.1) @ shift(40) @ turn(5, (900, 400)))"""
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

W, H, FPS = 1920, 1080, 24
Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
INK, PALE = "#070C1A", "#E1ECF6"


def rgb(h): return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)], np.float32)


# ---------- time ----------
def ease(t, a=0.0, b=1.0):
    """Smooth 0..1 while t goes from a to b."""
    u = float(np.clip((t - a) / (b - a), 0, 1))
    return u * u * (3 - 2 * u)


def dip(t, at, width=.05):
    """Short bump 0..1..0 round the moment `at`: a blink, a nod, a jolt."""
    return float(np.exp(-((t - at) / width) ** 2))


def keys(t, *rows):
    """Smooth path through (time, value, value...) rows. It never swings past a key. One value gives a float, more give an array."""
    a = np.array(rows, float)
    x, y = a[:, 0], a[:, 1:]
    if t <= x[0] or t >= x[-1]:
        out = y[0] if t <= x[0] else y[-1]
    else:
        d = np.diff(y, axis=0) / np.diff(x)[:, None]
        same = d[:-1] * d[1:] > 0
        mid = np.where(same, 2 * d[:-1] * d[1:] / np.where(same, d[:-1] + d[1:], 1), 0)
        m = np.vstack([d[:1], mid, d[-1:]])
        i = int(np.searchsorted(x, t, "right") - 1)
        h = x[i + 1] - x[i]
        u = (t - x[i]) / h
        out = ((2 * u ** 3 - 3 * u * u + 1) * y[i] + (u ** 3 - 2 * u * u + u) * h * m[i]
               + (3 * u * u - 2 * u ** 3) * y[i + 1] + (u ** 3 - u * u) * h * m[i + 1])
    return float(out[0]) if len(out) == 1 else out


# ---------- matrices ----------
def shift(dx=0.0, dy=0.0): return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], float)


def turn(degrees, at=(0, 0)):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return shift(*at) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ shift(-at[0], -at[1])


def scale(sx, sy=None, at=(0, 0)): return shift(*at) @ np.diag([sx, sx if sy is None else sy, 1.0]) @ shift(-at[0], -at[1])
def view(cx=960, cy=540, z=1.0): return shift(W / 2, H / 2) @ scale(z) @ shift(-cx, -cy)
def place(M, points): p = np.atleast_2d(np.asarray(points, float)); return p @ M[:2, :2].T + M[:2, 2]
def zoom_of(M): return float(np.sqrt(abs(np.linalg.det(M[:2, :2]))))


# ---------- layers ----------
@dataclass(frozen=True)
class Layer:
    """A painted part. levels = the picture and its smaller copies, so that it stays clean when it is drawn small."""
    levels: tuple

    @property
    def im(self): return self.levels[0]


def layer(im):
    levels = [im.astype(np.float32)]
    while min(levels[-1].shape[:2]) > 60 and len(levels) < 5:
        levels.append(cv2.resize(levels[-1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
    return Layer(tuple(levels))


def _unkey(c):
    """Cut out a flat green background. Real green is measured. Only the biggest shape stays."""
    r, g, b = cv2.split(c)
    k = g - np.maximum(r, b)
    full = float(np.percentile(k, 96))
    if full < .25:
        raise ValueError("no flat green background found")
    a = np.clip(1 - (k - .06) / (full * .80 - .06), 0, 1)
    n, lab, stats, _ = cv2.connectedComponentsWithStats((a > .5).astype(np.uint8))
    if n < 2:
        raise ValueError("nothing left after the green was cut out")
    big = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    a = a * cv2.dilate(big, np.ones((31, 31), np.uint8))
    return cv2.merge([r, np.minimum(g, (r + b) / 2 + .02), b]), a


@lru_cache(None)
def load(path, green=False, k=1.25):
    """Painted picture -> Layer. green=True cuts out the flat green. k = pixels kept per world pixel (more than 1 stays sharp in a zoom)."""
    full = Path(os.environ.get("TOON_ROOT", ".")) / path
    src = cv2.imread(str(full))
    if src is None:
        raise FileNotFoundError(full)
    c = cv2.resize(src, (int(W * k), int(H * k)), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255
    c, a = _unkey(c) if green else (c, np.ones(c.shape[:2], np.float32))
    return layer(np.dstack([c * a[..., None], a]))


def region(points, soft=1.2, k=1.25):
    """Mask of a polygon given in world pixels."""
    m = np.zeros((int(H * k), int(W * k)), np.uint8)
    cv2.fillPoly(m, [np.round(np.array(points, float) * k * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), soft)


def cut(part, points, soft=1.2):
    """The part inside the polygon."""
    return layer(part.im * region(points, soft, part.im.shape[0] / H)[..., None])


def without(part, points, fill=None, back=None, soft=1.2):
    """The part with the polygon taken away. fill = colour that closes the hole inside the polygon `back`
    (paint a piece of neck or shoulder there, or a gap opens when the head turns)."""
    k = part.im.shape[0] / H
    o = part.im * (1 - region(points, soft, k))[..., None]
    if fill is not None:
        a = (region(points if back is None else back, 2, k) * part.im[..., 3] * (1 - o[..., 3]))[..., None]
        o = o + np.dstack([a * rgb(fill), a])
    return layer(o)


def draw(im, part, M=np.eye(3), warp=None, tone=1.0):
    """Put a part on the picture. warp(x, y) -> (dx, dy) in world pixels of the part: bends cloth, hair, branches, faces.
    tone = number or colour that multiplies it (a leg on the far side: .74)."""
    k0, s, n = part.im.shape[0] / H, zoom_of(M), 0
    while n + 1 < len(part.levels) and k0 / 2 ** (n + 1) >= s * .95:
        n += 1
    src, k = part.levels[n], k0 / 2 ** n
    A = np.linalg.inv(M)
    x, y = (A[0, 0] * X + A[0, 1] * Y + A[0, 2]).astype(np.float32), (A[1, 0] * X + A[1, 1] * Y + A[1, 2]).astype(np.float32)
    if warp is not None:
        dx, dy = warp(x, y)
        x, y = x - dx, y - dy
    solid = part.im[..., 3].min() > .999
    o = cv2.remap(src, (x * k - .5 + .5 * k).astype(np.float32), (y * k - .5 + .5 * k).astype(np.float32), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REFLECT if solid else cv2.BORDER_CONSTANT)
    o[..., :3] *= np.asarray(tone, np.float32)
    return o if solid else im * (1 - o[..., 3:]) + o


# ---------- shapes ----------
def curve(points, n=40, closed=False):
    """Smooth line through the points."""
    p = np.asarray(points, float)
    q = np.vstack([p[-1:], p, p[:2]]) if closed else np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    u = np.linspace(0, len(q) - 3, n, endpoint=not closed)
    i = np.minimum(u.astype(int), len(q) - 4)
    t = (u - i)[:, None]
    a, b, c, d = q[i], q[i + 1], q[i + 2], q[i + 3]
    return .5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3)


def oval(x, y, rx, ry, n=40):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([x + rx * np.cos(a), y + ry * np.sin(a)], 1)


def fill(im, shapes, col, a=1.0, blur=0.0):
    """Flat or soft shape(s) in SCREEN pixels: use place(M, points) first. shapes = one outline or a list of outlines."""
    many = shapes if isinstance(shapes, list) else [shapes]
    m = np.zeros((H, W), np.uint8)
    for p in many:
        cv2.fillPoly(m, [np.round(np.asarray(p) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    if not m.any():
        return im
    m = m.astype(np.float32) / 255
    m = (cv2.GaussianBlur(m, (0, 0), blur) if blur > .3 else m)[..., None] * a
    return im * (1 - m) + m * np.append(rgb(col), 1).astype(np.float32)


def line(im, points, width, col=INK, a=1.0, ends=(.2, .3)):
    """Pen line that thins out at its ends."""
    p = np.asarray(points, float)
    u = np.linspace(0, 1, len(p))
    w = width / 2 * np.sqrt(np.clip(u / max(ends[0], 1e-3), .03, 1) * np.clip((1 - u) / max(ends[1], 1e-3), .03, 1))
    n = _normal(p) * w[:, None]
    return fill(im, np.vstack([p + n, (p - n)[::-1]]), col, a)


def _normal(p):
    d = np.gradient(p, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-6)


def _even(points, step, soft):
    """The same line with points at equal distances, corners rounded."""
    p = np.asarray(points, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    keep = np.r_[True, np.diff(s) > 1e-6]
    p, s = p[keep], s[keep]
    if len(p) < 2 or s[-1] < step * 3:
        return None
    u = np.linspace(0, s[-1], max(6, int(s[-1] / step)))
    q = np.stack([np.interp(u, s, p[:, i]) for i in (0, 1)], 1)
    box = np.ones(2 * soft + 1) / (2 * soft + 1)
    r = np.stack([np.convolve(np.pad(q[:, i], soft, mode="edge"), box, "valid") for i in (0, 1)], 1)
    return np.vstack([p[:1], r[1:-1], p[-1:]])


def strip(im, tex, points, width, part=(0.0, 1.0), tone=1.0, soft=3, over=2):
    """Lay a straight painted strip (scarf, sleeve, trouser leg, tail, rope) along a line in SCREEN pixels.
    tex: Layer whose x runs along the strip. part = piece of the strip that is used, so it can be paid out bit by bit.
    Later pieces lie over earlier ones, so a scarf can cross over itself."""
    q = _even(points, 4.0, soft)
    if q is None:
        return im
    src = tex.im * np.array([tone, tone, tone, 1], np.float32)
    th, tw = src.shape[:2]
    n, N, out = len(q), _normal(q), im.copy()
    for a in range(0, n - 1, 14):
        b = min(n - 1, a + 14)
        length = np.linalg.norm(np.diff(q[a:b + 1], axis=0), axis=1).sum()
        x = np.linspace(a, b, int(length * over * 5) + 4)
        v = np.linspace(-1, 1, int(width * over * 1.9) + 4)
        mid, nor = [np.stack([np.interp(x, np.arange(n), z[:, i]) for i in (0, 1)], 1) for z in (q, N)]
        P = mid[:, None] + nor[:, None] * (v * width / 2)[None, :, None]
        lo = np.maximum(np.floor(P.reshape(-1, 2).min(0)).astype(int) - 2, 0)
        hi = np.minimum(np.ceil(P.reshape(-1, 2).max(0)).astype(int) + 3, (W, H))
        if (hi - lo).min() < 2:
            continue
        size = (hi - lo) * over
        I = np.round((P - lo) * over - .5).astype(int)
        ok = (I >= 0).all(-1) & (I[..., 0] < size[0]) & (I[..., 1] < size[1])
        mu, mv = np.full((size[1], size[0]), -9, np.float32), np.full((size[1], size[0]), -9, np.float32)
        U = np.broadcast_to(((part[0] + (part[1] - part[0]) * x / (n - 1)) * (tw - 1))[:, None], ok.shape)
        V = np.broadcast_to(((v + 1) / 2 * (th - 1))[None], ok.shape)
        mu[I[..., 1][ok], I[..., 0][ok]], mv[I[..., 1][ok], I[..., 0][ok]] = U[ok], V[ok]
        r = np.where(mu[..., None] < 0, 0, cv2.remap(src, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT))
        r = cv2.resize(r, tuple(int(z) for z in hi - lo), interpolation=cv2.INTER_AREA)
        old = out[lo[1]:hi[1], lo[0]:hi[0]]
        out[lo[1]:hi[1], lo[0]:hi[0]] = old * (1 - r[..., 3:]) + r
    return out


# ---------- weather and light ----------
def branches(t, amount=3.0, still=430):
    """Warp for a painted set: everything above y = still sways a little, more at the top."""
    def warp(x, y):
        k = np.clip((still - y) / still, 0, 1) * amount
        return k * np.sin(t * 1.7 + x / 260), .4 * k * np.sin(t * 2.1 + x / 150)
    return warp


def snow(im, t, seed, n, size, speed, blur=0.0, a=.9, wind=60):
    """Falling snow; every flake has its own size, speed and sway. Use three layers: far, middle (in front of the figure), near and soft."""
    r, m = np.random.default_rng(seed), np.zeros((H, W), np.uint8)
    for i in range(n):
        z = r.uniform(.6, 1.5)
        x = (r.uniform(0, 2100) - (wind * z + 14) * t + 20 * np.sin(t * 1.4 * z + i)) % 2100 - 90
        y = (r.uniform(0, 1180) + speed * z * t) % 1180 - 50
        cv2.circle(m, (int(x * 16), int(y * 16)), int(size * z * 16), int(150 + 105 * r.random()), -1, cv2.LINE_AA, 4)
    return _mist(im, _soft(m, blur) * a, PALE)


def rain(im, t, amount=1.0, slope=.12, seed=3):
    """Thin pale rain, far and near drops."""
    m = np.zeros((H, W), np.uint8)
    for n, long, speed, thick, light in ((130, 34, 1100, 1, 70), (42, 74, 1870, 2, 95)):
        r = np.random.default_rng(seed + long)
        for x, y, v in zip(r.uniform(-300, W + 300, n), r.uniform(0, H + 200, n), r.uniform(.85, 1.2, n)):
            b = (y + speed * v * t) % (H + 200) - 100
            a = x - b * slope
            cv2.line(m, (int(a * 8), int(b * 8)), (int((a - long * v * slope) * 8), int((b + long * v) * 8)), int(light * v), thick, cv2.LINE_AA, 3)
    return _light(im, m.astype(np.float32) / 255 * .55 * amount, "#B2D6CC")


@lru_cache(None)
def _cloud(seed):
    r, o = np.random.default_rng(seed), np.zeros((H, W), np.float32)
    for n, a in ((1, 1), (2, .6), (5, .32), (12, .14)):
        o = o + a * cv2.resize(r.standard_normal((n * 5, n * 4)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    o = np.hstack([o, o[:, ::-1]])
    return (o - o.min()) / (o.max() - o.min())


def fog(im, t, y, spread, k=.3, speed=-34, col="#9CC6E4", seed=41):
    """A bank of mist at height y that drifts sideways."""
    c = cv2.warpAffine(_cloud(seed), np.float32([[1, 0, -((speed * t) % (2 * W))], [0, 1, 0]]), (W, H), borderMode=cv2.BORDER_WRAP)
    return _mist(im, np.clip((c - .36) * 2.1, 0, 1) * np.exp(-((Y - y) / spread) ** 2) * k, col)


def glow(im, x, y, r, k=.4, col="#FF9433"):
    """Light in the air round the one warm thing: lamp, window, firefly."""
    return _light(im, np.exp(-((X - x) ** 2 + (Y - y) ** 2) / (2 * r * r)) * k, col)


def lit(im, x, y, r, k=.8):
    """Warm light that falls on what is drawn there: it colours the paint, black stays black."""
    a = (np.exp(-((X - x) ** 2 + (Y - y) ** 2) / (2 * r * r)) * k)[..., None]
    c = im[..., :3]
    warm = c * (1 - .55 * np.minimum(a, 1)) + c.mean(-1, keepdims=True) * a * np.array([1.75, 1.05, .50], np.float32)
    return np.dstack([warm, im[..., 3]]).astype(np.float32)


def breath(im, x, y, r, a, seed=0):
    """Breath in cold air. Let r grow and a go 0..1..0 while it drifts off."""
    if a <= .01:
        return im
    R = np.random.default_rng(seed)
    dots = [oval(x + 1.3 * r * d * np.cos(q), y + .6 * r * d * np.sin(q), r * w, r * w * .75)
            for q, d, w in zip(np.arange(8) * .785 + R.uniform(0, .5, 8), R.uniform(.2, .6, 8), R.uniform(.36, .6, 8))]
    return fill(im, dots, "#BFD6EA", a * .6, r * .16)


def _soft(m, blur): f = m.astype(np.float32) / 255; return cv2.GaussianBlur(f, (0, 0), blur) if blur > .3 else f
def _mist(im, m, col): return (im + (np.append(rgb(col), 1).astype(np.float32) - im) * m[..., None]).astype(np.float32)
def _light(im, m, col): return (im + m[..., None] * np.append(rgb(col), 0).astype(np.float32)).astype(np.float32)


def finish(im, f, dark=.42, grain=.010):
    """Last step of every frame: bloom round the moon or lamp, dark corners, fine grain."""
    c = im[..., :3]
    b = cv2.GaussianBlur(cv2.resize(np.clip(c - .52, 0, None), (480, 270), interpolation=cv2.INTER_AREA), (0, 0), 12)
    g = np.random.default_rng(f).standard_normal((H // 2, W // 2)).astype(np.float32)
    v = 1 - dark * np.clip(((X - 960) / 1200) ** 2 + ((Y - 540) / 760) ** 2, 0, 1.3)
    c = (c + cv2.resize(b, (W, H)) * .42 + cv2.resize(g, (W, H))[..., None] * grain) * v[..., None]
    return np.dstack([np.clip(c, 0, 1), np.ones((H, W), np.float32)]).astype(np.float32)
