"""walk.py: plays walk drawings so that the feet do not slide.
Best with 8 side-view drawings of one cycle on a flat green or clear background, all at the same size:
contact, down, passing, up, then the same four on the other foot.

    w = walk.Walk([t.load(f"art/w{k}.png", key="#00FF00") for k in range(8)])
    im = w.draw(background, k=f // 2, x=300, floor=930, size=.5)       # x = place of the body at k = 0
"""
import cv2
import numpy as np
import toon as t


def ground(im, share=.025):
    """(floor line, [(left, right) edge of every part that touches the floor]) of one drawing."""
    solid = im[..., 3] > .5
    rows = np.where(solid.sum(1) > 16)[0]                    # a speck of dirt is no foot
    if not len(rows):
        raise ValueError("empty drawing: is the background really cut out?")
    low, high = rows.max(), rows.min()
    cols = np.where(solid[int(low - (low - high) * share):low + 1].any(0))[0]
    parts = np.split(cols, np.where(np.diff(cols) > 12)[0] + 1)
    return low, [(int(p[0]), int(p[-1])) for p in parts if len(p) > 8]


def steps(drawings, direction=1):
    """How far the body goes after each drawing, measured on the foot that stands: that foot must stay on its spot.
    When a heel lands or lifts, one edge of the foot is not down yet: the edge that moved most is the true one."""
    feet = [ground(d)[1] for d in drawings]
    if not all(feet):
        raise ValueError(f"no foot found in drawing {[n for n, p in enumerate(feet) if not p]}: cut off below?")
    stride = max(p[-1][1] - p[0][0] for p in feet)              # distance of the feet in the widest drawing
    guess, out = 2 * stride / len(drawings) if stride > 60 else 90.0, []
    for a, b in zip(feet, feet[1:] + feet[:1]):
        moved = [max(direction * (x[0] - y[0]), direction * (x[1] - y[1])) for x in a for y in b]
        good = [m for m in moved if .35 * guess < m < 1.9 * guess]
        out.append(min(good, key=lambda m: abs(m - guess)) if good else guess)
    return out


class Walk:
    """drawings = loaded, cut-out pictures. step = your own list if the measured one looks wrong.
    A RUN has drawings in the air: give lift={number of the drawing: pixels over the floor} and your own step list."""
    def __init__(self, drawings, direction=1, step=None, lift=None):
        self.art, self.direction = tuple(drawings), direction
        self.step = tuple(step or steps(drawings, direction))
        self.floor = tuple(ground(d)[0] + (lift or {}).get(n, 0) for n, d in enumerate(drawings))
        if len(self.step) != len(self.art):
            raise ValueError("one step for each drawing, please")
        if step is None and (lift or len(drawings) != 8):
            print("walk: steps are measured for a walk of 8 drawings. Look at the feet, or give step=[...]:", [round(s) for s in self.step])

    def way(self, k):
        """Distance walked after k drawings, in pixels of the drawing."""
        n = len(self.art)
        return self.direction * (sum(self.step) * (k // n) + sum(self.step[:k % n]))

    def draw(self, back, k, x, floor, size=1.0, first=0):
        """The figure on `back` at drawing k. first = drawing to begin with. The camera may pan: change x and the set by the same amount."""
        j = (k + first) % len(self.art)
        gone = (self.way(k + first) - self.way(first)) * size
        return t.over(back, place(self.art[j], size, (t.W / 2, self.floor[j]), (x + gone, floor)))


def place(im, size, src, dst):
    """Scale a drawing and put its point src on dst."""
    m = np.array([[size, 0, dst[0] - src[0] * size], [0, size, dst[1] - src[1] * size]])
    return cv2.warpAffine(im, m, (t.W, t.H), flags=cv2.INTER_AREA if size < 1 else cv2.INTER_CUBIC).clip(0, 1)
