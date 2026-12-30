"""NIGHTFALL example: a heavy stranger walks through the snow and stops. Three pictures, cut into six parts, moved on every frame.
Run inside this folder:  python shot.py           -> shot.mp4
                         python shot.py 0,30,60   -> only those frames, as PNG"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import gait
import night as n
import sfx
import toon as t

FRAMES, SIZE, GROUND = 76, .66, 984            # SIZE = figure on screen, GROUND = snow line under his feet
SHOE = gait.Shoe(heel=(1180, 947), ball=(870, 947), ankle=(1108, 806), size=.48)      # read off art/leg.jpg
WALK = gait.Walk(SHOE, stop=1230, step=390)
FIGURE = n.shift(0, GROUND) @ n.scale(SIZE)    # figure pixels -> world pixels


# ---------- cut the pictures into parts (points in 1920x1080 pixels of each picture) ----------
HEAD = [(700, 80), (980, 80), (964, 152), (892, 184), (874, 216), (874, 290), (890, 320), (876, 352), (860, 372), (700, 372)]
COLLAR = [(890, 184), (980, 180), (980, 380), (880, 376)]                              # closes the gap behind the turning head
COAT = [(872, 120), (1800, 120), (1800, 760), (1504, 760), (1320, 730), (1228, 764), (1104, 828), (1092, 816), (1056, 744),
        (1010, 636), (968, 550), (910, 444), (872, 368)]


@lru_cache(None)
def parts():
    him, leg = n.load("art/walker.jpg", green=True), n.load("art/leg.jpg", green=True)
    shoe = n.cut(leg, [(670, 770), (964, 770), (1040, 818), (1120, 840), (1240, 856), (1240, 946), (670, 946)])
    trouser = n.cut(leg, [(910, -10), (1250, -10), (1250, 848), (1190, 844), (960, 792), (966, 720)])
    k = 1.25                                                                            # the leg lies down: hip left, ankle right
    lying = np.rot90(trouser.im[:int(850 * k), int(910 * k):int(1250 * k)], 1).copy()
    body = n.cut(n.without(him, HEAD, fill="#0A0B12", back=COLLAR), COAT + [(872, 300)], 1.0)
    return {"set": n.load("art/set.jpg"), "head": n.cut(him, HEAD), "coat": body, "trouser": n.layer(lying),
            "heel": n.cut(shoe, [(848, 700), (1300, 700), (1300, 1000), (848, 1000)], 2),
            "toe": n.cut(shoe, [(600, 700), (898, 700), (898, 1000), (600, 1000)], 2)}


# ---------- the figure ----------
NECK = [(876, 196), (930, 178), (972, 230), (966, 320), (930, 352), (886, 340), (872, 270)]   # soft dark behind the jaw, so no light edge shows there


def leg(im, V, s, side):
    p, G, tone = parts(), V @ FIGURE, 1 if side else .74                                # far leg darker
    hip, knee, ankle, heel, toe = WALK.leg(s, side)
    im = n.draw(im, p["toe"], G @ toe, tone=tone)
    im = n.draw(im, p["heel"], G @ heel, tone=tone)
    down = (ankle - knee) / np.hypot(*(ankle - knee))
    line = [hip + (hip - knee) * .12, (hip + knee) / 2, knee + (hip - knee) * .07, knee, knee + (ankle - knee) * .07, (knee + ankle) / 2, ankle + down * 34]
    return n.strip(im, p["trouser"], n.place(G, n.curve(line, 60)), 160 * SIZE * n.zoom_of(V), tone=tone)


def cloth(s):
    """The coat reacts late: its front edge first, its tail last. One arm swings inside it."""
    front, back, arm = WALK.opening(s - .05), WALK.opening(s - .13), .25 * WALK.swing(s)
    speed = (WALK.opening(s - .10) - WALK.opening(s - .16)) / .06
    late = s - WALK.end - .55
    stop = np.exp(-4.2 * late) * np.sin(13 * late) if late > 0 else 0

    def warp(x, y):
        q = np.maximum(0, y - 425)
        q = q * q / (q + 60)
        k = np.clip((y - 400) / 420, 0, 1.1) ** 1.5
        r = np.clip((x - 1090 + (1 - back) * 160) / 330, 0, 1)
        f, b = (1 - front) * .56, (1 - back) * .56
        dx = -(f * (1 - r) + b * r) * q - b * 150 * k * r - 46 * stop * k * (1 + r) + 1.2 * speed * k * r
        dy = b * 150 * k * r - 14 * stop * k * r
        a = np.exp(-((x - 958 - (y - 250) * .30 - dx + arm * (y - 250) * .5) / 92) ** 2) * np.clip((y - 235) / 120, 0, 1) * np.clip((720 - y) / 120, 0, 1)
        return dx + arm * (y - 250) * a, dy - arm * (x - 958) * a * .5
    return warp


def ground_marks(im, V, s):
    """Moon shadow, contact shadow under each foot, footprints that stay."""
    x, G = WALK.hips(s)[0] * SIZE, V @ FIGURE
    away = (x - 960) * .42                                                              # the shadow turns away from the moon
    cast = [(x - 62, 982), (x + 62, 982), (x + 92 + away, 1078), (x + 58 + away * 1.35, 1136), (x - 48 + away * 1.35, 1136), (x - 84 + away, 1078)]
    im = n.fill(im, n.place(V, n.curve(cast, 60, closed=True)), "#1B2C55", .34, 15)
    for side in (0, 1):
        for start, _, heel in WALK.stands(side):
            if start < s and heel > WALK.stop + 200:
                sole = [n.place(G, n.oval(heel + dx, 6 - 5 * side, rx, ry)) for dx, rx, ry in ((-122, 74, 11), (-14, 28, 9))]
                im = n.fill(im, sole, "#3C5588", .55 * n.ease(s, start, start + .1), 1.4)
        fx, fy, angle, _ = WALK.foot(s, side)
        near = .55 * np.clip(1 + fy / 60, 0, 1) * (1 - .4 * min(1, abs(np.radians(angle))))
        im = n.fill(im, n.place(G, n.oval(fx - 70, 5, 104, 11)), "#0E1935", near, 3.5)
    return im


def kicked_snow(im, V, s):
    for i in range(1, WALK.steps):
        start, heel = WALK.landing(i)
        q = (s - start) / .40
        if 0 < q < 1:
            r = np.random.default_rng(i)
            v, up, z = r.uniform(-1, 1, 22), r.uniform(16, 46, 22), r.uniform(.6, 1.4, 22)
            flakes = [n.place(V, n.oval(heel * SIZE - 28 + np.sign(a) * 44 + a * 74 * q ** .55, GROUND + 3 - b * np.sin(np.pi * q) * (1 - abs(a) * .4),
                                        5.6 * c * (1 - .4 * q), 4.4 * (1 - .4 * q), 12)) for a, b, c in zip(v, up, z)]
            im = n.fill(im, flakes, "#DCE8F5", .75 * (1 - q), 2)
    return im


def stranger(im, V, s):
    p, ph, go = parts(), WALK.phase(s), WALK.going(s)
    im = leg(ground_marks(im, V, s), V, s, 0)
    hx, hy = WALK.hips(s)
    lean = 1.3 * np.sin(ph - .6) * go + 2.9 * n.ease(s, 2.0, 2.5) - 2 * n.dip(s, 2.36, .10)
    body = V @ FIGURE @ n.shift(hx - 1040, hy - 500) @ n.turn(lean, (1040, 500))
    im = leg(kicked_snow(im, V, s), V, s, 1)
    im = n.draw(im, p["coat"], body, cloth(s))
    im = n.fill(im, n.place(body, n.curve(NECK, 40, closed=True)), "#0F0F17", 1, 9)
    nod = -2.6 * np.sin(ph - 1.5) * go - 1.7 - 2.9 * n.ease(s, 2.35, 2.75)              # the head follows the hips late
    return n.draw(im, p["head"], body @ n.turn(nod, (888, 300)))


# ---------- the shot ----------
def shot(f):
    s, u = f / n.FPS, f / FRAMES
    V = n.view(930 - 120 * n.ease(u, .1), 568 + 26 * n.ease(u, .2), 1.03 + .17 * n.ease(u, .2))
    im = n.draw(None, parts()["set"], V, n.branches(s))
    im = n.snow(n.fog(im, s, 740, 60), s, 3, 150, 1.5, 85, a=.75)
    im = stranger(im, V, s)
    im = n.snow(im, s, 5, 70, 2.6, 150, .8, .85)
    im = n.snow(im, s, 7, 14, 7, 280, 4, .55, wind=130)
    return n.finish(im, f)


def sound():
    snow_step = lambda v: v * sfx.noise(.24, 500, 3800) * np.exp(-14 * sfx.time(.24))
    steps = [(WALK.landing(i)[0], snow_step(1.0)) for i in range(2, WALK.steps)] + [(WALK.together, snow_step(.6))]
    heavy = [(at, sfx.thud(.5)) for at, _ in steps]
    wind = sfx.noise(FRAMES / n.FPS, 160, 620) * .05
    return sfx.mix("tmp/mix.wav", FRAMES / n.FPS, fx=steps + heavy, bed=wind, lufs=-17)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        t.render(shot, FRAMES, "shot.mp4", only=[int(x) for x in sys.argv[1].split(",")])
    else:
        t.render(shot, FRAMES, "shot.mp4", sound())
        print("shot.mp4")
