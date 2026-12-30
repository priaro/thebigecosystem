"""Two real shots from the clip "One trip": a big smile dies, then the last bit of bad luck falls on his head.
25 drawings of one face: 10 poses and 15 in-betweens. Look at it for EMOTION and for TIME: no face jumps to the next one,
every feeling stays long enough to read, everything that travels moves on every frame, and the orange is ONE drawing all the way.

    python shot.py            -> shot.mp4 (8.8 s)
    python shot.py 21,30,64   -> only those frames, as PNG
"""
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import act
import fx
import sfx
import toon as t

t.PAL += ["#E8912D"]
art = lambda name: t.load(f"art/{name}.png")

# ---------- the exposure sheet: first frame, drawing. "-" = an in-between, 2 or 3 frames, on the way from one pose to the next
SHEET = act.Sheet([(0, "beam"), (20, "fade"),                                     # - the smile closes
                   (23, "stiff"), (29, "widen"),                                  # - the eyes grow
                   (32, "freeze"),
                   (60, "sad"), (87, "lids"), (90, "shut"), (94, "wake"),         # - half shut, on both sides of the blink
                   (97, "dead"),
                   (103, "lift1"), (106, "half1"), (108, "half2"), (110, "lift2"),        # ---- the chin comes up, the neck grows out of the collar
                   (112, "up"), (127, "flinch"), (128, "press"),                  # -- a hit is quick, but not from nowhere
                   (131, "bonk"),
                   (136, "squint"), (140, "rise1"), (143, "rise2"),               # --- and up again
                   (146, "nest"), (175, "tufts"), (178, "mess"),                  # - the hair comes up behind the orange, see hair()
                   (192, "tired"), (195, "rest"), (199, "tired"), (202, "mess")]) # - half shut again, on both sides
S2, HIT, BONK = SHEET.start("sad"), SHEET.start("flinch") - 1, SHEET.start("bonk")        # second shot, the orange touches the hair, the squash
SPEAK, OFF, FRAMES = S2 + 3, 167, 212                                             # OFF: the orange starts to roll
RIG = act.Rig(head=(960, 560), hair=(960, 250), chest=(980, 1000), gap=290)       # the same head in all drawings: set once by hand


def track(f, keys):
    """A value for every frame from a few keys (frame, value): it leaves slowly and arrives slowly."""
    for (a, va), (b, vb) in zip(keys, keys[1:]):
        if a <= f < b:
            return np.array(va, float) + (np.array(vb, float) - va) * t.ease((f - a) / (b - a))
    return np.array(keys[0][1] if f < keys[0][0] else keys[-1][1], float)


# ---------- the head, in pixels, + = down. It starts a little BEFORE each new drawing and comes to rest after it.
HEAD = [(0, 0), (10, -4), (20, 7), (24, 11), (29, 14), (33, -9), (40, 0), (S2 - 1, 0),
        (S2, -9), (S2 + 9, 0), (84, 0), (90, 6), (97, 3)]
# From here the drawings hang on ONE smooth curve: the height of the point where his hair parts. PART = where each drawing has it.
CURVE = [(97, 410), (100, 413), (113, 284), (119, 290), (HIT, 287), (127, 330), (128, 385), (129, 435), (130, 475), (BONK, 552), (134, 584),
         (149, 417), (156, 425), (OFF, 424), (OFF + 5, 429), (OFF + 17, 424), (OFF + 27, 433), (FRAMES, 429)]
PART = {"dead": 407, "lift1": 366, "half1": 350, "half2": 326, "lift2": 326, "up": 289, "flinch": 326, "press": 413,
        "bonk": 569, "squint": 575, "rise1": 505, "rise2": 440}                    # all others: 424
TILT = [(OFF - 12, 0), (OFF + 1, 36), (OFF + 16, 36), (OFF + 28, -5), (OFF + 36, 0)]      # the head leans 3 degrees: THAT is why the orange rolls
PUPILS = [(858, 447), (1162, 453)]                                                # shocked eyes: us, left, right, down to the pockets
LOOK = [(37, (0, 0)), (41, (-27, 4)), (44, (-27, 4)), (49, (27, 4)), (52, (27, 4)), (56, (4, 38))]
SAD_EYES = ((799, 680, 30, 64), (1086, 676, 32, 66))                            # half-shut eyes are not found by themselves
MOUTHS = "uh ah eh eh l ah ah uh".split()                                         # "in the car", one mouth for two frames


def drop(f):
    """How far the head is from its place in the drawing."""
    return track(f, HEAD) if f < 97 else track(f, CURVE) - PART.get(SHEET.at(f)[0], 424)


def lean(f, x, y):
    """How far the tilt of the head carries a point of the hair to the right."""
    return float(track(f, TILT)) * max(1 - ((x - 960) / 900) ** 2 - ((y - 180) / 800) ** 2, 0) ** 2


def eyes_go(im, dx, dy):
    """The tiny pupils of the shocked drawing look somewhere else."""
    for x, y in PUPILS:
        im = t.patch(t.patch(im, x, y, 21, 21), x + dx, y + dy, 13, 15, "#000000")
    return im


def hair(f):
    """nest -> tufts -> mess, first on the left, then on the right: each side springs up after the orange has left it.
    The seam between the two sides lies under the orange."""
    side = lambda start: art("nest" if f < start else "tufts" if f < start + 3 else "mess")
    first, then = SHEET.start("tufts"), OFF + 16
    x = int(ROLL[f - OFF][0]) if f < then else 985
    return np.concatenate([side(first)[:, :x], side(then)[:, x:]], 1)


@lru_cache(64)
def face(f):
    name, i = SHEET.at(f)
    n = (f - SPEAK) // 2
    if name == "sad" and 0 <= n < len(MOUTHS):
        im = t.talk("art/sad.png", MOUTHS[n], .8, eyes=SAD_EYES)
    elif name == "flinch":
        im = act.lids(art("half2"), t.find_eyes(art("half2")), .5)
    else:
        im = hair(f) if SHEET.start("tufts") <= f < OFF + 20 else art(name)
    shiver = []
    if name == "freeze":
        im, shiver = eyes_go(im, *track(f, LOOK)), act.tremble(RIG, 2 * i, .4 if i > 5 else 0)
    dy, tilt = drop(f), track(f, TILT)
    give = track(f, [(BOUNCE - 1, 0), (BOUNCE + 1, 20), (BOUNCE + 5, -5), (BOUNCE + 9, 0)])          # the shoulder under the orange
    spring = track(f, [(177, 0), (181, -10), (186, 0)])                                              # the hair goes a little too far up
    nod = [(960, 430, (720, 600), 0, dy), (*RIG.chest, (754, 638), 0, dy * .2)] if f >= 97 else [(*RIG.head, (667, 609), 0, dy), (*RIG.chest, (754, 638), 0, dy * .4)]
    return act.move(im, nod, shiver, [(960, 180, (900, 800), tilt, 0), (640, 480, (330, 420), 0, -tilt * .3), (1330, 560, (330, 420), 0, tilt * .3),
                                  (1440, 790, (270, 210), 0, give), (985, 150, (420, 170), 0, spring)])


# ---------- the orange: one drawing, a new place on EVERY frame. (x, y, turn, stretch), in the pixels of the drawings
SIZE, NEST, TOP = 150 / 353, (1003, 241), -31                                    # TOP: the turn that has its star on top
RIM = {"rise2": [(760, 360), (820, 325), (885, 308), (950, 318), (1010, 340), (1060, 325), (1090, 320), (1150, 330), (1230, 350), (1230, 470), (760, 470)],
       "nest": [(864, 262), (888, 288), (950, 296), (1010, 321), (1050, 314), (1110, 304), (1170, 300), (1230, 310), (1230, 420), (868, 420)]}     # hair in front of it


def rolls():
    """Rocks back a little, tips over, rolls down the hair faster and faster, then one bounce on the shoulder and out."""
    hill = np.array(fx.curve([NEST, (1040, 200), (1095, 170), (1175, 180), (1260, 255), (1322, 395)], 40))
    way = [(NEST[0] - 4 * np.sin(np.pi * k / 5), NEST[1], TOP - 3 * np.sin(np.pi * k / 5), 1) for k in range(5)]
    for k in range(1, 14):
        x, y = hill[round((k / 13) ** 1.4 * (len(hill) - 1))]
        way.append((x, y, TOP + (x - NEST[0]) * .4, 1))
    way = [(x + lean(OFF + k, x, y), y + drop(OFF + k), turn, 1) for k, (x, y, turn, _) in enumerate(way)]
    x, y, turn, _ = way[-1]
    vx, vy, bounced = 32, 74, None
    while y < 1300:                                                               # free fall: the speed grows by the same amount each frame
        x, y, vy, turn = x + vx, y + vy, vy + 13, turn + 14
        if bounced is None and y > 610:                                           # the shoulder
            y, vx, vy, bounced = 632, 55, -58, len(way)
        way.append((x, y, turn, .86 if len(way) == bounced else 1.04))
    return way, OFF + bounced


ROLL, BOUNCE = rolls()
STEPS = (22, 38, 54, 70, 86, 102, 118)                                            # pixels per frame of the fall: always more
FALL = [(985, -28 - sum(STEPS[k:]), TOP - 6 * (7 - k), 1 + .02 * k) for k in range(7)]
LAND = [(985, -28, TOP, 1.14), (984, 18, TOP, .98), (982, 106, TOP, .84), (980, 185, TOP, .7), (978, 262, TOP, .6)]


def sits(f):
    """From the squash to the roll: it gets round again as slowly as the head comes up, and sinks into the hair."""
    stretch = track(f, [(BONK, .57), (133, .53), (136, .58), (147, 1.07), (152, .97), (157, 1)])
    under = track(f, [(BONK, -116), (135, -114), (142, -110), (151, -33)])        # its lower edge, seen from the parting of the hair
    x = track(f, [(140, 976), (151, NEST[0])])
    return x + lean(f, *NEST), track(f, CURVE) + under - 150 * stretch, TOP, stretch


def orange(back, him, f):
    """Behind the dent of the pressed hair, in front of him when it falls and rolls, and in the nest between the two."""
    k, name = f - HIT + len(FALL), SHEET.at(f)[0]
    if k < 0 or f - OFF >= len(ROLL):
        return t.over(back, seen(him, f))
    place = (FALL + LAND)[k] if f < BONK else sits(f) if f < OFF else ROLL[f - OFF]
    if name in ("bonk", "squint", "rise1"):
        return t.over(put(back, place, f), seen(him, f))
    out = put(t.over(back, seen(him, f)), place, f)
    if name == "rise2" or name == "nest" and f < OFF + 12:
        mask = np.zeros((t.H, t.W), np.uint8)
        rim = np.array(RIM[name], float) + (lean(f, *NEST), drop(f))
        cv2.fillPoly(mask, [np.round(rim * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        out = t.over(out, seen(him * (mask[..., None] / 255).astype(np.float32), f))
    return out


def put(im, place, f):
    """The orange at a place in the drawing, on the finished picture: there is room for it above the drawing."""
    (x, y, turn, stretch), z = place, zoom(f)
    return fx.prop(im, art("orange"), (960, 540), (960 + (x - 960) * z, 1080 + (y - 1080) * z + shake(f)), SIZE * z, turn, stretch)


# ---------- camera: also on every frame
def zoom(f):
    """The second shot goes back while he looks up. That makes the room the orange falls through."""
    return float(track(f, [(88, .86), (116, .76)]))


def shake(f):
    n = f - BONK
    return 11 * np.exp(-n / 3.5) * np.cos(n * 1.25) if 0 <= n < 14 else 0


def seen(im, f, z=None):
    """The picture as the camera sees it, its lower edge stays on the lower edge of the screen."""
    z = z or zoom(f)
    return t.camera(im, 960, 1080 - 540 / z - shake(f) / z, z)


def film(f):
    if f < S2:                                                 # a close-up with a slow push in. The cut goes to a much wider shot: it must not look like a jump
        return t.camera(t.over(art("door"), face(f)), 985, 535, 1.26 + .04 * t.ease(f / S2))
    him = fx.sweat_bead(face(f), 1222, 600, (f - S2 - 4) * .56, 20 * np.clip((S2 + 27 - f) / 5, .1, 1), 130) if f < S2 + 27 else face(f)
    him = fx.marks(him, 976, 350, 235, (f - BONK) // 2, (-165, -140, -40, -15), 13)
    return orange(seen(art("door"), f, 1.03 + .4 * (zoom(f) - .76)), him, f)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        t.render(film, FRAMES, "shot.mp4", only=[int(x) for x in sys.argv[1].split(",")])
    else:
        s = lambda f: f / t.FPS
        fxs = [(s(20), sfx.pluck(180, .7)), (s(90), sfx.noise(.5, 80, 320) * .25), (s(HIT + 1), sfx.bonk(1.1)), (s(BOUNCE), sfx.thud(.4))]
        t.render(film, FRAMES, "shot.mp4", sfx.mix("tmp/mix.wav", FRAMES / t.FPS, voice=[(s(SPEAK), "line.wav")], fx=fxs))
        print("shot.mp4")
