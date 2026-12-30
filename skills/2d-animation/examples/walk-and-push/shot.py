"""Two real shots from the clip "The door": a relaxed walk, then a man against a door that does not open.
48 drawings of the figure, 24 of them are in-betweens. No lip sync. Look at it for WALK, IN-BETWEENS, EFFORT and ANTICIPATION.

    python shot.py            -> shot.mp4 (13.8 s)
    python shot.py 60,84,99   -> only those frames, as PNG

How it stays natural:
  1. Big change of the body = a drawn in-between, 2 to 4 frames, in the table PLAN (reach, two_hands, fold_in, foot_up, turn_in ...).
  2. The standing foot stays on its spot. dx in PLAN is chosen so that the shoe of the next drawing lands on the shoe of this one.
  3. No drawing is dead: the body leans towards the next one before it goes and settles after it comes (lean, glide).
  4. A step is drawn in the air, too: a foot never jumps from one place on the ground to the next (foot_up, mid_step, drop_arm).
  5. What travels (camera, flight, a foot that slips) gets a new place on EVERY frame.
  6. A soft oval shadow holds him on the ground. It gets small when he flies.
"""
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import cv2
import numpy as np
import act
import fx
import sfx
import toon as t
import walk

art = lambda name: t.load(f"art/{name}.png")
LEGS = [f"walk{k}" for k in range(1, 9)]
HOLD = 3                                        # frames for each walk drawing: a step every 12 frames is a stroll, 8 is a hurry
STREET_END = 14 * HOLD                          # first frame of shot 2
FLOOR = 932                                     # the ground line in the drawings
DOOR = 1300                                     # where the hands touch the door


def glide(im, dx, dy, hand=None):
    """The body moves by (dx, dy), the shoes stay: the legs lean along. hand = x of a hand that must stay where it is, too."""
    y, x = np.mgrid[0:t.H, 0:t.W].astype(np.float32)
    k = t.ease((FLOOR - y) / 350)
    if hand:
        k = k * (1 - t.ease((x - hand + 220) / 200))
    return cv2.remap(im, np.float32(x - dx * k), np.float32(y - dy * k), cv2.INTER_CUBIC).clip(0, 1)


# ---------- shot 1: the walk, the camera follows ----------
@lru_cache(1)
def walker():
    return walk.Walk([art(n) for n in LEGS])    # measures by itself how far each drawing steps


def street(f):
    k, first, size = f // HOLD, 7, .74
    man, camera = walker(), 110 + 23 * f        # the camera moves on every frame, always at the same speed
    x = 640 + 110 - camera + (man.way(k + first) - man.way(first)) * size          # the foot: fixed to the ground
    part = (f % HOLD - 1) / HOLD                                                   # the body: goes on between two drawings
    j = (k + first) % 8
    im = glide(man.art[j], part * man.step[j], 0)
    back = fx.shadow(t.pan(t.load_wide("art/set_street.png"), camera), x + part * man.step[j] * size, 968, 130)
    return t.over(back, walk.place(im, size, (t.W / 2, man.floor[j]), (x, 968)))


# ---------- shot 2: the door ----------
# (drawing, frames, dx, more). more is a dict, (first, last) = value on the first and on the last frame of the drawing:
#   tilt = degrees round the standing foot.   pull = stretch of the body away from the hands on the door: his feet slip.
#   foot, hand = (x, y, first, last, lift): only the shoe or hand near (x, y) goes on by this many pixels, so a long step has no hole.
PLAN = [("walk6", 3, -429), ("walk7", 3, -336), ("walk8", 3, -231), ("walk1", 3, -164), ("walk2", 3, -89),
        ("reach", 4, -58), ("touch", 9, 40), ("bump", 24, 40),                              # one cool hand, a bump, hm?, a second try
        ("let_in", 3, 83), ("two_hands", 3, 87), ("let_go", 5, 68),                         # the second hand comes, one foot steps back
        ("hands_off", 3, 72, {"foot": (750, 900, 40, -10), "hand": (988, 392, 32, -8)}), ("step_back", 4, 11, {"tilt": (1, -9)}), ("step_away", 4, -195, {"tilt": (7, 0)}),
        ("wind_up", 11, 40, {"foot": (955, 900, 0, -60)}),                                  # HOLD the wind-up ...
        ("fold_in", 4, -184, {"foot": (950, 800, 50, -20), "tilt": (-13, 0)}), ("gather", 3, 36, {"foot": (670, 850, 30, 0)}),            # the leg folds in
        ("swing", 6, 45), ("lunge", 3, 30), ("arms", 2, 45), ("push1", 6, 0),               # ... gather all the strength, attack
        ("foot_up", 3, 9, {"foot": (813, 890, 70, 10)}), ("push4", 3, 10),
        ("push2", 9, 0, {"pull": (1, 1.06), "foot": (784, 915, 0, -70)}),                   # ONE long effort
        ("slip", 4, -7, {"pull": (.94, 1.0)}), ("push3", 9, 0, {"pull": (.98, 1.01)}),      # the feet slip away
        ("slip", 3, -7, {"pull": (1.0, .91)}), ("foot_on", 3, 0, {"pull": (1.09, 1.065), "foot": (712, 880, -50, 40)}),
        ("push4", 3, 10, {"pull": (1.06, 1)}), ("push2", 8, 0), ("push1", 8, 0),            # once more
        ("stand_up", 3, 5, {"foot": (566, 890, 0, 70)}), ("step_back", 3, -3), ("turn_in", 3, -11), ("front", 3, 5), ("turn", 3, 90),
        ("tip_back", 3, 50, {"tilt": (-7, -2)}), ("fall_back", 5, 0, {"foot": (815, 915, 45, -55, 16)}),                     # his back hits the door
        ("fall_out", 3, 0, {"foot": (1015, 920, 0, -90, 22)}), ("back_mid", 2, 0, {"foot": (620, 783, 25, 0)}),            # his feet walk out
        ("back1", 5, 0), ("back_mid", 3, 0), ("back2", 8, 0),                               # now with the back: one slow kick
        ("back_mid", 2, 0, {"foot": (620, 783, 0, 25)}), ("fall_out", 3, 0, {"foot": (1015, 920, -90, 0, 22)}),
        ("fall_back", 3, 0, {"foot": (990, 915, 0, -60, 20)}), ("push_off", 3, 50), ("swing_up", 3, 40), ("mid_step", 3, 19), ("turn_back", 4, 0),
        ("drop_arm", 3, -2), ("gather", 3, 216, {"foot": (670, 850, 50, -50)}),             # away from the door, round, and back again
        ("step_back", 4, -185, {"tilt": (1, -9), "foot": (747, 807, 55, 0)}), ("step_away", 4, -399, {"tilt": (7, 0)}),
        ("wind_up", 5, -165, {"foot": (955, 900, 0, -60)}), ("fold_in", 4, -389, {"foot": (950, 800, 50, -20), "tilt": (-13, 0)}),
        ("gather", 3, -169, {"foot": (670, 850, 30, 0)}), ("bend", 3, -200), ("crouch", 8, -175),                       # gets ready for a run
        ("swing", 3, -160), ("lunge", 3, -145), ("jump", 6, -110), ("arms", 2, 45), ("push1", 12, 0)]
STARTS = [sum(r[1] for r in PLAN[:n]) for n in range(len(PLAN))]
FRAMES = STREET_END + STARTS[-1] + PLAN[-1][1]
start = lambda name, nth=0: [a for a, r in zip(STARTS, PLAN) if r[0] == name][nth]
SECOND_TRY = start("bump") + 15
HITS = {start("bump"): 6, SECOND_TRY: 3, start("push1"): 6, start("fall_back"): 5, start("back1"): 3, start("push1", 2): 6}      # how hard
ON_DOOR = ("touch", "bump", "push1", "push2", "push3", "push4", "slip", "foot_up", "foot_on")


@lru_cache(None)
def head(name):
    """Middle of the hair: tells how far the body goes from one drawing to the next."""
    im = art(name)
    y, x = np.where((np.abs(im[..., :3] * 255 - t.hexc("#241C22")).max(-1) < 14) & (im[..., 3] > .9))
    return np.array([x.mean(), y.mean()])


def lean(row, n):
    """How far the body leans in frame n of this drawing: comes from the one before, settles, goes to the next one."""
    frames, here = PLAN[row][1], head(PLAN[row][0]) + [PLAN[row][2], 0]
    way = lambda r: head(PLAN[r][0]) + [PLAN[r][2], 0] - here if 0 <= r < len(PLAN) else np.zeros(2)
    if frames < 5:                                             # in-between: one even move
        k = (n - (frames - 1) / 2) / frames
        move = way(row + 1) * k if k > 0 else way(row - 1) * -k
    else:                                                      # pose: a soft landing, a small start
        come, go = (.26, .1, 0, -.03, -.015), (.34, .16, .05)
        move = way(row - 1) * (come[n] if n < 5 else 0) + way(row + 1) * (go[frames - 1 - n] if frames - n < 4 else 0)
    return np.clip(move, (-80, -45), (80, 45))


@lru_cache(24)
def pose(row, n):
    """Drawing + its small life. n = frames since it came."""
    name, frames, _, *more = PLAN[row]
    more, u = more[0] if more else {}, n / max(PLAN[row][1] - 1, 1)
    im, move = art(name), lean(row, n)
    between = lambda pair: pair[0] + (pair[1] - pair[0]) * t.ease(u)
    if name == "jump":                                         # in the air: an arc, a new place on every frame
        u = (n + .5) / frames
        return t.affine(im, dx=130 * u, dy=20 - 240 * u * (1 - u), rot=-5 + 12 * u, at=(900, 600))
    if name == "bump":                                         # looks at his hand, leans back, tries again
        im = fx.disc(t.patch(im, 1131, 284, 8, 10), *((1131, 284) if n < 6 or n > 14 else (1129, 275)), 5, 7, "#000000")
        move = move + [np.interp(n, (8, 12, 13, 15, 17, 20), (0, -30, -30, 16, 5, 0)), 0]
    if name.startswith("push") and n > 2:                      # shakes with effort, more and more
        move = move + fx.shiver(n // 2, 1.5 + 2.5 * u)
    if name == "touch" and n < 3:                              # the arm still opens: hand back, elbow down
        k = (1, .55, .2)[n]
        im = act.move(im, [(1262, 300, (190, 170), -62 * k, 26 * k), (1120, 400, (120, 110), -8 * k, 24 * k)])
    if name == "wind_up":                                      # sinks deeper and deeper
        im = t.affine(im, rot=-4 * t.ease(u), at=(545, FLOOR))
    if name in ("crouch", "swing"):                            # down and back before he shoots off
        move = move + [-14 * t.ease(u), 12 * t.ease(u)]
    im = glide(im, *move, hand=DOOR - PLAN[row][2] if name in ON_DOOR else None)
    for x, y, a, b, *lift in [more[k] for k in ("foot", "hand") if k in more]:       # in a long pose only during the last 5 frames
        way = a + (b - a) * (u if frames < 5 else t.ease((n - frames + 5) / 4))
        most = max(abs(a), abs(b))                             # a longer way needs a wider bend
        up = sum(lift) * abs(way - (a if b else 0)) / abs(b - a)                     # it leaves the ground, or comes down
        im = act.move(im, [(x, y, (90 + 1.7 * most, 77 + 1.45 * most), way, -up)])
    if "tilt" in more:
        im = t.affine(im, rot=between(more["tilt"]), at=(np.mean(walk.ground(im)[1][0]), FLOOR))
    if "pull" in more:
        im = t.affine(im, sx=between(more["pull"]), sy=1, at=(DOOR, FLOOR))
    im[..., :3] = np.minimum(im[..., :3], im[..., 3:])         # bending can leave white specks on the edge
    return im


@lru_cache(None)
def spot(f):
    """(middle, half width) of the shadow in frame f: under the legs, smaller when he is in the air."""
    row = max(n for n, a in enumerate(STARTS) if a <= f)
    legs = pose(row, f - STARTS[row])[620:, :, 3]
    x = np.interp((.04, .96), np.cumsum(legs.sum(0)) / legs.sum(), np.arange(t.W)) + PLAN[row][2]
    x = np.minimum(x, 1125)                                    # no further than the wall
    high = FLOOR - 620 - np.where(legs.max(1) > .5)[0].max()
    return np.array([x.mean(), (np.ptp(x) / 2 + 45) * np.clip(1 - high / 260, .45, 1)])


def door(f):
    row = max(n for n, a in enumerate(STARTS) if a <= f)
    x, wide = np.mean([spot(np.clip(k, 0, STARTS[-1] + PLAN[-1][1] - 1)) for k in range(f - 2, f + 3)], 0)          # the shadow glides
    im = t.over(fx.shadow(art("set_door"), x, FLOOR + 38, wide, 14), t.affine(pose(row, f - STARTS[row]), dx=PLAN[row][2], dy=40))
    since = lambda a: (f - a) // 2 if f >= a else -1           # effects: a new drawing every 2 frames
    for a, hard in HITS.items():                               # the door answers: marks on the glass, the picture jolts
        im = fx.marks(im, 1300, 390, 70, since(a), (-70, -35, 0, 35), 8, col="#50547C")
        im = fx.jolt(im, since(a), hard)
    for a, x, y in ((start("push3"), 1015, 420), (start("push1", 1), 1090, 370), (start("back2"), 1215, 240)):
        im = fx.sweat(im, x, y, since(a), 11, drift=-1.5)      # drops fly when it gets hard
    return fx.puff(im, 385, 965, since(start("jump")), 40, side=-1)


def film(f):
    return street(f) if f < STREET_END else door(f - STREET_END)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        t.render(film, FRAMES, "shot.mp4", only=[int(x) for x in sys.argv[1].split(",")])
    else:
        at = lambda f: (STREET_END + f) / t.FPS
        steps = [(f / t.FPS, sfx.step(.7)) for f in range(HOLD, STREET_END + 5 * HOLD, 4 * HOLD)]
        steps += [(at(a), sfx.step(.5)) for n, a in enumerate(STARTS) if PLAN[n][0] in ("step_away", "fall_out", "front", "turn_back")]
        hits = [(at(a), sfx.thud(v)) for a, v in zip(HITS, (.45, .3, .7, .6, .3, .8))]
        air = [(at(start("swing", n)), sfx.whoosh(.8)) for n in (0, 1)] + [(at(start("front")), sfx.whoosh(.5))]
        t.render(film, FRAMES, "shot.mp4", sfx.mix("tmp/mix.wav", FRAMES / t.FPS, fx=steps + hits + air))
        print("shot.mp4")
