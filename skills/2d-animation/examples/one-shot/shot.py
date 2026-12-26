"""One finished shot from four drawings: he talks, dips, and a finger goes up on the word "one".
Run inside this folder:  python shot.py           -> shot.mp4
                         python shot.py 10,36,42  -> only those frames, as PNG"""
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import sfx
import toon as t

TALK, DIP, HALF, UP = "art/1_talk.png", "art/2_dip.jpg", "art/3_halfway.jpg", "art/4_finger_up.jpg"
FRAMES, VOICE_AT, HIT = 84, 4, 40      # HIT = first frame of the finger-up drawing
MOUTHS = t.visemes("audio/line.json", FRAMES, VOICE_AT)
BLINK = {f0 + i: s for f0 in (20, 64) for i, s in enumerate((1, 1, 2, 2, 1, 1))}   # 1 = half closed, 2 = closed


def drawing(f):
    """Hold, wind-up (3 frames), in-between (3 frames), new pose."""
    return TALK if f < HIT - 6 else DIP if f < HIT - 3 else HALF if f < HIT else UP


@lru_cache(None)
def picture(d, mouth, blink, i):
    if d in (DIP, HALF):
        return t.load(d)
    im = t.talk(d, mouth, .42, -6)
    if blink:
        im = t.blink(im, t.find_eyes(t.load(d)), half=blink == 1)
    if i is not None:                  # landing: hand and head overshoot, the hair comes one drawing later
        k, h = t.settle(i), t.settle(i - 1) if i else -1.0
        im = t.bend(im, [(360, 300, (150, 260), 4 * k, -20 * k), (620, 200, (330, 330), -5 * k, 12 * k),
                         (480, 110, (120, 110), -5 * h, -13 * h), (770, 130, (90, 90), 5 * h, -9 * h)])
    return im


def shot(f):
    d = drawing(f)
    i = (f - HIT) // 2 if d == UP and f - HIT < 18 else None
    return t.over(t.flat("#FFFFFF"), picture(d, MOUTHS[f], BLINK.get(f, 0), i))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        t.render(shot, FRAMES, "shot.mp4", only=[int(x) for x in sys.argv[1].split(",")])
    else:
        mix = sfx.mix("tmp/mix.wav", FRAMES / t.FPS, voice=[(VOICE_AT / t.FPS, "audio/line.wav")],
                      fx=[((HIT - 5) / t.FPS, sfx.whoosh(.5)), (HIT / t.FPS, sfx.pop(.6))])
        t.render(shot, FRAMES, "shot.mp4", mix)
        print("shot.mp4")
