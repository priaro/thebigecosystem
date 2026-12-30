"""catalog.py: shows every face, effect and move on ONE drawing, so you see which ones fit your character.
Run it once for each new character, before you plan the shots:
    python SKILL/scripts/catalog.py art/s1_talk.png            -> out/faces.png, out/effects.png, out/moves.mp4
    python SKILL/scripts/catalog.py art/s1_talk.png "#00FF00"  a figure on green
The drawing: head and chest, plain oval eyes, small closed mouth."""
import sys
from pathlib import Path
import cv2
import numpy as np
import act
import fx
import toon as t


def close(im, r):
    """The camera on the head, with room for effects round it."""
    room = cv2.copyMakeBorder(im, 400, 0, 0, 0, cv2.BORDER_REPLICATE)
    z = min(t.H / (7.5 * r.gap), 3)
    m = np.array([[z, 0, t.W / 2 - r.head[0] * z], [0, z, t.H / 2 - (r.head[1] + 400) * z]])
    return cv2.warpAffine(room, m, (t.W, t.H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).clip(0, 1)


def label(im, text):
    small = cv2.resize(t.over(t.flat("#FFFFFF"), im)[..., :3], (640, 360), interpolation=cv2.INTER_AREA)
    out = np.round(small[..., ::-1] * 255).astype(np.uint8).copy()
    cv2.putText(out, text, (14, 344), cv2.FONT_HERSHEY_SIMPLEX, .75, (120, 60, 60), 2, cv2.LINE_AA)
    return out


def sheet(cells, path, wide=4):
    cells = cells + [np.full_like(cells[0], 255)] * (-len(cells) % wide)
    cv2.imwrite(path, np.vstack([np.hstack(cells[k:k + wide]) for k in range(0, len(cells), wide)]))
    print(path)


def title(text):
    a = cv2.putText(np.zeros((t.H, t.W), np.uint8), text, (60, 1030), cv2.FONT_HERSHEY_SIMPLEX, 2, 255, 5, cv2.LINE_AA)[..., None] / 255
    return np.dstack([a * .3, a * .3, a * .5, a]).astype(np.float32)


def moves(r):
    """name -> what move() gets at frame f (every part is 36 frames long)."""
    return [("land from above", lambda f: act.land(r, f // 2)), ("land from below", lambda f: act.land(r, f // 2, dy=-1)),
            ("nod", lambda f: act.nod(r, f // 2 - 3)), ("shake_head", lambda f: act.shake_head(r, f // 2 - 3)),
            ("out of breath", lambda f: act.breathe(r, f, 3.5, 18)), ("tremble", lambda f: act.tremble(r, f)),
            ("sink", lambda f: act.sink(r, t.ease(f / 14))), ("shrug", lambda f: act.shrug(r, t.ease(f / 8) - t.ease((f - 20) / 8)))]


def main(path, key=None):
    drawn = t.load(path, key=key)
    a, b = act.rig(drawn).eyes
    skin = "#%02X%02X%02X" % tuple(int(round(float(c) * 255)) for c in drawn[int((a[1] + b[1]) / 2), int((a[0] + b[0]) / 2), :3])
    print("skin colour for talk, blink, mood and feel:", skin)
    size, foot = .72, (t.W / 2, t.H)                                  # smaller, so that effects over the head fit in
    small = lambda q: t.affine(t.over(t.flat("#FFFFFF"), q), sx=size, at=foot)
    on_white = lambda q: t.over(t.flat("#FFFFFF"), small(q))
    im, r = on_white(drawn), act.rig(on_white(drawn))
    x, y, g = *r.head, r.gap
    Path("out").mkdir(exist_ok=True)
    face = lambda n: on_white(act.mood(path, n, skin=skin, key=key))
    faces = [(n, face(n)) for n in act.FACES]
    sheet([label(close(im, r), "as drawn")] + [label(close(p, r), n) for n, p in faces], "out/faces.png", 3)
    fear, top = face("shock"), (x, y - 1.9 * g)
    shown = [("marks", fx.marks(fear, *top, 1.0 * g, 1, width=.1 * g)), ("sweat", fx.sweat(im, *top, 1, .12 * g)),
             ("sweat_bead", fx.sweat_bead(im, x + .86 * g, y - .3 * g, 6, .16 * g, .8 * g)), ("tears", fx.tears(face("sad"), r.eyes, 14, .13 * g, 1.3 * g)),
             ("steam", fx.steam(face("angry"), x + 1.7 * g, y + .1 * g, 3, .3 * g)), ("speed_lines", fx.speed_lines(im, x - 5 * g, y - g, 2.6 * g, 3 * g, 1)),
             ("puff", fx.puff(im, x, y + 3 * g, 2, .6 * g)), ("chips", fx.chips(im, x, y - 2 * g, 4, size=.14 * g))]
    sheet([label(close(p, r), n) for n, p in shown], "out/effects.png")
    im = close(im, r)
    r = act.rig(im)
    parts = moves(r)
    names = {n: title(n) for n, _ in parts}

    def film(f):
        name, m = parts[f // 36]
        return t.over(act.move(im, *[m(f % 36)]), names[name])
    t.render(film, 36 * len(parts), "out/moves.mp4")
    print("out/moves.mp4")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(*sys.argv[1:])
