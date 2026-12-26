# toon.py in short

```python
import sys; sys.path.insert(0, "SKILL/scripts")   # real path here
import toon as t, sfx
```

A picture is a 1920x1080 float array, RGBA, 0..1, colour already multiplied by alpha. Never change one in place: `load` returns cached arrays. Paths are relative to the folder you run from.

| Function | Does |
|---|---|
| `load(path, key=None)` | drawing to 1920x1080, paper texture removed, flat colours. `key="#00FF00"` cuts out green. Crops to 16:9 from the middle |
| `t.PAL += ["#12AB34"]` | add your own flat colours, before the first `load` |
| `flat(col)`, `over(back, front)`, `tint(im, col, k)` | plain colour, put on top, night or gloom |
| `affine(im, dx, dy, rot, sx, sy, at=(x, y))` | move, turn, squash round a point |
| `bend(im, [(x, y, radius, dx, dy)])` | small local push for hair, hands, cloth. Under 40 px and under a third of the radius |
| `settle(i)` | overshoot number for drawing i after a landing: 1, less, back, 0 |
| `ease(x)`, `eout(x)` | smooth 0..1 |
| `talk(path, mouth, size, rot, dx, dy, chart="plain")` | takes the drawn mouth away and puts a lip-sync mouth there. `mouth="rest"` keeps the drawing |
| `find_eyes(im)`, `blink(im, eyes, half=True)` | blinks for plain oval eyes |
| `patch(im, x, y, rx, ry, col)`, `stroke(im, points, width)` | wipe a spot, draw a brush line |
| `put_mouth(im, name, x, y, size)` | mouth by hand, when the mouth is not found |
| `visemes(json, frames, start)` | mouth name per frame, voice starts at frame `start` |
| `camera(im, cx, cy, z)` | look at a point, zoom 1 or more |
| `render(shot, frames, out, audio)` | `shot(f)` returns the picture of frame f. `only=[12, 40]` writes PNGs instead |

**Pattern:** `drawing(f)` picks the drawing, `picture(...)` builds it and is cached with `lru_cache`, `shot(f)` puts it on the background. See `examples/one-shot/shot.py`.

**A figure walking over a set**

```python
legs = [f"art/s2_w{i}.png" for i in range(8)]
def shot(f):
    k = f // 2 * 2                                  # figure and set move together, on twos
    man = t.affine(t.load(legs[k // 2 % 8], key="#00FF00"), dx=-300 + 9 * k)
    return t.over(t.load("art/s2_set.png"), man)
```

**Tinted skin (night):** pass the exact skin colour: `talk(..., skin="#C9C8E4")`, `blink(..., skin=...)`.

**Several shots:** render each to its own file while you work. For the final clip use one function that calls the right shot, so that picture and sound are made once:

```python
CUTS = [(0, shot1), (72, shot2), (150, shot3)]
def film(f):
    start, s = [c for c in CUTS if c[0] <= f][-1]
    return s(f - start)
t.render(film, 240, "out/clip.mp4", "tmp/mix.wav")
```

`sfx.mix(out, seconds, voice=[(start, wav)], fx=[(start, sound)], bed=...)`. Sounds: `step thud bonk whoosh pop pluck beep noise sweep air`. For a new sound, combine `noise`, `sweep` and `env`; keep it short and soft.

When a shape is not found or looks wrong: look at the still at full size, then place it by hand with `patch`, `put_mouth` or `stroke`.
