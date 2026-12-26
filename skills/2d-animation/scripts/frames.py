"""frames.py VIDEO OUT.png [--from 0 --to 40 --cols 8 --width 460]   numbered contact sheet of every frame.
frames.py VIDEO OUT.png --only 12,40,88 --cols 2 --width 960           big stills of chosen frames."""
import argparse
import sys
from pathlib import Path
import cv2
import numpy as np

a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
a.add_argument("video")
a.add_argument("out")
a.add_argument("--from", dest="first", type=int, default=0)
a.add_argument("--to", type=int, default=39)
a.add_argument("--only")
a.add_argument("--cols", type=int, default=8)
a.add_argument("--width", type=int, default=460)
o = a.parse_args()
want = [int(x) for x in o.only.split(",")] if o.only else list(range(o.first, o.to + 1))
cap, tiles, n = cv2.VideoCapture(o.video), [], 0
while n <= max(want):
    ok, f = cap.read()
    if not ok:
        break
    if n in want:
        f = cv2.resize(f, (o.width, round(f.shape[0] * o.width / f.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.putText(f, str(n), (6, 26), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 80, 0), 2, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(f, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(128, 128, 128)))
    n += 1
if not tiles:
    sys.exit(f"no such frames in {o.video} (it has {n} frames)")
tiles += [np.full_like(tiles[0], 128)] * (-len(tiles) % o.cols)
Path(o.out).parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(o.out, np.vstack([np.hstack(tiles[i:i + o.cols]) for i in range(0, len(tiles), o.cols)]))
print(o.out)
