"""motion.py: does the clip move like a body, or is it a slide show, or too jumpy? Measures every shot.
    python SKILL/scripts/motion.py out/clip.mp4 40,117      (40,117 = first frames of shot 2 and 3. Without them the cuts are guessed)
new/s   = new pictures per second (12 = something new every 2 frames)
drawn   = share of those that are a REAL change of the drawing: a slide, a zoom or a shake of the same picture does not count
poses   = clearly different poses in the shot
longest = longest time in which nothing at all moves
pops    = a held pose is replaced by another held pose in ONE frame: the drawings between them are missing (a hit may do that, a body may not)
jerks   = the whole picture (camera, background) jumps far from one picture to the next: pan slower, and on every frame
Our four clips: new/s 10 to 16, drawn 83 to 97%, poses 2.5 to 7 per second, longest 0.3 to 0.5 s. The goals are a little lower.
One shot may be calm on purpose. The whole clip may not.
A shot where the camera follows a small figure reads low in "drawn": judge that shot by its contact sheet."""
import subprocess
import sys
import cv2
import numpy as np

W, H, FPS = 480, 270, 24
MOVED, CUT, POSE = .0012, .20, .045          # share of the picture that changed: anything, a new shot, a new pose
GOAL = {"new/s": 8.0, "drawn": .65, "poses/s": 2.0, "longest": .7}
POP, ALONE, NEAR, JERK = .07, .55, 4, 65          # size of the change, biggest neighbour allowed (share of it), frames looked at on both sides, pixels at 1920 wide


def frames(path):
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"fps={FPS},scale={W}:{H}:flags=area", "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode:
        sys.exit(p.stderr.decode(errors="replace").strip() or f"cannot read {path}")
    return np.frombuffer(p.stdout, np.uint8).reshape(-1, H, W)


def changed(a, b):
    """Share of the picture that is clearly different."""
    return float((cv2.absdiff(a, b) > 24).mean())


def only_camera(a, b):
    """True when b is only `a` moved, zoomed or turned."""
    pts = cv2.goodFeaturesToTrack(a, 200, .01, 6)
    if pts is None or len(pts) < 8:
        return False
    to, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None)
    good = ok.ravel() == 1
    if good.sum() < 8:
        return False
    m, _ = cv2.estimateAffinePartial2D(pts[good], to[good], ransacReprojThreshold=.7)
    if m is None:
        return False
    back = cv2.warpAffine(a, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    rest = lambda p, q: float(cv2.absdiff(cv2.GaussianBlur(p, (0, 0), 1)[8:-8, 8:-8], cv2.GaussianBlur(q, (0, 0), 1)[8:-8, 8:-8]).mean())
    return rest(back, b) < .45 * rest(a, b)


def camera_step(a, b):
    """How the background moved from a to b: (matrix, pixels at 1920 wide), or (None, 0)."""
    pts = cv2.goodFeaturesToTrack(a, 200, .01, 6)
    if pts is None or len(pts) < 8:
        return None, 0
    to, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, winSize=(41, 41), maxLevel=4)
    good = ok.ravel() == 1
    if good.sum() < 8:
        return None, 0
    m, fits = cv2.estimateAffinePartial2D(pts[good], to[good], ransacReprojThreshold=1.5)
    if m is None or fits.mean() < .4:
        return None, 0
    mid = np.array([W / 2, H / 2, 1.0])
    return m, float(np.hypot(*(m @ mid - mid[:2]))) * 1920 / W


def rough(v, a, b):
    """Frames of the shot a..b with a pop, and with a jerk."""
    size, jerks = {}, []
    for k in range(a + 1, b):
        p, q = v[k - 1], v[k]
        size[k] = changed(p, q)
        if size[k] < .02:
            continue
        m, step = camera_step(p, q)
        if m is None:
            continue
        rest = changed(cv2.warpAffine(p, m, (W, H), borderMode=cv2.BORDER_REPLICATE)[6:-6, 6:-6], q[6:-6, 6:-6])
        if rest < .75 * size[k]:                    # only then it was the camera, and not a big move of the figure
            size[k] = rest
            jerks += [k] if step > JERK else []
    around = lambda k: max(size.get(j, 0) for j in range(k - NEAR, k + NEAR + 1) if j != k)
    pops = [k for k in size if size[k] > POP and around(k) < ALONE * size[k]]
    return pops, jerks


def shots(v, cuts=()):
    """Cuts as given, or guessed: a cut changes much more than the frames around it."""
    c = [0.0] + [changed(a, b) for a, b in zip(v, v[1:])]
    alone = lambda k: c[k] > 1.6 * max([c[j] for j in range(max(k - 4, 1), min(k + 5, len(v))) if j != k] or [0])
    found = cuts or [k for k in range(1, len(v)) if c[k] > CUT and alone(k) and np.corrcoef(v[k - 1].ravel(), v[k].ravel())[0, 1] < .72]
    edges = [0, *sorted(k for k in found if 0 < k < len(v)), len(v)]
    return list(zip(edges, edges[1:]))


def measure(v):
    new = [k for k in range(1, len(v)) if changed(v[k - 1], v[k]) > MOVED]
    slow = lambda k: k >= 6 and changed(v[k - 1], v[k]) < .02 and only_camera(v[k - 6], v[k])          # a zoom too slow to see from one frame to the next
    drawn = [k for k in new if not only_camera(v[k - 1], v[k]) and not slow(k)]
    keys = [v[0]]
    for k in drawn:
        if all(changed(q, v[k]) > POSE for q in keys[-6:]):
            keys.append(v[k])
    marks = [0] + new + [len(v)]
    sec = len(v) / FPS
    return {"sec": sec, "new/s": len(new) / sec, "drawn": len(drawn) / max(len(new), 1), "poses": len(keys), "poses/s": len(keys) / sec, "longest": max(np.diff(marks)) / FPS}


def main(path, cuts=()):
    v = frames(path)
    if len(v) < 12:
        sys.exit("the clip is too short to measure, or its picture is broken")
    print(f"{'shot':>4} {'from':>6} {'sec':>5} {'new/s':>6} {'drawn':>6} {'poses':>6} {'longest':>8}")
    rows, pops, jerks = [], [], []
    for n, (a, b) in enumerate(shots(v, cuts), 1):
        m = measure(v[a:b])
        rows.append(m)
        one, two = rough(v, a, b)
        pops, jerks = pops + one, jerks + two
        print(f"{n:>4} {a / FPS:>6.1f} {m['sec']:>5.1f} {m['new/s']:>6.1f} {m['drawn']:>6.0%} {m['poses']:>6} {m['longest']:>7.1f}s")
    total = sum(m["sec"] for m in rows)
    mean = lambda k: sum(m[k] * m["sec"] for m in rows) / total
    all_ = {"new/s": mean("new/s"), "drawn": mean("drawn"), "poses/s": sum(m["poses"] for m in rows) / total, "longest": max(m["longest"] for m in rows)}
    print("\nwhole clip")
    bad = 0
    for k, goal in GOAL.items():
        ok = all_[k] <= goal if k == "longest" else all_[k] >= goal
        bad += not ok
        print(f"{'ok  ' if ok else 'WEAK'} {k:<8} {all_[k]:.2f}  (goal {'under' if k == 'longest' else 'over'} {goal})")
    print(f"{'JUMPY' if len(pops) > 1 else 'ok  '} pops     {len(pops)}  at frames {pops}  (goal at most 1, a hit)")
    print(f"{'JUMPY' if len(jerks) > 2 else 'ok  '} jerks    {len(jerks)}  at frames {jerks}  (goal at most 2)")
    if bad:
        print("\nWEAK is no style question: draw more in-betweens for the big changes, and give every held pose act.land, a blink, a breath or a late part.")
    if len(pops) > 1 or len(jerks) > 2:
        bad += 1
        print("\nJUMPY: draw what is missing between the two poses, and give the action more time. Move camera and background a little on EVERY frame.")
    print("\nOnly the clear jumps are found here. Look at all frames too (scripts/frames.py): could a body get from each picture to the next in 1/24 second?")
    return bad


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    sys.exit(1 if main(sys.argv[1], [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) == 3 else ()) else 0)
