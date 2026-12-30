"""gait.py: a heavy walk for a figure cut into parts (NIGHTFALL style). The feet stand still on the ground and the body travels over them.
The figure walks to the LEFT; mirror your drawing if it walks to the right. Lengths are pixels of the figure, y = 0 is the ground, up is negative."""
from dataclasses import dataclass

import numpy as np

from night import ease, keys, place, scale, shift, turn

LIFT_OFF, LAND = -52.0, 22.0          # degrees: heel up when the toe leaves the ground, toe up when the heel lands


@dataclass(frozen=True)
class Shoe:
    """Points on the drawing of the shoe, which looks to the left. size = shoe drawing -> figure."""
    heel: tuple
    ball: tuple
    ankle: tuple
    size: float = 1.0

    def matrix(self, x, y, angle):
        """Heel at (x, y). A foot that lifts its heel turns round the ball, a foot that lands turns round the heel."""
        return shift(x, y) @ scale(self.size) @ shift(-self.heel[0], -self.heel[1]) @ turn(angle, self.heel if angle >= 0 else self.ball)

    @property
    def length(self): return abs(self.heel[0] - self.ball[0]) * self.size


@dataclass(frozen=True)
class Walk:
    """stop = x of the front heel at the end, step = length of one step, seconds = time of one step, steps = landings (two before the shot starts).
    bone = thigh = shin. walking, standing = height of the hips. The last landing is at `end`; then the back foot comes up beside the front one."""
    shoe: Shoe
    stop: float
    step: float
    seconds: float = .70
    steps: int = 5
    bone: float = 206.0
    walking: float = 463.0
    standing: float = 505.0

    def __post_init__(self):
        if self.steps < 3 or min(self.step, self.seconds, self.bone) <= 0:
            raise ValueError("a walk needs 3 steps or more, and step, seconds and bone above 0")

    def landing(self, i): return (i - 1.5) * self.seconds, self.stop + self.step * (self.steps - 1 - i)

    @property
    def end(self): return self.landing(self.steps - 1)[0]

    @property
    def together(self): return self.end + .985 * self.seconds

    def stands(self, side):
        """When and where one foot (0 or 1) stands: (from, to, x of the heel)."""
        last, late = self.steps - 1, .186 * self.seconds
        out = [(self.landing(i)[0], self.landing(i + 1)[0] + late if i < last else np.inf, self.landing(i)[1])
               for i in range(self.steps) if i % 2 == side]
        return out if last % 2 == side else out + [(self.together, np.inf, self.stop + .16 * self.step)]

    def going(self, t):
        """1 while the figure walks, 0 when it stands."""
        return 1 - ease(t, self.end + .29 * self.seconds, self.end + .96 * self.seconds)

    def foot(self, t, side):
        """(x and y of the heel, angle, bend 0..1 of the toe part)."""
        rows = self.stands(side)
        for i, (a, b, x) in enumerate(rows):
            land = LAND * (.25 if a == self.together else 1)
            if a <= t <= b:
                up = 0 if np.isinf(b) else LIFT_OFF * ease(t, b - .49 * self.seconds, b) ** 1.5
                return x, 0.0, land * (1 - ease(t, a, a + .16 * self.seconds)) + up, .12
            if t < a and i:
                return self._swing(t, rows[i - 1][1], rows[i - 1][2], a, x, land)
        raise ValueError(f"no foot at {t} s: the shot starts at 0 s")

    def _swing(self, t, t0, x0, t1, x1, land):
        q = (t - t0) / (t1 - t0)
        e = (.45 * q * q * (3 - 2 * q) + .55 * q) ** .93
        k = .55 if t1 == self.together else 1
        up = keys(q, (0, 0), (.07, -9 * k), (.25, -26 * k), (.6, -40 * k), (.84, -42 * k), (1, 0)) * self.shoe.length / 149
        angle = keys(q, (0, LIFT_OFF), (.22, LIFT_OFF * 1.12), (.62, LIFT_OFF * .15), (.9, land * 1.05), (1, land))
        bend = .12 + .88 * ease(q, .02, .40)
        clear = max(0.0, np.sin(np.radians(-angle))) * .76 * self.shoe.length * bend      # the toe must not dip into the ground
        return x0 + (x1 - x0) * e, up - clear, angle, bend

    def phase(self, t): return 2 * np.pi * (t - self.landing(2)[0]) / self.seconds

    def hips(self, t):
        """(x, y): lowest just after the heel lands, highest when the legs pass."""
        go, ph, s = self.going(t), self.phase(t) - .63, self.seconds
        rows = [(self.landing(i)[0], self.landing(i)[1] + self.step * (.5 if i < self.steps - 1 else .47)) for i in range(self.steps)]
        rows += [(self.end + .53 * s, self.stop + .17 * self.step), (self.end + .96 * s, self.stop + .036 * self.step), (self.end + 1.24 * s, self.stop + .05 * self.step)]
        low = self.standing - 9 * np.exp(-((t - self.together - .06) / .10) ** 2)
        return keys(t, *rows) + 7 * np.sin(ph) * go, -((self.walking - 17 * np.cos(ph)) * go + low * (1 - go))

    def leg(self, t, side):
        """(hip, knee, ankle, shoe matrix of the heel part, shoe matrix of the toe part). The knee always bends forward."""
        x, y, angle, bend = self.foot(t, side)
        heel = self.shoe.matrix(x, y, angle)
        toe = heel @ turn(-angle * (1 - bend), self.shoe.ball) if angle < 0 else heel
        ankle, (hx, hy) = place(heel, self.shoe.ankle)[0], self.hips(t)
        hip = np.array([hx + (6 if side else -6), hy])
        d = ankle - hip
        D = np.hypot(*d) + 1e-6
        out = np.sqrt(max(0.0, self.bone ** 2 - (D / 2) ** 2) + 120)
        return hip, hip + d / 2 + np.array([-d[1], d[0]]) / D * out, ankle, heel, toe

    def swing(self, t):
        """-1..1 for the near arm: always against the near leg (side 1)."""
        return float(-np.cos(np.pi * (t - .06 - self.landing(2)[0]) / self.seconds)) * self.going(t)

    def opening(self, t):
        """0..1: how far the legs are apart. Use it a little late for a coat or skirt: opening(t - .05) in front, opening(t - .13) at the back."""
        return (.55 + .45 * np.cos(self.phase(t - .02))) * self.going(t)
