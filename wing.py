"""Dimensional inputs and the one-minus-cosine gust for the reference wing."""

from dataclasses import dataclass

import numpy as np

from solver import make_grid


@dataclass(frozen=True)
class Wing:
    length: float = 3.0          # m
    chord_root: float = 0.65     # m
    chord_tip: float = 0.38      # m
    inertia_root: float = 0.42   # kg m, per unit span
    inertia_tip: float = 0.16    # kg m, per unit span
    mean_rigidity: float = 3600  # N m^2
    density: float = 1.225       # kg/m^3
    speed: float = 35.0          # m/s
    lift_slope: float = 5.5      # per radian
    arm_ratio: float = 0.15
    gust_speed: float = 3.5      # m/s
    damping: float = 3.0         # 1/s

    def inertia(self, x):
        return self.inertia_root + (self.inertia_tip - self.inertia_root) * x / self.length

    def rigidity(self, x, taper):
        return 2 * self.mean_rigidity / (1 + taper) * (1 - (1 - taper) * x / self.length)

    def aero_stiffness(self, x):
        chord = self.chord_root + (self.chord_tip - self.chord_root) * x / self.length
        dynamic_pressure = self.density * self.speed**2 / 2
        return dynamic_pressure * self.lift_slope * self.arm_ratio * chord**2

    def peak_load(self, x):
        return self.aero_stiffness(x) * self.gust_speed / self.speed

    def grid(self, cells, taper, feedback=1.0):
        return make_grid(
            self.length, cells, self.inertia, lambda x: self.rigidity(x, taper),
            lambda x: feedback * self.aero_stiffness(x), self.damping,
        )


def gust_shape(times, durations):
    """Return an array with one time row and one duration column per input."""
    phase = np.asarray(times)[:, None] / np.asarray(durations)[None, :]
    return np.where((0 <= phase) & (phase <= 1), np.sin(np.pi * phase)**2, 0.0)
