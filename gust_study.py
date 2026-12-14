"""Gust duration, stiffness taper, and peak-response resolution studies."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import cho_solve_banded

from solver import march
from wing import Wing, gust_shape


CELLS = 120
DT = 0.0005
TAPERS = np.round(np.linspace(0.2, 1.0, 17), 2)
DURATIONS = np.unique(np.r_[np.geomspace(0.03, 0.80, 65), np.linspace(0.075, 0.18, 43)])
RESOLUTION_TAPERS = [0.20, 0.55, 1.00]
RESOLUTION_DURATIONS = [0.03, 0.075, 0.10, 0.13, 0.80]


@dataclass
class GustResponse:
    times: np.ndarray
    tip: np.ndarray | None
    root: np.ndarray | None
    peak_tip: np.ndarray
    peak_root: np.ndarray
    when_tip: np.ndarray
    when_root: np.ndarray
    static_tip: float
    static_root: float
    period: float
    tail_fraction: float
    peak_first_tip: np.ndarray | None
    peak_first_root: np.ndarray | None


def simulate(wing, taper, durations, cells, dt, *, first_mode=False, feedback=1.0, keep_history=False):
    """Advance one column per gust duration with a shared factorization."""
    durations = np.asarray(durations)
    grid = wing.grid(cells, taper, feedback)
    end = durations.max() + 11 / wing.damping
    steps = int(np.ceil(end / dt))
    times = dt * np.arange(steps + 1)
    pulse = gust_shape(times, durations)
    nodal_load = grid.width * wing.peak_load(grid.x)
    start = np.zeros((cells, durations.size))
    tip = np.empty_like(pulse)
    root = np.empty_like(pulse)
    omega, mode = grid.first_mode()
    modal_tip = np.empty_like(pulse) if first_mode else None
    modal_root = np.empty_like(pulse) if first_mode else None

    if first_mode:
        projection = grid.mass * mode
        first_tip = mode[-1]
        first_root = grid.root_torque(mode)

    def observe(step, angle, velocity):
        tip[step] = angle[-1]
        root[step] = grid.root_torque(angle)
        if first_mode:
            coordinate = np.einsum("i,ij->j", projection, angle)
            modal_tip[step] = first_tip * coordinate
            modal_root[step] = first_root * coordinate

    def force(step):
        return nodal_load[:, None] * pulse[step]

    angle, velocity = march(grid, dt, steps, force, start, start, observe)
    tip_index = np.argmax(np.abs(tip), axis=0)
    root_index = np.argmax(np.abs(root), axis=0)
    column = np.arange(durations.size)
    peak_tip = np.abs(tip[tip_index, column])
    peak_root = np.abs(root[root_index, column])

    # The first RHS yields the unit-envelope static solution. The latter two
    # measure the compliance of the tip angle and root torque functionals.
    tip_functional = np.zeros(cells)
    tip_functional[-1] = 1
    root_functional = np.zeros(cells)
    root_functional[:2] = grid.root_rigidity * np.array([4, -1]) / (2 * grid.dx)
    rhs = np.column_stack((nodal_load, tip_functional, root_functional))
    solutions = cho_solve_banded((grid.factor(0, 1), True), rhs)
    static_angle = solutions[:, 0]
    compliance_tip = tip_functional @ solutions[:, 1]
    compliance_root = root_functional @ solutions[:, 2]
    energy_end = grid.energy(angle, velocity)
    tail_tip = np.sqrt(2 * energy_end * compliance_tip) / peak_tip
    tail_root = np.sqrt(2 * energy_end * compliance_root) / peak_root

    return GustResponse(
        times, tip if keep_history else None, root if keep_history else None,
        peak_tip, peak_root, times[tip_index], times[root_index],
        static_angle[-1], grid.root_torque(static_angle), 2 * np.pi / omega,
        max(tail_tip.max(), tail_root.max()),
        np.max(np.abs(modal_tip), axis=0) if first_mode else None,
        np.max(np.abs(modal_root), axis=0) if first_mode else None,
    )


def resolution_study(wing):
    """Compare peak quantities across a 15-case envelope of the design domain."""
    setups = [(30, DT), (60, DT), (CELLS, DT), (240, DT),
              (CELLS, 0.002), (CELLS, 0.001), (CELLS, 0.00025)]
    rows = []
    for taper in RESOLUTION_TAPERS:
        reference = simulate(wing, taper, RESOLUTION_DURATIONS, 480, 0.000125)
        for cells, dt in setups:
            result = simulate(wing, taper, RESOLUTION_DURATIONS, cells, dt)
            tip_error = np.abs(result.peak_tip / reference.peak_tip - 1)
            root_error = np.abs(result.peak_root / reference.peak_root - 1)
            rows.extend(zip(
                [taper] * len(tip_error), RESOLUTION_DURATIONS,
                [cells] * len(tip_error), [dt] * len(tip_error), tip_error, root_error,
            ))
    return np.array(rows)


def design_sweep(wing, tapers=TAPERS, durations=DURATIONS, cells=CELLS, dt=DT):
    return [
        simulate(wing, taper, durations, cells, dt, first_mode=True)
        for taper in tapers
    ]


def sensitivity_sweep(wing, tapers):
    cases = [(1.5, 1.0), (3.0, 1.0), (6.0, 1.0), (3.0, 0.0)]
    rows = []
    for damping, feedback in cases:
        current = replace(wing, damping=damping)
        for taper in tapers:
            gust = simulate(current, taper, DURATIONS, CELLS, DT, feedback=feedback)
            rows.append((damping, feedback, taper, np.degrees(gust.peak_tip.max()),
                         gust.peak_root.max(), DURATIONS[np.argmax(gust.peak_tip)],
                         DURATIONS[np.argmax(gust.peak_root)], gust.tail_fraction))
    return np.array(rows)


if __name__ == "__main__":
    tapers = np.linspace(0.2, 1, 9)
    durations = np.geomspace(0.03, 0.8, 45)
    for taper, response in zip(tapers, design_sweep(Wing(), tapers, durations, 60, 0.001)):
        j = response.peak_tip.argmax()
        k = response.peak_root.argmax()
        print(f"{taper:4.2f}: period {response.period:.4f} s, "
              f"tip {np.degrees(response.peak_tip[j]):.4f} deg at {durations[j]:.4f} s, "
              f"root {response.peak_root[k]:.4f} N m at {durations[k]:.4f} s, "
              f"static {np.degrees(response.static_tip):.4f} deg and {response.static_root:.4f} N m, "
              f"late bound {response.tail_fraction:.3f}", flush=True)
