"""Independent manufactured and eigenmode tests of the solver."""

import numpy as np
from scipy.linalg import cho_solve_banded
from numpy.polynomial.legendre import leggauss

from solver import make_grid, march
from wing import Wing


def manufactured_run(wing, cells, dt, end=0.20):
    """Check all continuous coefficients and the mixed boundary conditions."""
    taper = 0.35
    grid = wing.grid(cells, taper)
    xi = grid.x / wing.length
    shape = xi + xi**2 - xi**3
    shape_x = (1 + 2 * xi - 3 * xi**2) / wing.length
    shape_xx = (2 - 6 * xi) / wing.length**2
    rigidity_x = -2 * wing.mean_rigidity * (1 - taper) / ((1 + taper) * wing.length)
    flux_div = rigidity_x * shape_x + wing.rigidity(grid.x, taper) * shape_xx
    aero = wing.aero_stiffness(grid.x)

    def amplitude(t):
        value = 0.02 * (1 + 0.4 * np.cos(11 * t) + 0.2 * np.sin(17 * t))
        derivative = 0.02 * (-4.4 * np.sin(11 * t) + 3.4 * np.cos(17 * t))
        second = 0.02 * (-48.4 * np.cos(11 * t) - 57.8 * np.sin(17 * t))
        return value, derivative, second

    def force(step):
        a, da, dda = amplitude(step * dt)
        per_span = wing.inertia(grid.x) * shape * (dda + wing.damping * da)
        per_span -= (flux_div + aero * shape) * a
        return (grid.width * per_span)[:, None]

    initial, initial_velocity, _ = amplitude(0)
    exact, exact_velocity, _ = amplitude(end)
    angle, velocity = march(
        grid, dt, round(end / dt), force,
        (initial * shape)[:, None], (initial_velocity * shape)[:, None],
    )
    norm = lambda field: np.sqrt(np.sum(grid.width * field**2))
    angle_error = norm(angle[:, 0] - exact * shape) / norm(exact * shape)
    velocity_error = norm(velocity[:, 0] - exact_velocity * shape) / norm(exact_velocity * shape)
    torque_exact = wing.rigidity(0, taper) * exact / wing.length
    torque_error = abs(grid.root_torque(angle)[0] / torque_exact - 1)
    return angle_error, velocity_error, torque_error


def time_refinement(wing):
    """Use the exact undamped semidiscrete sine mode to eliminate spatial error."""
    inertia = wing.inertia_root
    rigidity = wing.mean_rigidity
    grid = make_grid(wing.length, 80, lambda x: inertia, lambda x: rigidity, lambda x: 0, 0)
    end = 0.24
    wavenumber = np.pi / (2 * wing.length)
    mode = np.sin(wavenumber * grid.x)[:, None]
    omega_h = 2 / grid.dx * np.sqrt(rigidity / inertia) * np.sin(wavenumber * grid.dx / 2)
    zero = np.zeros_like(mode)
    angle_exact = np.cos(omega_h * end) * mode
    velocity_exact = -omega_h * np.sin(omega_h * end) * mode
    scale = np.dot(grid.mass, mode[:, 0]**2)
    rows = []
    for steps in (20, 40, 80, 160, 320):
        dt = end / steps
        initial_energy = grid.energy(mode, zero)[0]
        energy_drift = 0.0

        def observe(step, angle, velocity):
            nonlocal energy_drift
            energy_drift = max(energy_drift, abs(grid.energy(angle, velocity)[0] / initial_energy - 1))

        angle, velocity = march(grid, dt, steps, lambda _: zero, mode, zero, observe)
        mismatch = (angle - angle_exact)**2 + ((velocity - velocity_exact) / omega_h)**2
        error = np.sqrt(np.dot(grid.mass, mismatch[:, 0]) / scale)
        rows.append((dt, error, energy_drift))
    return np.array(rows)


def static_check(wing, cells=120):
    """Verify torque and twist under a steady distributed load, with feedback off."""
    taper = 0.35
    grid = wing.grid(cells, taper, feedback=0)
    load = grid.width * wing.peak_load(grid.x)
    angle = cho_solve_banded((grid.factor(0, 1), True), load)
    # Exact integral of the square of the linearly tapered chord from x to L.
    chord_slope = (wing.chord_tip - wing.chord_root) / wing.length
    load_scale = wing.peak_load(0) / wing.chord_root**2

    def torque(x):
        remaining = wing.length - x
        chord = wing.chord_root + chord_slope * x
        chord_integral = chord**2 * remaining + chord * chord_slope * remaining**2
        chord_integral += chord_slope**2 * remaining**3 / 3
        return load_scale * chord_integral

    points, weights = leggauss(32)
    x = (points + 1) * wing.length / 2
    tip_exact = np.dot(weights, torque(x) / wing.rigidity(x, taper)) * wing.length / 2
    return (
        torque(0), grid.root_torque(angle), tip_exact, angle[-1],
    )


def run_verification(wing):
    dt_space = 0.000025
    space = np.array([
        (cells, wing.length / cells, *manufactured_run(wing, cells, dt_space))
        for cells in (12, 24, 48, 96, 192)
    ])
    fine_time = manufactured_run(wing, int(space[-1, 0]), dt_space / 2)[0]
    contamination = abs(fine_time / space[-1, 2] - 1)
    time = time_refinement(wing)
    static = static_check(wing)
    return space, time, contamination, static


if __name__ == "__main__":
    np.set_printoptions(precision=8)
    for result in run_verification(Wing()):
        print(result)
