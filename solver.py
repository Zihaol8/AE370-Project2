"""Centered finite differences and a trapezoidal time marcher for wing torsion."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded, eigh_tridiagonal


@dataclass(frozen=True)
class Grid:
    x: np.ndarray
    dx: float
    width: np.ndarray
    mass: np.ndarray
    diagonal: np.ndarray
    off_diagonal: np.ndarray
    damping: float
    root_rigidity: float

    def stiffness(self, state):
        """Apply the symmetric effective stiffness to one or more columns."""
        product = self.diagonal[:, None] * state
        edge = self.off_diagonal[:, None]
        product[:-1] += edge * state[1:]
        product[1:] += edge * state[:-1]
        return product

    def factor(self, mass_scale, stiffness_scale):
        """Cholesky factor of a symmetric tridiagonal matrix in band storage."""
        bands = np.zeros((2, self.x.size))
        bands[0] = mass_scale * self.mass + stiffness_scale * self.diagonal
        bands[1, :-1] = stiffness_scale * self.off_diagonal
        return cholesky_banded(bands, lower=True, check_finite=False)

    def root_torque(self, angle):
        """Positive internal torque at the clamp, in N m."""
        return self.root_rigidity * (4 * angle[0] - angle[1]) / (2 * self.dx)

    def energy(self, angle, velocity):
        kinetic = np.sum(self.mass[:, None] * velocity**2, axis=0)
        potential = np.sum(angle * self.stiffness(angle), axis=0)
        return (kinetic + potential) / 2

    def first_mode(self):
        """Undamped frequency in rad/s and mass-normalized eigenvector."""
        diagonal = self.diagonal / self.mass
        off_diagonal = self.off_diagonal / np.sqrt(self.mass[1:] * self.mass[:-1])
        eigenvalue, scaled_mode = eigh_tridiagonal(
            diagonal, off_diagonal, select="i", select_range=(0, 0)
        )
        mode = scaled_mode[:, 0] / np.sqrt(self.mass)
        return np.sqrt(eigenvalue[0]), np.copysign(1.0, mode[-1]) * mode


def make_grid(length, cells, inertia, rigidity, aero_stiffness, damping):
    """Assemble unknowns at x_j, j=1,...,N, with a half cell at the free tip."""
    if cells < 2 or length <= 0 or damping < 0:
        raise ValueError("Require at least two cells, a positive span and nonnegative damping.")
    dx = length / cells
    x = dx * np.arange(1, cells + 1)
    width = np.full(cells, dx)
    width[-1] /= 2
    mass = width * inertia(x)
    edge_stiffness = np.broadcast_to(rigidity(x - dx / 2), x.shape) / dx
    diagonal = edge_stiffness.copy()
    diagonal[:-1] += edge_stiffness[1:]
    diagonal -= width * aero_stiffness(x)
    return Grid(x, dx, width, mass, diagonal, -edge_stiffness[1:], damping, rigidity(0.0))


def march(grid, dt, steps, force, angle_initial, velocity_initial, observe=None):
    """Advance with implicit trapezoid, using force(n) at t_n = n*dt.

    State arrays have one row per free node and one column per load history.
    The optional observer receives each state, including the initial state.
    """
    mass = grid.mass[:, None]
    half_dt = dt / 2
    factor = grid.factor(1 + half_dt * grid.damping, half_dt**2)
    angle = angle_initial.copy()
    velocity = velocity_initial.copy()
    load = force(0)
    if observe is not None:
        observe(0, angle, velocity)
    for step in range(1, steps + 1):
        next_load = force(step)
        average_load = (load + next_load) / 2
        rhs = mass * velocity + half_dt * (average_load - grid.stiffness(angle))
        velocity_mid = cho_solve_banded((factor, True), rhs, check_finite=False)
        angle += dt * velocity_mid
        velocity = 2 * velocity_mid - velocity
        if observe is not None:
            observe(step, angle, velocity)
        load = next_load
    return angle, velocity
