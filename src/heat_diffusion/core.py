"""C dT/dt = div(k grad T), centred flux-form differences + forward Euler.

Square [0,1]^2 domain, node-centred mesh, zero Dirichlet temperature boundaries.
Arrays have one ghost row on each side of a locally owned interior-row stripe.
"""

from dataclasses import dataclass
import math
import time
import numpy as np


@dataclass
class Result:
    temperature: np.ndarray
    initial: np.ndarray
    dt: float
    steps: int
    compute_seconds: float
    setup_seconds: float


def local_fields(config, start=1, stop=None):
    """Own global rows [start,stop); include the two neighbouring ghost rows."""
    stop = config.n-1 if stop is None else stop
    if not 1 <= start < stop <= config.n-1:
        raise ValueError("invalid interior stripe")
    x = np.linspace(0, 1, config.n)[None, :]
    global_rows = np.arange(start-1, stop+1)
    y = (global_rows/(config.n-1))[:, None]
    k = config.conductivity * np.exp(config.contrast*np.sin(2*np.pi*x)*np.sin(2*np.pi*y))
    if config.initial == "sine":
        u = np.sin(np.pi*x)*np.sin(np.pi*y)
    else:
        u = np.exp(-((x-0.25)**2+(y-0.50)**2)/0.005)
    u[:, 0] = u[:, -1] = 0
    u[(global_rows == 0) | (global_rows == config.n-1), :] = 0
    return np.ascontiguousarray(u), np.ascontiguousarray(k)


def face_rates(config, k):
    """Four nonnegative neighbour weights k_face / (C*h^2)."""
    center = k[1:-1, 1:-1]
    neighbours = (k[1:-1, :-2], k[1:-1, 2:], k[:-2, 1:-1], k[2:, 1:-1])
    scale = (config.n-1)**2/config.capacity
    rates = tuple(np.ascontiguousarray(2*center*other/(center+other)*scale)
                  for other in neighbours)
    return rates


def time_plan(config, max_row_sum):
    # This makes every explicit-update coefficient nonnegative (monotonicity).
    stable_dt = config.cfl_safety / max_row_sum
    steps = max(1, math.ceil(config.final_time/stable_dt))
    return config.final_time/steps, steps


def update_interior(old, new, rates, dt):
    left, right, down, up = rates
    center = old[1:-1, 1:-1]
    new[1:-1, 1:-1] = center + dt*(
        left*(old[1:-1, :-2]-center) + right*(old[1:-1, 2:]-center)
        + down*(old[:-2, 1:-1]-center) + up*(old[2:, 1:-1]-center))


def solve_serial(config):
    setup_start = time.perf_counter()
    old, k = local_fields(config)
    initial = old.copy()
    new = np.zeros_like(old)
    rates = face_rates(config, k)
    dt, steps = time_plan(config, float(np.max(sum(rates))))
    setup_seconds = time.perf_counter()-setup_start
    start = time.perf_counter()
    for _ in range(steps):
        update_interior(old, new, rates, dt)
        old, new = new, old
    return Result(old, initial, dt, steps, time.perf_counter()-start, setup_seconds)


def exact_sine(config):
    if config.initial != "sine" or config.contrast != 0:
        return None
    initial, _ = local_fields(config)
    alpha = config.conductivity/config.capacity
    return initial*np.exp(-2*np.pi**2*alpha*config.final_time)


def diagnostics(config, result):
    h = 1/(config.n-1)
    u, initial = result.temperature, result.initial
    metrics = {
        "dt": result.dt, "steps": result.steps,
        "compute_seconds": result.compute_seconds, "setup_seconds": result.setup_seconds,
        "minimum_temperature": float(u.min()), "maximum_temperature": float(u.max()),
        "initial_heat": float(config.capacity*h*h*initial.sum()),
        "final_heat": float(config.capacity*h*h*u.sum()),
        "mlups": (config.n-2)**2*result.steps/max(result.compute_seconds, 1e-15)/1e6,
    }
    exact = exact_sine(config)
    if exact is not None:
        metrics["linf_error"] = float(np.max(np.abs(u-exact)))
        metrics["discrete_l2_error"] = float(h*np.linalg.norm(u-exact))
    return metrics
