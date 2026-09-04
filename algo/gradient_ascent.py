"""Algorithm 1: projected gradient ascent for the vertical antenna tilt.

Maximizes Phi(theta) of Eq. (23):

    Phi = sum_{g in Eg} log( log2(1+gamma_g) )
        + kappa * sum_{a in A} log( log2(1+gamma_a) - tau_a )

with gradient Eq. (25).  Tilt convention: positive = up-tilt.
"""
from typing import TYPE_CHECKING
import numpy as np
from config import (
    LEARNING_RATE, LEARNING_RATE_DECAY, GRADIENT_STEP_MAX,
    GRADIENT_MAX_ITER, GRADIENT_TOL, BARRIER_STRENGTH,
    TILT_MIN, TILT_MAX, THETA_3DB, ANTENNA_PATTERN_CAP_DB,
)

if TYPE_CHECKING:
    from classes.bs import BaseStation
    from classes.network import Model
    from func.model import UMacro


def _vertical_gain_derivative(elev, theta, theta3db):
    """d A^V / d theta_b (dB/rad) for the serving link, Eq. (2).

    The derivative of the (un-capped) parabolic pattern is used even on the
    3GPP sidelobe plateau: this surrogate gradient lets a BS recover a user
    that is far outside the current beam, where the true (capped) pattern has
    zero gradient.  SINR evaluation still uses the capped pattern.
    """
    return 24.0 * (elev - theta) / theta3db ** 2


def gradientascent(
    bs: "BaseStation",
    model: "UMacro",
    network: "Model",
    learningrate: float = LEARNING_RATE,
    threshold: float = GRADIENT_TOL,
    max_iters: int = GRADIENT_MAX_ITER,
) -> dict:
    """Optimize bs.theta via projected gradient ascent (Algorithm 1).

    The gradient is evaluated at the current tilt and re-evaluated at every
    iteration (SINR is refreshed), and the result is projected onto
    [TILT_MIN, TILT_MAX].
    """
    users = bs.userassociated
    if not users:
        return {"theta": [], "grad": [], "obj": [], "iterations": 0}
    history = {"theta": [], "grad": [], "obj": []}
    eta = learningrate

    for it in range(max_iters):
        old_theta = bs.theta

        # Refresh the SINR assuming bs serves its current cell users
        # (the partition U_b is fixed during the inner loop)
        sinr = model.sinr_for_serving(users, bs)
        gamma = 10 ** (sinr / 10)
        elev = model.user_elevations(users, bs)

        grad = 0.0
        obj = 0.0
        for u, g_lin, e_u in zip(users, gamma, elev):
            dA = _vertical_gain_derivative(e_u, bs.theta, THETA_3DB)
            if u.usertype == "GroundUser":
                # Eq. (25), GUE term: 1 / (ln2 * log2(1+g) * (1+g))
                weight = 1.0 / (np.log1p(g_lin) * (1.0 + g_lin))
                obj += np.log(np.log2(1.0 + g_lin))
            else:
                tau = network.minimumspectralcorridor(bs, u)    # Eq. (22)
                # Smoothed log-barrier (equal to Eq. 23 for eta_a > tau;
                # the floor keeps the gradient finite while the constraint
                # is violated, preventing numeric blow-up/oscillation)
                margin = np.maximum(np.log2(1.0 + g_lin) - tau, 0.1)
                # Eq. (25), UAV barrier term
                weight = (BARRIER_STRENGTH
                          / (np.log(2.0) * margin * (1.0 + g_lin)))
                obj += BARRIER_STRENGTH * np.log(margin)
            if dA == 0.0:
                continue
            d_gamma = g_lin * (np.log(10.0) / 10.0) * dA        # d gamma/d theta_b
            grad += weight * d_gamma

        # Projected gradient step
        step = float(np.clip(eta * grad, -GRADIENT_STEP_MAX, GRADIENT_STEP_MAX))
        new_theta = float(np.clip(old_theta + step, TILT_MIN, TILT_MAX))
        bs.theta = new_theta
        history["theta"].append(np.rad2deg(new_theta))
        history["grad"].append(float(grad))
        history["obj"].append(float(obj))

        if abs(new_theta - old_theta) < threshold:
            break

        eta *= LEARNING_RATE_DECAY

    history["iterations"] = it + 1
    return history
