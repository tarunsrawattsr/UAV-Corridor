"""Algorithm 3: two-stage alternating optimization framework.

Iteratively alternates between
  Stage 1 - Algorithm 1 (per-cell vertical tilt optimization), and
  Stage 2 - Algorithm 2 (per-cell PRB allocation),
while refreshing user-cell associations (best average RSS) and UAV claims
c_a <- n_a^min(theta) after every tilt update, until the three convergence
criteria (tilt change, association change, PRB change) are met.
"""
import copy
from typing import TYPE_CHECKING, Dict, List, Tuple
import numpy as np
from config import EPS1, EPS2, EPS3, R_MAX
from algo.gradient_ascent import gradientascent
from algo.prb_allocation import prballocation
from func.helper import set_claims

if TYPE_CHECKING:
    from classes.bs import BaseStation
    from classes.network import Model
    from func.model import UMacro


def _switches(old: Dict[int, set], new: Dict[int, set]) -> int:
    total = 0
    for bid in set(old) | set(new):
        total += len(old.get(bid, set()) ^ new.get(bid, set()))
    return total


def _prb_state(umac: "UMacro") -> Dict[int, float]:
    return {id(u): u.prb for bs in umac.basestations for u in bs.userassociated}


def _assoc_state(umac: "UMacro") -> Dict[int, set]:
    return {bs.ID: {id(u) for u in bs.userassociated}
            for bs in umac.basestations}


def two_stage_alternating_optimization(
    umac: "UMacro",
    network: "Model",
    eps1: float = EPS1,
    eps2: int = EPS2,
    eps3: float = EPS3,
    R_max: int = R_MAX,
) -> Tuple[Dict[int, float], Dict[int, int], dict]:
    """Run Algorithm 3 and return (optimal tilts, optimal PRBs, history)."""
    basestations = umac.basestations

    # Channel snapshot (reuse the caller's draw if present) + random initial
    # partition (reference Algorithm 1: "each q in Q assigned to a random
    # base station"); from the first outer iteration on, association follows
    # the best average RSS (Eq. 9).
    if not umac.users or any(u._channel is None for u in umac.users):
        umac.refresh_channels()
    umac.associate_random()
    umac.compute_all_sinr()
    set_claims(umac=umac, model=network)
    for bs in basestations:
        prballocation(bs=bs, model=umac, network=network)

    old_theta = {bs.ID: bs.theta for bs in basestations}
    old_assoc = _assoc_state(umac)
    old_prbs = _prb_state(umac)

    history = {
        "theta": {bs.ID: [np.rad2deg(bs.theta)] for bs in basestations},
        "assoc_switches": [], "delta_theta": [], "delta_prb": [],
        "gue_sum_log_rate": [], "uav_min_rate": [], "deficit_cells": [],
    }

    for r in range(R_max):
        # -------------------------------------------------- Stage 1
        for bs in basestations:
            gradientascent(bs=bs, model=umac, network=network)

        # --------------------------------- Refresh association + claims
        # Association follows the tilt-dependent RSS (paper Sec. II.B)
        umac.associate_all()
        umac.compute_all_sinr()
        # c_a^(r+1) <- n_a^min(theta^(r+1)); GUE claims follow Eq. (15)/(14)
        set_claims(umac=umac, model=network)

        # -------------------------------------------------- Stage 2
        for bs in basestations:
            prballocation(bs=bs, model=umac, network=network)

        # -------------------------------------------------- Convergence
        new_theta = {bs.ID: bs.theta for bs in basestations}
        new_assoc = _assoc_state(umac)
        new_prbs = _prb_state(umac)

        delta_theta = max(abs(new_theta[b] - old_theta[b]) for b in new_theta)
        assoc_diff = _switches(old_assoc, new_assoc)
        all_ids = set(new_prbs) | set(old_prbs)
        delta_prb = max(abs(new_prbs.get(i, 0.0) - old_prbs.get(i, 0.0))
                        for i in all_ids)

        # Objective / performance trackers
        gue_rates, uav_rates = [], []
        deficit = 0
        for bs in basestations:
            demand = network.prbdemand(bs)
            if demand > umac.prbcount:
                deficit += 1
            for u in bs.userassociated:
                rate = u.prb * umac.prb_bandwidth * network.spectralefficiency(bs, u)
                if u.usertype == "GroundUser":
                    gue_rates.append(rate)
                else:
                    uav_rates.append(rate)
        history["theta"].update(
            {b: history["theta"][b] + [np.rad2deg(new_theta[b])] for b in new_theta})
        history["assoc_switches"].append(assoc_diff)
        history["delta_theta"].append(delta_theta)
        history["delta_prb"].append(delta_prb)
        history["gue_sum_log_rate"].append(
            float(np.sum(np.log(np.maximum(gue_rates, 1e-9)))))
        history["uav_min_rate"].append(
            float(min(uav_rates) if uav_rates else float("nan")))
        history["deficit_cells"].append(deficit)

        converged = (delta_theta <= eps1 and assoc_diff <= eps2
                     and delta_prb <= eps3)
        print(f"Outer iter {r}: dTheta={np.rad2deg(delta_theta):.3f} deg, "
              f"assoc switches={assoc_diff}, dPRB={delta_prb:.2f}, "
              f"UAV min rate={history['uav_min_rate'][-1]/1e6:.2f} Mbps, "
              f"deficit cells={deficit}")
        if converged:
            print(f"Algorithm 3 converged at outer iteration {r}.")
            break

        old_theta = copy.deepcopy(new_theta)
        old_assoc = copy.deepcopy(new_assoc)
        old_prbs = copy.deepcopy(new_prbs)

    optimal_theta = {bs.ID: bs.theta for bs in basestations}
    optimal_prbs = {id(u): int(u.prb) for bs in basestations for u in bs.userassociated}
    return optimal_theta, optimal_prbs, history
