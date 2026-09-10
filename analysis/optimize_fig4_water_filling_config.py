"""Search bounded CDF parameters for the reduced serving-corridor experiment.

The search keeps the reference Algorithm 3 deployment and serving associations,
keeps each serving BS at its physical 275-PRB budget, and optimizes a balanced
objective: the geometric mean of the four mean throughputs (C1/C2 GUE and UAV
curves). It fixes eight GUEs per serving BS, seven UAVs in each corridor, and
the previously selected UAV caps of 25 PRBs in C1 and 20 PRBs in C2. It
searches independent GUE claims from 11 through 25 PRBs, then writes the best
pair.

The final CDF generator consumes the configuration written by this script.
"""
from __future__ import annotations

import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
ANALYSIS_DIR = os.path.dirname(os.path.abspath(__file__))
if ANALYSIS_DIR not in sys.path:
    sys.path.insert(0, ANALYSIS_DIR)

import numpy as np

from config import (
    GUE_SHADOW_STD,
    PRB_BANDWIDTH,
    PRB_COUNT,
    UAV_CORRIDOR_MIN_RATES,
    UAV_SHADOW_STD,
)
from fig4_gue_unsatisfied_height import make_reference_state

REFERENCE_C1_HEIGHT_M = 150.0
SEARCH_REALIZATIONS = 100
C1_UAV_COUNT = 7
C2_UAV_COUNT = 7
GUE_CLAIM_MIN = 11
GUE_CLAIM_MAX = 25
C1_UAV_CAP = 25
C2_UAV_CAP = 20
SEARCH_CANDIDATES = 225
SEED = 20260910
OUTPUT_JSON = os.path.join(
    ROOT, "results", "fig4_water_filling_reduced_gue_claims_cdf_optimization.json"
)


def fixed_budget_allocation(
    claims,
    is_uav,
    weights,
    available_prbs=PRB_COUNT,
    uav_max_prb=None,
):
    """Allocate one serving BS's fixed physical PRB budget.

    In the feasible regime, surplus PRBs are claim-ordered across all users.
    UAVs participate in that surplus distribution but are capped at their
    configured maximum allocation.
    """
    claims = np.maximum(np.asarray(claims, dtype=float), 0.0)
    is_uav = np.asarray(is_uav, dtype=bool)
    weights = np.asarray(weights, dtype=float)
    allocation = np.zeros(len(claims), dtype=float)
    available_prbs = float(available_prbs)
    upper_bounds = np.full(len(claims), np.inf, dtype=float)
    if uav_max_prb is not None:
        upper_bounds[is_uav] = float(uav_max_prb)
        # Claims are normally capped when they are created, but enforce the
        # same bound here so this allocator cannot return an over-cap UAV.
        claims = np.minimum(claims, upper_bounds)
    total_claim = float(np.sum(claims))

    if total_claim <= available_prbs:
        # Claim-ordered surplus water-filling applies to every user type.
        # Repeatedly share the remaining surplus in decreasing claim order;
        # once a UAV reaches its cap, redistribute its unused share to the
        # remaining eligible users.
        allocation = claims.copy()
        extra_prbs = available_prbs - total_claim
        active = upper_bounds > allocation + 1.0e-12
        while extra_prbs > 1.0e-10 and np.any(active):
            order = np.argsort(-claims, kind="stable")
            eligible = order[active[order]]
            if len(eligible) == 0:
                break
            eligible_claims = claims[eligible]
            claim_sum = float(np.sum(eligible_claims))
            if claim_sum > 0.0:
                proposed = extra_prbs * eligible_claims / claim_sum
            else:
                proposed = np.full(
                    len(eligible), extra_prbs / len(eligible), dtype=float
                )
            capacity = upper_bounds[eligible] - allocation[eligible]
            increments = np.minimum(proposed, capacity)
            allocation[eligible] += increments
            distributed = float(np.sum(increments))
            if distributed <= 1.0e-12:
                break
            extra_prbs -= distributed
            active = upper_bounds > allocation + 1.0e-12
        # Match algo/prb_allocation.py: PRB allocations are floored to integers.
        return np.floor(np.maximum(np.minimum(allocation, upper_bounds), 0.0))

    if available_prbs <= total_claim / 2.0:
        low, high = 0.0, float(np.max(claims / (2.0 * weights)))
        for _ in range(60):
            middle = (low + high) / 2.0
            if np.sum(np.minimum(claims / 2.0, middle * weights)) < available_prbs:
                low = middle
            else:
                high = middle
        return np.floor(np.maximum(
            np.minimum(
                claims / 2.0, ((low + high) / 2.0) * weights
            ),
            0.0,
        ))

    target_loss = total_claim - available_prbs
    low, high = 0.0, float(np.max(claims * weights / 2.0))
    for _ in range(60):
        middle = (low + high) / 2.0
        if np.sum(np.minimum(claims / 2.0, middle / weights)) < target_loss:
            low = middle
        else:
            high = middle
    return np.floor(np.maximum(
        claims - np.minimum(
            claims / 2.0, ((low + high) / 2.0) / weights
        ),
        0.0,
    ))


def evenly_select(users, count):
    if count == len(users):
        return list(users)
    positions = np.rint(np.linspace(0, len(users) - 1, count)).astype(int)
    return [users[int(position)] for position in positions]


def build_context():
    state = make_reference_state(
        REFERENCE_C1_HEIGHT_M,
        c1_uav_count=C1_UAV_COUNT,
        c2_uav_count=C2_UAV_COUNT,
    )
    umac = state["umac"]
    uavs = state["uavs"]
    adjusted_gues = state["adjusted_gues"]
    serving = {
        0: list(state["serving_c1"]),
        1: list(state["serving_c2"]),
    }
    selected_base = {}
    for corridor_id in (0, 1):
        selected_base[corridor_id] = {}
        for bs_id in serving[corridor_id]:
            candidates = [
                gue for gue in adjusted_gues
                if gue.associated_with is not None
                and gue.associated_with.ID == bs_id
            ]
            if len(candidates) < 15:
                raise RuntimeError(
                    f"BS {bs_id} has only {len(candidates)} adjusted GUEs"
                )
            positions = np.rint(np.linspace(0, len(candidates) - 1, 15)).astype(int)
            selected_base[corridor_id][bs_id] = [
                candidates[int(position)] for position in positions
            ]
    uavs_by_corridor = {
        corridor_id: sorted(
            [
                uav for uav in uavs
                if uav.corridor.corridorID == corridor_id
                and uav.associated_with is not None
                and uav.associated_with.ID in serving[corridor_id]
            ],
            key=lambda user: int(user.ID),
        )
        for corridor_id in (0, 1)
    }
    all_users = []
    for corridor_id in (0, 1):
        all_users.extend(uavs_by_corridor[corridor_id])
        for bs_id in serving[corridor_id]:
            all_users.extend(selected_base[corridor_id][bs_id])
    unique_users = list({id(user): user for user in all_users}.values())
    for user in unique_users:
        umac._register_geometry(user)

    # Generate one paired channel bank for every maximum-population user.
    channel_rng_state = copy.deepcopy(umac.rng.bit_generator.state)
    channels = {
        id(user): [] for user in unique_users
    }
    B = len(umac.basestations)
    for _ in range(SEARCH_REALIZATIONS):
        for user in unique_users:
            if user.usertype == "GroundUser":
                shadow = umac.rng.normal(0.0, GUE_SHADOW_STD, B)
                fading = umac.rng.exponential(1.0, B)
            else:
                shadow = umac.rng.normal(0.0, UAV_SHADOW_STD, B)
                fading = np.ones(B)
            channels[id(user)].append({"shadow": shadow, "fade": fading})
    umac.rng.bit_generator.state = channel_rng_state
    return umac, serving, selected_base, uavs_by_corridor, channels


def evaluate(config, context):
    umac, serving, selected_base, uavs_by_corridor, channels = context
    rates = {
        "Corridor 1 GUEs": [],
        "Corridor 1 UAVs": [],
        "Corridor 2 GUEs": [],
        "Corridor 2 UAVs": [],
    }
    selected = {}
    for corridor_id in (0, 1):
        selected[corridor_id] = {
            bs_id: evenly_select(
                selected_base[corridor_id][bs_id],
                config[f"gue_count_c{corridor_id + 1}"],
            )
            for bs_id in serving[corridor_id]
        }
        selected_uavs = uavs_by_corridor[corridor_id][
            :config[f"uav_count_c{corridor_id + 1}"]
        ]
        uavs_by_bs = {
            bs_id: [uav for uav in selected_uavs if uav.associated_with.ID == bs_id]
            for bs_id in serving[corridor_id]
        }
        for realization in range(SEARCH_REALIZATIONS):
            pool = [
                uav
                for bs_id in serving[corridor_id]
                for uav in uavs_by_bs[bs_id]
            ] + [
                gue
                for bs_id in serving[corridor_id]
                for gue in selected[corridor_id][bs_id]
            ]
            for user in pool:
                user._channel = channels[id(user)][realization]

            for bs_id in serving[corridor_id]:
                local_users = uavs_by_bs[bs_id] + selected[corridor_id][bs_id]
                if not local_users:
                    continue
                sinr_db = np.asarray([
                    float(umac.sinr_for_serving([user], user.associated_with)[0])
                    for user in local_users
                ])
                eta = np.log2(1.0 + 10.0 ** (sinr_db / 10.0))
                claims = []
                is_uav = []
                weights = []
                for index, user in enumerate(local_users):
                    if user.usertype == "GroundUser":
                        claims.append(config[f"gue_claim_c{corridor_id + 1}"])
                        is_uav.append(False)
                    else:
                        request = int(np.ceil(
                            UAV_CORRIDOR_MIN_RATES[corridor_id]
                            / (PRB_BANDWIDTH * max(eta[index], 1.0e-3))
                        ))
                        claims.append(min(
                            request,
                            config[f"uav_cap_c{corridor_id + 1}"],
                        ))
                        is_uav.append(True)
                    weights.append(user.priority)
                allocation = fixed_budget_allocation(
                    claims,
                    is_uav,
                    weights,
                    available_prbs=PRB_COUNT,
                    uav_max_prb=config[f"uav_cap_c{corridor_id + 1}"],
                )
                uav_mask = np.asarray(is_uav, dtype=bool)
                if np.any(
                    allocation[uav_mask]
                    > config[f"uav_cap_c{corridor_id + 1}"] + 1.0e-8
                ):
                    raise RuntimeError("UAV allocation exceeded its configured cap")
                for index, user in enumerate(local_users):
                    rate = allocation[index] * PRB_BANDWIDTH * eta[index] / 1.0e6
                    if user.usertype == "GroundUser":
                        rates[f"Corridor {corridor_id + 1} GUEs"].append(float(rate))
                    else:
                        rates[f"Corridor {corridor_id + 1} UAVs"].append(float(rate))

    means = {key: float(np.mean(value)) for key, value in rates.items()}
    objective = float(np.prod(list(means.values())) ** 0.25)
    return objective, means


def make_config(gue_claim_c1, gue_claim_c2):
    return {
        "gue_count_c1": 8,
        "gue_count_c2": 8,
        "gue_claim_c1": int(gue_claim_c1),
        "gue_claim_c2": int(gue_claim_c2),
        "uav_cap_c1": C1_UAV_CAP,
        "uav_cap_c2": C2_UAV_CAP,
        "uav_count_c1": C1_UAV_COUNT,
        "uav_count_c2": C2_UAV_COUNT,
    }


def main():
    context = build_context()
    candidates = [
        make_config(c1_claim, c2_claim)
        for c1_claim in range(GUE_CLAIM_MIN, GUE_CLAIM_MAX + 1)
        for c2_claim in range(GUE_CLAIM_MIN, GUE_CLAIM_MAX + 1)
    ]
    best = None
    leaderboard = []
    for index, config in enumerate(candidates, start=1):
        objective, means = evaluate(config, context)
        row = {"objective_geomean_mbps": objective, **config, **means}
        leaderboard.append(row)
        if best is None or objective > best[0]:
            best = (objective, config, means)
        if index % 25 == 0:
            print(f"evaluated {index}/{len(candidates)}; best={best[0]:.4f} Mbps")

    leaderboard.sort(key=lambda row: row["objective_geomean_mbps"], reverse=True)
    report = {
        "objective": "geometric mean of the four mean throughputs",
        "search_realizations": SEARCH_REALIZATIONS,
        "candidate_count": len(candidates),
        "seed": SEED,
        "fixed_prbs_per_serving_bs": PRB_COUNT,
        "surplus_policy": "when claims fit, all user types share surplus in proportion to claims ordered from highest to lowest claim, subject to UAV maximum caps",
        "ranges": {
            "gue_per_serving_bs": [8, 8],
            "gue_claim_prbs": [GUE_CLAIM_MIN, GUE_CLAIM_MAX],
            "uav_cap_prbs": {
                "Corridor 1": [C1_UAV_CAP, C1_UAV_CAP],
                "Corridor 2": [C2_UAV_CAP, C2_UAV_CAP],
            },
            "uav_count_c1": [C1_UAV_COUNT, C1_UAV_COUNT],
            "uav_count_c2": [C2_UAV_COUNT, C2_UAV_COUNT],
        },
        "best_config": best[1],
        "best_search_means_mbps": best[2],
        "best_search_objective_geomean_mbps": best[0],
        "top_10": leaderboard[:10],
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({
        "best_config": best[1],
        "means_mbps": best[2],
        "objective_geomean_mbps": best[0],
    }, indent=2))


if __name__ == "__main__":
    main()
