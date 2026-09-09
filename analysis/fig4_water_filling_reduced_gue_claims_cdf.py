"""Water-filling CDF with fewer GUEs and increased GUE claims.

The reference Algorithm 3 simulation is run once at the reference Corridor-1
height of 150 m.  Each serving BS contributes 20 selected GUEs instead of its
usual 50 (the Corridor-2-only serving BS is also reduced to 20), and every
retained GUE claim is multiplied by five.  Water-filling is then evaluated
with the same 1,000 Monte-Carlo channel realizations as fig4_water_filling_cdf.

The figure has no title.  It retains the CDF style of fig4 while splitting the
GUE curves by serving BS and retaining one UAV curve per corridor.
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANALYSIS_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if ANALYSIS_DIR not in sys.path:
    sys.path.insert(0, ANALYSIS_DIR)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import (
    GUE_SHADOW_STD,
    PRB_BANDWIDTH,
    PRB_COUNT,
    UAV_CORRIDOR_MIN_RATES,
    UAV_SHADOW_STD,
)
from func.helper import empirical_cdf
from fig4_gue_unsatisfied_height import make_reference_state

RESULTS_DIR = os.path.join(ROOT, "results")
REDUCED_GUE_COUNT = 20
GUE_CLAIM_MULTIPLIER = 5.0
N_REALIZATIONS = 1000
REFERENCE_C1_HEIGHT_M = 150.0

OUTPUT_PNG = os.path.join(
    RESULTS_DIR, "fig4_water_filling_reduced_gue_claims_cdf.png"
)
OUTPUT_EPS = os.path.join(
    RESULTS_DIR, "fig4_water_filling_reduced_gue_claims_cdf.eps"
)
OUTPUT_JSON = os.path.join(
    RESULTS_DIR, "fig4_water_filling_reduced_gue_claims_cdf.json"
)


def select_gues(adjusted_gues, serving_bs_ids):
    """Select evenly spaced GUEs from every serving BS."""
    selected = {}
    for bs_id in serving_bs_ids:
        candidates = [
            gue for gue in adjusted_gues
            if gue.associated_with is not None
            and gue.associated_with.ID == bs_id
        ]
        if len(candidates) < REDUCED_GUE_COUNT:
            raise RuntimeError(
                f"BS {bs_id} has only {len(candidates)} adjusted GUEs"
            )
        positions = np.rint(np.linspace(
            0, len(candidates) - 1, REDUCED_GUE_COUNT
        )).astype(int)
        selected[bs_id] = [candidates[int(pos)] for pos in positions]
    return selected


def water_filling_allocation(claims, is_uav, available_prbs):
    """Return the water-filling allocation used in main.py's fig4 code."""
    claims = np.asarray(claims, dtype=float)
    is_uav = np.asarray(is_uav, dtype=bool)
    allocation = np.zeros(len(claims), dtype=float)
    uav_idx = np.flatnonzero(is_uav)
    gue_idx = np.flatnonzero(~is_uav)

    for idx in uav_idx:
        allocation[idx] = claims[idx]

    total_claim = float(np.sum(claims))
    water_budget = max(total_claim * 1.25, float(available_prbs))
    remaining = water_budget - float(np.sum(claims[uav_idx]))
    if len(gue_idx) == 0:
        return allocation

    sorted_claims = np.sort(claims[gue_idx])
    water_levels = [
        (remaining - np.sum(sorted_claims[k:])) / k
        for k in range(1, len(gue_idx) + 1)
    ]
    k_star = 0
    for k in range(1, len(gue_idx) + 1):
        if sorted_claims[k - 1] <= water_levels[k - 1]:
            k_star = k
    water_level = (
        (remaining - np.sum(sorted_claims[k_star:])) / k_star
        if k_star else 0.0
    )
    allocation[gue_idx] = np.maximum(claims[gue_idx], water_level)
    return allocation


def simulate_pool(umac, uavs, selected_gues, serving_bs_ids, corridor_id):
    """Generate per-serving-BS GUE and corridor UAV water-filling samples."""
    uavs_by_bs = {
        bs_id: [
            uav for uav in uavs
            if uav.corridor.corridorID == corridor_id
            and uav.associated_with is not None
            and uav.associated_with.ID == bs_id
        ]
        for bs_id in serving_bs_ids
    }

    pool_users = [
        uav for bs_id in serving_bs_ids for uav in uavs_by_bs[bs_id]
    ] + [
        gue for bs_id in serving_bs_ids for gue in selected_gues[bs_id]
    ]
    for user in pool_users:
        umac._register_geometry(user)

    user_index = {id(user): i for i, user in enumerate(pool_users)}
    base_claims = {
        id(gue): max(float(gue.claim), 0.0) * GUE_CLAIM_MULTIPLIER
        for bs_id in serving_bs_ids
        for gue in selected_gues[bs_id]
    }
    corridor_label = f"C{corridor_id + 1}"
    rates = {
        f"{corridor_label} BS {bs_id} GUEs": []
        for bs_id in serving_bs_ids
    }
    rates[f"Corridor {corridor_id + 1} UAVs"] = []
    B = len(umac.basestations)
    n_total = len(serving_bs_ids) * PRB_COUNT

    for _ in range(N_REALIZATIONS):
        for user in pool_users:
            if user.usertype == "GroundUser":
                shadow = umac.rng.normal(0.0, GUE_SHADOW_STD, B)
                fading = umac.rng.exponential(1.0, B)
            else:
                shadow = umac.rng.normal(0.0, UAV_SHADOW_STD, B)
                fading = np.ones(B)
            user._channel = {"shadow": shadow, "fade": fading}

        sinr_db = np.asarray([
            float(umac.sinr_for_serving(
                [user], user.associated_with
            )[0])
            for user in pool_users
        ])
        eta = np.log2(1.0 + 10.0 ** (sinr_db / 10.0))
        claims = []
        is_uav = []

        for user in pool_users:
            idx = user_index[id(user)]
            if user.usertype == "GroundUser":
                claims.append(base_claims[id(user)])
                is_uav.append(False)
            else:
                requested = int(np.ceil(
                    UAV_CORRIDOR_MIN_RATES[corridor_id]
                    / (PRB_BANDWIDTH * max(eta[idx], 1.0e-3))
                ))
                # Keep the same uncapped local UAV claim calculation as the
                # original fig4_water_filling_cdf implementation.
                claims.append(float(max(requested, 0)))
                is_uav.append(True)

        allocation = water_filling_allocation(
            claims, is_uav, n_total
        )
        for idx, user in enumerate(pool_users):
            throughput_mbps = (
                allocation[idx] * PRB_BANDWIDTH * eta[idx] / 1.0e6
            )
            if user.usertype == "GroundUser":
                rates[
                    f"{corridor_label} BS {user.associated_with.ID} GUEs"
                ].append(float(throughput_mbps))
            else:
                rates[f"Corridor {corridor_id + 1} UAVs"].append(
                    float(throughput_mbps)
                )

    return rates


def plot_cdf(rates, serving_c1, serving_c2):
    """Create a title-free CDF with one GUE curve per serving BS."""
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    c1_colors = ["navy", "royalblue", "deepskyblue"]
    c2_colors = ["darkgreen", "forestgreen", "limegreen"]

    for color, bs_id in zip(c1_colors, serving_c1):
        key = f"C1 BS {bs_id} GUEs"
        x, y = empirical_cdf(rates[key])
        ax.plot(
            x, y, color=color, linestyle="-", linewidth=2.1,
            label=f"C1 BS {bs_id} GUEs",
        )
    for color, bs_id in zip(c2_colors, serving_c2):
        key = f"C2 BS {bs_id} GUEs"
        x, y = empirical_cdf(rates[key])
        ax.plot(
            x, y, color=color, linestyle="-", linewidth=2.1,
            label=f"C2 BS {bs_id} GUEs",
        )

    x, y = empirical_cdf(rates["Corridor 1 UAVs"])
    ax.plot(
        x, y, color="darkorchid", linestyle="--", linewidth=2.2,
        label=f"Corridor 1 UAVs ($R_{{min}}^u={UAV_CORRIDOR_MIN_RATES[0]/1e6:.0f}$ Mbps)",
    )
    x, y = empirical_cdf(rates["Corridor 2 UAVs"])
    ax.plot(
        x, y, color="darkorange", linestyle="--", linewidth=2.2,
        label=f"Corridor 2 UAVs ($R_{{min}}^u={UAV_CORRIDOR_MIN_RATES[1]/1e6:.0f}$ Mbps)",
    )

    ax.set_xlim(0, 50)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Throughput (Mbps)")
    ax.set_ylabel("CDF")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=12, loc="lower right", ncol=2)
    fig.tight_layout()
    fig.savefig(OUTPUT_EPS, format="eps", dpi=300)
    fig.savefig(OUTPUT_PNG, dpi=150)
    plt.close(fig)


def main():
    state = make_reference_state(REFERENCE_C1_HEIGHT_M)
    umac = state["umac"]
    uavs = state["uavs"]
    adjusted_gues = state["adjusted_gues"]
    serving_c1 = state["serving_c1"]
    serving_c2 = state["serving_c2"]

    selected_c1 = select_gues(adjusted_gues, serving_c1)
    selected_c2 = select_gues(adjusted_gues, serving_c2)
    rates_c1 = simulate_pool(
        umac, uavs, selected_c1, serving_c1, corridor_id=0
    )
    rates_c2 = simulate_pool(
        umac, uavs, selected_c2, serving_c2, corridor_id=1
    )

    rates = {**rates_c1, **rates_c2}
    plot_cdf(rates, serving_c1, serving_c2)

    report = {
        "reference_corridor1_height_m": REFERENCE_C1_HEIGHT_M,
        "serving_bs_corridor_1": [int(bs_id) for bs_id in serving_c1],
        "serving_bs_corridor_2": [int(bs_id) for bs_id in serving_c2],
        "gues_per_serving_bs": REDUCED_GUE_COUNT,
        "gue_claim_multiplier": GUE_CLAIM_MULTIPLIER,
        "monte_carlo_realizations": N_REALIZATIONS,
        "allocation": "water-filling with max(1.25 * total claim, pooled PRB budget)",
        "outputs": [
            os.path.relpath(OUTPUT_PNG, ROOT),
            os.path.relpath(OUTPUT_EPS, ROOT),
        ],
        "sample_counts": {key: len(values) for key, values in rates.items()},
        "mean_throughput_mbps": {
            key: float(np.mean(values)) for key, values in rates.items()
        },
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print("Corridor 1 serving BSs:", serving_c1)
    print("Corridor 2 serving BSs:", serving_c2)
    print(f"Saved {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
