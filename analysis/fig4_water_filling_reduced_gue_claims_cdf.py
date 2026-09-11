"""Optimized serving-corridor throughput CDF.

A bounded search selected the configuration used here while keeping the
physical limit of 275 PRBs at every serving base station. The search objective
was the geometric mean of the four mean throughputs (Corridor 1/2 GUEs and
UAVs). The current experiment keeps eight GUEs and seven UAVs per corridor,
keeps the previously selected UAV caps (25 PRBs in C1 and 20 PRBs in C2), and
searches GUE claims from 11 through 25 PRBs for the balanced best pair.

Allocation is performed independently at each serving BS with its fixed
275-PRB budget. When claims fit, surplus PRBs are shared across all user types
in descending claim order, proportionally to their claims; overloads still use
the weighted Talmudic fallback. The continuous result is floored to integer
PRBs, matching the repository's discrete-allocation behavior. The final figure remains title-free and compares the optimized-tilt GUE/UAV
curves with a 3GPP-style fully-downtilted reference at the configured -45
degree tilt, using identical Monte Carlo channel draws for both tilt cases.
"""
from __future__ import annotations

import copy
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
    TILT_MIN,
)
from func.helper import empirical_cdf
from fig4_gue_unsatisfied_height import make_reference_state

RESULTS_DIR = os.path.join(ROOT, "results")
SOURCE_GUE_COUNT = 20
REDUCED_GUE_COUNT = 10
N_REALIZATIONS = 1000
REFERENCE_C1_HEIGHT_M = 150.0
OPTIMIZATION_JSON = os.path.join(
    RESULTS_DIR, "fig4_water_filling_reduced_gue_claims_cdf_optimization.json"
)

# Selected by optimize_fig4_water_filling_config.py.
# In the repository's convention, negative tilt is down-tilt. The 3GPP
# fully-downtilted comparison therefore uses the configured lower bound.
FULL_DOWNTILT_DEG = -45.0
FULL_DOWNTILT_RAD = TILT_MIN

OPTIMIZED_CONFIG = {
    "gue_count_c1": 8,
    "gue_count_c2": 8,
    "gue_claim_c1": 11.0,
    "gue_claim_c2": 20.0,
    "uav_cap_c1": 25.0,
    "uav_cap_c2": 20.0,
    "uav_count_c1": 7,
    "uav_count_c2": 7,
}

OUTPUT_PNG = os.path.join(
    RESULTS_DIR, "fig4_water_filling_reduced_gue_claims_cdf.png"
)
OUTPUT_EPS = os.path.join(
    RESULTS_DIR, "fig4_water_filling_reduced_gue_claims_cdf.eps"
)
OUTPUT_JSON = os.path.join(
    RESULTS_DIR, "fig4_water_filling_reduced_gue_claims_cdf.json"
)


def select_gues_from_claim_report(
    adjusted_gues, serving_bs_ids, corridor_id, gue_count
):
    """Select an evenly spaced GUE subset from the prior claim report."""
    with open(OUTPUT_JSON, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    corridor_claims = report.get("gue_claims_by_corridor", {})
    report_claims = corridor_claims.get(
        str(corridor_id + 1), report.get("gue_claims_by_bs", {})
    )
    users_by_id = {int(gue.ID): gue for gue in adjusted_gues}
    selected = {}
    source_claims = {}

    for bs_id in serving_bs_ids:
        rows = report_claims.get(str(bs_id), [])
        if len(rows) == SOURCE_GUE_COUNT:
            rows = rows[::2]
        if len(rows) >= gue_count:
            positions = np.rint(
                np.linspace(0, len(rows) - 1, gue_count)
            ).astype(int)
            selected_rows = [rows[int(position)] for position in positions]
        else:
            # The report may describe a smaller previous experiment. Fall
            # back to the recreated adjusted-GUE population for a larger
            # bounded-search population.
            candidates = [
                gue for gue in adjusted_gues
                if gue.associated_with is not None
                and gue.associated_with.ID == bs_id
            ]
            if len(candidates) < gue_count:
                raise RuntimeError(
                    f"BS {bs_id} has only {len(candidates)} adjusted GUEs; "
                    f"cannot select {gue_count} GUEs."
                )
            positions = np.rint(
                np.linspace(0, len(candidates) - 1, gue_count)
            ).astype(int)
            selected_rows = [
                {"id": int(candidates[int(position)].ID)}
                for position in positions
            ]
        selected[bs_id] = []
        for row in selected_rows:
            gue_id = int(row["id"])
            if gue_id not in users_by_id:
                raise RuntimeError(
                    f"GUE {gue_id} from the claim report is not in the "
                    "recreated simulation."
                )
            selected[bs_id].append(users_by_id[gue_id])
            if "claim_prbs" in row:
                source_claims[gue_id] = float(row["claim_prbs"])
    return selected, source_claims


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
        # PRBs are discrete in the repository allocator.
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


def simulate_pool(
    umac,
    uavs,
    selected_gues,
    serving_bs_ids,
    corridor_id,
    config,
):
    """Simulate each serving BS independently under its 275-PRB budget."""
    all_corridor_uavs = [
        uav for uav in uavs
        if uav.corridor.corridorID == corridor_id
        and uav.associated_with is not None
        and uav.associated_with.ID in serving_bs_ids
    ]
    selected_uavs = all_corridor_uavs[:config[f"uav_count_c{corridor_id + 1}"]]
    uavs_by_bs = {
        bs_id: [uav for uav in selected_uavs if uav.associated_with.ID == bs_id]
        for bs_id in serving_bs_ids
    }
    pool_users = [
        user
        for bs_id in serving_bs_ids
        for user in uavs_by_bs[bs_id] + selected_gues[bs_id]
    ]
    for user in pool_users:
        umac._register_geometry(user)

    rates = {
        f"C{corridor_id + 1} BS {bs_id} GUEs": []
        for bs_id in serving_bs_ids
    }
    rates[f"Corridor {corridor_id + 1} UAVs"] = []
    B = len(umac.basestations)
    gue_claim = float(config[f"gue_claim_c{corridor_id + 1}"])
    uav_cap = float(config[f"uav_cap_c{corridor_id + 1}"])

    for _ in range(N_REALIZATIONS):
        for user in pool_users:
            if user.usertype == "GroundUser":
                shadow = umac.rng.normal(0.0, GUE_SHADOW_STD, B)
                fading = umac.rng.exponential(1.0, B)
            else:
                shadow = umac.rng.normal(0.0, UAV_SHADOW_STD, B)
                fading = np.ones(B)
            user._channel = {"shadow": shadow, "fade": fading}

        for bs_id in serving_bs_ids:
            local_users = uavs_by_bs[bs_id] + selected_gues[bs_id]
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
                    claims.append(gue_claim)
                    is_uav.append(False)
                else:
                    requested = int(np.ceil(
                        UAV_CORRIDOR_MIN_RATES[corridor_id]
                        / (PRB_BANDWIDTH * max(eta[index], 1.0e-3))
                    ))
                    claims.append(float(min(requested, uav_cap)))
                    is_uav.append(True)
                weights.append(user.priority)

            allocation = fixed_budget_allocation(
                claims,
                is_uav,
                weights,
                available_prbs=PRB_COUNT,
                uav_max_prb=uav_cap,
            )
            if np.sum(allocation) > PRB_COUNT + 1.0e-8:
                raise RuntimeError(
                    f"BS {bs_id} exceeded its {PRB_COUNT}-PRB physical budget"
                )
            uav_mask = np.asarray(is_uav, dtype=bool)
            if np.any(allocation[uav_mask] > uav_cap + 1.0e-8):
                raise RuntimeError(
                    f"BS {bs_id} exceeded its {uav_cap}-PRB UAV cap"
                )
            for index, user in enumerate(local_users):
                throughput_mbps = (
                    allocation[index] * PRB_BANDWIDTH * eta[index] / 1.0e6
                )
                if user.usertype == "GroundUser":
                    rates[
                        f"C{corridor_id + 1} BS {bs_id} GUEs"
                    ].append(float(throughput_mbps))
                else:
                    rates[f"Corridor {corridor_id + 1} UAVs"].append(
                        float(throughput_mbps)
                    )
    return rates


def pool_corridor_rates(rates, serving_bs_ids, corridor_id):
    """Pool GUE throughput samples across serving BSs in one corridor."""
    gue_samples = []
    for bs_id in serving_bs_ids:
        gue_samples.extend(rates[f"C{corridor_id + 1} BS {bs_id} GUEs"])
    return {
        f"Corridor {corridor_id + 1} GUEs": gue_samples,
        f"Corridor {corridor_id + 1} UAVs": rates[
            f"Corridor {corridor_id + 1} UAVs"
        ],
    }


def plot_cdf(pooled_rates, fully_downtilted_rates):
    """Compare optimized tilts with the 3GPP full-downtilt reference."""
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    optimized_styles = [
        ("Corridor 1 GUEs", dict(color="darkorchid", linestyle="-", linewidth=2.2)),
        ("Corridor 1 UAVs", dict(color="darkorchid", linestyle="--", linewidth=2.2)),
        ("Corridor 2 GUEs", dict(color="darkorange", linestyle="-", linewidth=2.2)),
        ("Corridor 2 UAVs", dict(color="darkorange", linestyle="--", linewidth=2.2)),
    ]
    reference_styles = [
        (
            "Corridor 1 GUEs",
            dict(
                color="darkorchid",
                linestyle=":",
                linewidth=1.9,
                label=f"Corridor 1 GUEs (3GPP full downtilt, {FULL_DOWNTILT_DEG:.0f} deg)",
            ),
        ),
        (
            "Corridor 1 UAVs",
            dict(
                color="darkorchid",
                linestyle="-.",
                linewidth=1.9,
                label=f"Corridor 1 UAVs (3GPP full downtilt, {FULL_DOWNTILT_DEG:.0f} deg)",
            ),
        ),
        (
            "Corridor 2 GUEs",
            dict(
                color="darkorange",
                linestyle=":",
                linewidth=1.9,
                label=f"Corridor 2 GUEs (3GPP full downtilt, {FULL_DOWNTILT_DEG:.0f} deg)",
            ),
        ),
        (
            "Corridor 2 UAVs",
            dict(
                color="darkorange",
                linestyle="-.",
                linewidth=1.9,
                label=f"Corridor 2 UAVs (3GPP full downtilt, {FULL_DOWNTILT_DEG:.0f} deg)",
            ),
        ),
    ]
    for key, style in optimized_styles:
        x, y = empirical_cdf(pooled_rates[key])
        ax.plot(x, y, label=key, **style)
    for key, style in reference_styles:
        x, y = empirical_cdf(fully_downtilted_rates[key])
        ax.plot(x, y, **style)
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Throughput (Mbps)", fontsize=20)
    ax.set_ylabel("CDF", fontsize=20)
    ax.tick_params(axis="both", which="major", labelsize=20)
    ax.grid(True, alpha=0.3)
    ax.legend(
        fontsize=17.5,
        loc="lower right",
        ncol=2,
        handlelength=3.0,
        columnspacing=1.4,
        labelspacing=0.8,
        borderpad=0.8,
        framealpha=0.95,
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_EPS, format="eps", dpi=300, bbox_inches="tight", pad_inches=0.0)
    fig.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)


def claim_rows(selected, serving_bs_ids, claim_value):
    return {
        str(bs_id): [
            {"id": int(gue.ID), "claim_prbs": float(claim_value)}
            for gue in selected[bs_id]
        ]
        for bs_id in serving_bs_ids
    }


def main():
    state = make_reference_state(
        REFERENCE_C1_HEIGHT_M,
        c1_uav_count=OPTIMIZED_CONFIG["uav_count_c1"],
        c2_uav_count=OPTIMIZED_CONFIG["uav_count_c2"],
    )
    umac = state["umac"]
    uavs = state["uavs"]
    adjusted_gues = state["adjusted_gues"]
    serving_c1 = state["serving_c1"]
    serving_c2 = state["serving_c2"]

    selected_c1, source_claims_c1 = select_gues_from_claim_report(
        adjusted_gues,
        serving_c1,
        corridor_id=0,
        gue_count=OPTIMIZED_CONFIG["gue_count_c1"],
    )
    selected_c2, source_claims_c2 = select_gues_from_claim_report(
        adjusted_gues,
        serving_c2,
        corridor_id=1,
        gue_count=OPTIMIZED_CONFIG["gue_count_c2"],
    )
    # Use identical channel random draws for the optimized and reference curves
    # so the comparison isolates the antenna-tilt configuration.
    simulation_rng_state = copy.deepcopy(umac.rng.bit_generator.state)
    optimized_tilts = [bs.theta for bs in umac.basestations]
    rates_c1 = simulate_pool(
        umac, uavs, selected_c1, serving_c1, corridor_id=0,
        config=OPTIMIZED_CONFIG,
    )
    rates_c2 = simulate_pool(
        umac, uavs, selected_c2, serving_c2, corridor_id=1,
        config=OPTIMIZED_CONFIG,
    )
    pooled_rates = {
        **pool_corridor_rates(rates_c1, serving_c1, corridor_id=0),
        **pool_corridor_rates(rates_c2, serving_c2, corridor_id=1),
    }

    for bs in umac.basestations:
        bs.theta = FULL_DOWNTILT_RAD
    umac.rng.bit_generator.state = copy.deepcopy(simulation_rng_state)
    downtilted_c1 = simulate_pool(
        umac, uavs, selected_c1, serving_c1, corridor_id=0,
        config=OPTIMIZED_CONFIG,
    )
    downtilted_c2 = simulate_pool(
        umac, uavs, selected_c2, serving_c2, corridor_id=1,
        config=OPTIMIZED_CONFIG,
    )
    fully_downtilted_rates = {
        **pool_corridor_rates(downtilted_c1, serving_c1, corridor_id=0),
        **pool_corridor_rates(downtilted_c2, serving_c2, corridor_id=1),
    }
    for bs, theta in zip(umac.basestations, optimized_tilts):
        bs.theta = theta
    plot_cdf(pooled_rates, fully_downtilted_rates)

    optimization = {}
    if os.path.exists(OPTIMIZATION_JSON):
        with open(OPTIMIZATION_JSON, "r", encoding="utf-8") as handle:
            optimization = json.load(handle)
    c1_claim_rows = claim_rows(
        selected_c1, serving_c1, OPTIMIZED_CONFIG["gue_claim_c1"]
    )
    c2_claim_rows = claim_rows(
        selected_c2, serving_c2, OPTIMIZED_CONFIG["gue_claim_c2"]
    )
    report = {
        "reference_corridor1_height_m": REFERENCE_C1_HEIGHT_M,
        "serving_bs_corridor_1": [int(bs_id) for bs_id in serving_c1],
        "serving_bs_corridor_2": [int(bs_id) for bs_id in serving_c2],
        "fixed_prbs_per_serving_bs": PRB_COUNT,
        "optimization_objective": "geometric mean of the four mean throughputs",
        "optimization_report": os.path.relpath(OPTIMIZATION_JSON, ROOT),
        "selected_configuration": OPTIMIZED_CONFIG,
        "source_gues_per_serving_bs": SOURCE_GUE_COUNT,
        "gues_per_serving_bs": {
            "Corridor 1": OPTIMIZED_CONFIG["gue_count_c1"],
            "Corridor 2": OPTIMIZED_CONFIG["gue_count_c2"],
        },
        "gue_claims_prbs": {
            "Corridor 1": OPTIMIZED_CONFIG["gue_claim_c1"],
            "Corridor 2": OPTIMIZED_CONFIG["gue_claim_c2"],
        },
        "uav_count_by_corridor": {
            "Corridor 1": OPTIMIZED_CONFIG["uav_count_c1"],
            "Corridor 2": OPTIMIZED_CONFIG["uav_count_c2"],
        },
        "uav_max_claim_prbs_by_corridor": {
            "Corridor 1": OPTIMIZED_CONFIG["uav_cap_c1"],
            "Corridor 2": OPTIMIZED_CONFIG["uav_cap_c2"],
        },
        "gue_claims_by_bs": c1_claim_rows,
        "gue_claims_by_corridor": {"1": c1_claim_rows, "2": c2_claim_rows},
        "source_claims_retained_for_selected_users": {
            "Corridor 1": source_claims_c1,
            "Corridor 2": source_claims_c2,
        },
        "monte_carlo_realizations": N_REALIZATIONS,
        "allocation": "independent fixed-budget water-filling/Talmudic allocation at 275 PRBs per serving BS, floored to integer PRBs",
        "surplus_policy": "when claims fit, all user types share surplus in proportion to claims ordered from highest to lowest claim, subject to UAV maximum caps",
        "integer_prb_allocation": True,
        "curve_definition": "GUE samples pooled across serving BSs within each corridor; UAV samples pooled by corridor",
        "antenna_tilt_scenarios": {
            "optimized": "Algorithm 3 optimized tilts",
            "3gpp_full_downtilt": f"all serving and interfering BS tilts fixed at {FULL_DOWNTILT_DEG:.0f} degrees",
        },
        "mean_throughput_mbps_fully_downtilted": {
            key: float(np.mean(values))
            for key, values in fully_downtilted_rates.items()
        },
        "outputs": [
            os.path.relpath(OUTPUT_PNG, ROOT),
            os.path.relpath(OUTPUT_EPS, ROOT),
        ],
        "sample_counts": {key: len(values) for key, values in pooled_rates.items()},
        "mean_throughput_mbps": {
            key: float(np.mean(values)) for key, values in pooled_rates.items()
        },
    }
    if optimization:
        report["search_best_config"] = optimization.get("best_config")
        report["search_best_means_mbps"] = optimization.get("best_search_means_mbps")
        report["search_best_objective_geomean_mbps"] = optimization.get(
            "best_search_objective_geomean_mbps"
        )
    with open(OUTPUT_JSON, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print("Corridor 1 serving BSs:", serving_c1)
    print("Corridor 2 serving BSs:", serving_c2)
    print("Selected configuration:", OPTIMIZED_CONFIG)
    print(f"Saved {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
