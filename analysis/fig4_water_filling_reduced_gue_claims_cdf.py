"""Water-filling CDF with fewer GUEs and increased GUE claims.

The reference Algorithm 3 simulation is run once at the reference Corridor-1
height of 150 m.  Each serving BS contributes 10 retained GUEs.  Corridor-2
claims remain copied from the previous JSON report.  For Corridor 1, a
bounded-claim scenario is used: five retained GUEs receive 15 PRBs, the other
25 receive 5 PRBs.  C1 UAV requests are capped at 15 PRBs and C2 UAV
requests are capped at 25 PRBs; the C1 cap also keeps the combined C1 GUE and
UAV claim at most 275 PRBs per realization.  Water-filling is then evaluated
with the same 1,000 Monte-Carlo channel realizations as fig4_water_filling_cdf.

The figure has no title.  It retains the CDF style of fig4 and pools all
serving-BS GUE samples within each corridor, leaving four curves total: one
GUE and one UAV curve for each corridor.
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
SOURCE_GUE_COUNT = 20
REDUCED_GUE_COUNT = 10
GUE_CLAIM_MULTIPLIER = 5.0
GUE_CLAIM_MIN = 10.0
GUE_CLAIM_MAX = 20.0
C1_CORRIDOR_ID = 0
C1_TOTAL_CLAIM_BUDGET = 275.0
C1_HIGH_GUE_COUNT = 5
C1_HIGH_GUE_CLAIM = 15.0
C1_OTHER_GUE_CLAIM = 5.0
UAV_MAX_CLAIM_PRBS = {C1_CORRIDOR_ID: 15.0, 1: 25.0}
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


def apply_corridor1_claim_policy(selected_gues, serving_bs_ids, claim_overrides):
    """Set a bounded C1 GUE claim mix while retaining every selected user.

    Five users are chosen round-robin across the C1 serving BSs and receive
    15 PRBs. The remaining retained C1 GUEs receive 5 PRBs. The resulting
    30-user C1 GUE total is 200 PRBs, leaving 75 PRBs for five equally capped
    UAV requests.
    """
    queues = {
        bs_id: list(selected_gues[bs_id])
        for bs_id in serving_bs_ids
    }
    high_claim_gues = []
    while len(high_claim_gues) < C1_HIGH_GUE_COUNT:
        progressed = False
        for bs_id in serving_bs_ids:
            if queues[bs_id]:
                high_claim_gues.append(queues[bs_id].pop(0))
                progressed = True
                if len(high_claim_gues) == C1_HIGH_GUE_COUNT:
                    break
        if not progressed:
            break

    if len(high_claim_gues) != C1_HIGH_GUE_COUNT:
        raise RuntimeError("Not enough C1 GUEs to build the claim policy")

    high_ids = {int(gue.ID) for gue in high_claim_gues}
    for bs_id in serving_bs_ids:
        for gue in selected_gues[bs_id]:
            claim_overrides[int(gue.ID)] = (
                C1_HIGH_GUE_CLAIM
                if int(gue.ID) in high_ids
                else C1_OTHER_GUE_CLAIM
            )
    return high_ids


def select_gues_from_claim_report(
    adjusted_gues, serving_bs_ids, corridor_id=None
):
    """Retain ten users from the previous twenty-user claim report.

    Every other entry is kept. When the report contains corridor-specific
    claim maps, use the map for this corridor because BS 3 serves both
    corridors and its C1 and C2 scenarios now intentionally differ.
    """
    with open(OUTPUT_JSON, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    corridor_claims = report.get("gue_claims_by_corridor", {})
    if corridor_id is not None and str(corridor_id + 1) in corridor_claims:
        report_claims = corridor_claims[str(corridor_id + 1)]
    else:
        report_claims = report.get("gue_claims_by_bs", {})
    selected = {}
    claim_overrides = {}
    users_by_id = {int(gue.ID): gue for gue in adjusted_gues}

    for bs_id in serving_bs_ids:
        rows = report_claims.get(str(bs_id), [])
        if len(rows) == SOURCE_GUE_COUNT:
            rows = rows[::2]
        elif len(rows) != REDUCED_GUE_COUNT:
            raise RuntimeError(
                f"Claim report for BS {bs_id} has {len(rows)} entries; "
                f"expected {SOURCE_GUE_COUNT} or {REDUCED_GUE_COUNT}."
            )
        selected[bs_id] = []
        for row in rows:
            gue_id = int(row["id"])
            if gue_id not in users_by_id:
                raise RuntimeError(
                    f"GUE {gue_id} from the claim report is not in the "
                    "recreated simulation."
                )
            selected[bs_id].append(users_by_id[gue_id])
            claim_overrides[gue_id] = float(row["claim_prbs"])
    return selected, claim_overrides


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


def simulate_pool(
    umac,
    uavs,
    selected_gues,
    serving_bs_ids,
    corridor_id,
    claim_overrides=None,
):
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
    claim_overrides = claim_overrides or {}
    base_claims = {
        id(gue): float(
            claim_overrides.get(
                int(gue.ID),
                np.clip(
                    max(float(gue.claim), 0.0) * GUE_CLAIM_MULTIPLIER,
                    GUE_CLAIM_MIN,
                    GUE_CLAIM_MAX,
                ),
            )
        )
        for bs_id in serving_bs_ids
        for gue in selected_gues[bs_id]
    }
    uav_claim_cap = UAV_MAX_CLAIM_PRBS.get(corridor_id)
    c1_uav_claim_cap = None
    if corridor_id == C1_CORRIDOR_ID:
        c1_gue_claim_total = float(sum(base_claims.values()))
        c1_uav_users = [
            uav for bs_id in serving_bs_ids
            for uav in uavs_by_bs[bs_id]
        ]
        if c1_gue_claim_total > C1_TOTAL_CLAIM_BUDGET:
            raise RuntimeError(
                "C1 GUE claims exceed the 275-PRB combined claim budget"
            )
        c1_uav_claim_cap = (
            (C1_TOTAL_CLAIM_BUDGET - c1_gue_claim_total)
            / len(c1_uav_users)
            if c1_uav_users else 0.0
        )
        # Enforce both the requested C1 maximum and the combined claim cap.
        uav_claim_cap = min(uav_claim_cap, c1_uav_claim_cap)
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
                if uav_claim_cap is not None:
                    requested = min(requested, uav_claim_cap)
                claims.append(float(max(requested, 0)))
                is_uav.append(True)

        if corridor_id == C1_CORRIDOR_ID:
            total_claim = float(np.sum(claims))
            if total_claim > C1_TOTAL_CLAIM_BUDGET + 1.0e-9:
                raise RuntimeError(
                    f"C1 claim budget exceeded: {total_claim:.6f} PRBs"
                )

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


def pool_corridor_rates(rates, serving_bs_ids, corridor_id):
    """Pool GUE throughput samples across all serving BSs in one corridor."""
    gue_samples = []
    for bs_id in serving_bs_ids:
        gue_samples.extend(rates[f"C{corridor_id + 1} BS {bs_id} GUEs"])
    return {
        f"Corridor {corridor_id + 1} GUEs": gue_samples,
        f"Corridor {corridor_id + 1} UAVs": rates[
            f"Corridor {corridor_id + 1} UAVs"
        ],
    }


def plot_cdf(pooled_rates):
    """Create a title-free four-curve CDF."""
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    curve_styles = [
        (
            "Corridor 1 GUEs",
            dict(color="darkorchid", linestyle="-", linewidth=2.2),
        ),
        (
            "Corridor 1 UAVs",
            dict(color="darkorchid", linestyle="--", linewidth=2.2),
        ),
        (
            "Corridor 2 GUEs",
            dict(color="darkorange", linestyle="-", linewidth=2.2),
        ),
        (
            "Corridor 2 UAVs",
            dict(color="darkorange", linestyle="--", linewidth=2.2),
        ),
    ]
    for key, style in curve_styles:
        x, y = empirical_cdf(pooled_rates[key])
        ax.plot(x, y, label=key, **style)

    ax.set_xlim(0, 50)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Throughput (Mbps)")
    ax.set_ylabel("CDF")
    ax.grid(True, alpha=0.3)
    ax.legend(
        fontsize=16,
        loc="lower right",
        ncol=2,
        handlelength=3.0,
        columnspacing=1.4,
        labelspacing=0.8,
        borderpad=0.8,
        framealpha=0.95,
    )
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

    selected_c1, claim_overrides_c1 = select_gues_from_claim_report(
        adjusted_gues, serving_c1, corridor_id=C1_CORRIDOR_ID
    )
    high_claim_c1_ids = apply_corridor1_claim_policy(
        selected_c1, serving_c1, claim_overrides_c1
    )
    selected_c2, claim_overrides_c2 = select_gues_from_claim_report(
        adjusted_gues, serving_c2, corridor_id=1
    )
    rates_c1 = simulate_pool(
        umac,
        uavs,
        selected_c1,
        serving_c1,
        corridor_id=C1_CORRIDOR_ID,
        claim_overrides=claim_overrides_c1,
    )
    rates_c2 = simulate_pool(
        umac,
        uavs,
        selected_c2,
        serving_c2,
        corridor_id=1,
        claim_overrides=claim_overrides_c2,
    )

    rates = {**rates_c1, **rates_c2}

    def claims_by_bs(selected, serving_bs_ids, overrides):
        return {
            str(bs_id): [
                {
                    "id": int(gue.ID),
                    "claim_prbs": float(overrides[int(gue.ID)]),
                }
                for gue in selected[bs_id]
            ]
            for bs_id in serving_bs_ids
        }

    gue_claims_by_corridor = {
        "1": claims_by_bs(selected_c1, serving_c1, claim_overrides_c1),
        "2": claims_by_bs(selected_c2, serving_c2, claim_overrides_c2),
    }
    # Keep the legacy field as a C1 view; corridor-specific maps are
    # authoritative because BS 3 serves both corridors.
    gue_claims_by_bs = gue_claims_by_corridor["1"]
    c1_gue_claim_total = float(
        sum(
            claim_overrides_c1[int(gue.ID)]
            for bs_id in serving_c1
            for gue in selected_c1[bs_id]
        )
    )
    c1_uav_count = sum(
        1
        for uav in uavs
        if uav.corridor.corridorID == C1_CORRIDOR_ID
        and uav.associated_with is not None
        and uav.associated_with.ID in serving_c1
    )
    c1_uav_claim_cap = (
        (C1_TOTAL_CLAIM_BUDGET - c1_gue_claim_total)
        / max(1, c1_uav_count)
    )
    pooled_rates = {
        **pool_corridor_rates(rates_c1, serving_c1, corridor_id=0),
        **pool_corridor_rates(rates_c2, serving_c2, corridor_id=1),
    }
    plot_cdf(pooled_rates)

    report = {
        "reference_corridor1_height_m": REFERENCE_C1_HEIGHT_M,
        "serving_bs_corridor_1": [int(bs_id) for bs_id in serving_c1],
        "serving_bs_corridor_2": [int(bs_id) for bs_id in serving_c2],
        "source_gues_per_serving_bs": SOURCE_GUE_COUNT,
        "gues_per_serving_bs": REDUCED_GUE_COUNT,
        "gue_claim_multiplier_in_source_report": GUE_CLAIM_MULTIPLIER,
        "gue_claim_range_prbs": [C1_OTHER_GUE_CLAIM, GUE_CLAIM_MAX],
        "gue_claim_policy": (
            "C1: five round-robin retained GUEs at 15 PRBs and the other "
            "25 at 5 PRBs; C2 claims reuse every other entry from the "
            "previous 20-GUE JSON report"
        ),
        "gue_selection_policy": "retain entries 1, 3, 5, ..., 19 from the previous report",
        "gue_claims_by_bs": gue_claims_by_bs,
        "gue_claims_by_corridor": gue_claims_by_corridor,
        "corridor_1_claim_budget_prbs": C1_TOTAL_CLAIM_BUDGET,
        "corridor_1_high_claim_gue_ids": sorted(high_claim_c1_ids),
        "corridor_1_gue_claim_total_prbs": c1_gue_claim_total,
        "corridor_1_uav_claim_policy": "15-PRB maximum, also bounded by the residual C1 budget",
        "corridor_1_uav_count": c1_uav_count,
        "corridor_1_uav_claim_cap_prbs": c1_uav_claim_cap,
        "corridor_1_max_combined_claim_prbs": C1_TOTAL_CLAIM_BUDGET,
        "corridor_2_uav_claim_policy": "25-PRB maximum per UAV",
        "corridor_2_uav_claim_cap_prbs": UAV_MAX_CLAIM_PRBS[1],
        "uav_max_claim_prbs_by_corridor": {
            "1": UAV_MAX_CLAIM_PRBS[C1_CORRIDOR_ID],
            "2": UAV_MAX_CLAIM_PRBS[1],
        },
        "monte_carlo_realizations": N_REALIZATIONS,
        "allocation": "water-filling with max(1.25 * total claim, pooled PRB budget)",
        "curve_definition": "GUE samples pooled across serving BSs within each corridor; UAV samples pooled by corridor",
        "outputs": [
            os.path.relpath(OUTPUT_PNG, ROOT),
            os.path.relpath(OUTPUT_EPS, ROOT),
        ],
        "sample_counts": {key: len(values) for key, values in pooled_rates.items()},
        "mean_throughput_mbps": {
            key: float(np.mean(values)) for key, values in pooled_rates.items()
        },
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print("Corridor 1 serving BSs:", serving_c1)
    print("Corridor 2 serving BSs:", serving_c2)
    print(f"Saved {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
