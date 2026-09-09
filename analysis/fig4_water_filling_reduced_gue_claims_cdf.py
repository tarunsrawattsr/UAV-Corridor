"""Water-filling CDF with fewer GUEs and increased GUE claims.

The reference Algorithm 3 simulation is run once at the reference Corridor-1
height of 150 m.  Each serving BS contributes 10 GUEs instead of its previous
20 (and instead of the original 50).  The retained users and claims are read
from the previous JSON report, keeping every other entry so each retained
claim remains unchanged.  Allocation uses the fixed pooled PRB budget; the
water-filling case is used when feasible and the repository's deficit allocator
is used when total demand exceeds that budget. The same 1,000 Monte-Carlo
channel realizations as fig4_water_filling_cdf are used.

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


def select_gues_from_claim_report(adjusted_gues, serving_bs_ids):
    """Retain ten users from the previous twenty-user claim report.

    Every other entry is kept, and its recorded claim is used verbatim. This
    prevents the reduction from recalculating or rescaling any GUE claim.
    """
    with open(OUTPUT_JSON, "r", encoding="utf-8") as handle:
        report = json.load(handle)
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


def water_filling_allocation(claims, is_uav, available_prbs, weights):
    """Allocate a fixed pooled PRB budget.

    Water-filling is used when the total claim is feasible. If the fixed
    budget is smaller than total demand, water-filling cannot satisfy the
    claims; the same Talmudic scarcity/relative-abundance rules used by the
    repository allocator are then used so the returned allocation never
    exceeds the physical budget.
    """
    claims = np.asarray(claims, dtype=float)
    is_uav = np.asarray(is_uav, dtype=bool)
    weights = np.asarray(weights, dtype=float)
    allocation = np.zeros(len(claims), dtype=float)
    uav_idx = np.flatnonzero(is_uav)
    gue_idx = np.flatnonzero(~is_uav)
    total_claim = float(np.sum(claims))
    available_prbs = float(available_prbs)

    if total_claim <= available_prbs:
        # Feasible water-filling: UAV claims are protected first and the
        # remaining physical PRBs are water-filled across GUE claims.
        allocation[uav_idx] = claims[uav_idx]
        remaining = available_prbs - float(np.sum(claims[uav_idx]))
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
        allocation[gue_idx] = np.maximum(
            claims[gue_idx], water_level
        )
        return allocation

    # Infeasible fixed-budget case. These are the same two deficit regimes
    # implemented by algo/prb_allocation.py, including user priorities.
    if available_prbs <= total_claim / 2.0:
        low, high = 0.0, float(np.max(claims / (2.0 * weights)))
        for _ in range(60):
            middle = (low + high) / 2.0
            if np.sum(np.minimum(claims / 2.0, middle * weights)) < available_prbs:
                low = middle
            else:
                high = middle
        return np.minimum(
            claims / 2.0, ((low + high) / 2.0) * weights
        )

    target_loss = total_claim - available_prbs
    # For x_e = c_e - min(c_e / 2, mu / w_e), the upper bound must
    # satisfy mu / w_e >= c_e / 2, hence mu >= c_e * w_e / 2.
    low, high = 0.0, float(np.max(claims * weights / 2.0))
    for _ in range(60):
        middle = (low + high) / 2.0
        if np.sum(np.minimum(claims / 2.0, middle / weights)) < target_loss:
            low = middle
        else:
            high = middle
    return claims - np.minimum(
        claims / 2.0, ((low + high) / 2.0) / weights
    )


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
    weights = np.asarray([user.priority for user in pool_users], dtype=float)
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
            claims, is_uav, n_total, weights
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
        adjusted_gues, serving_c1
    )
    selected_c2, claim_overrides_c2 = select_gues_from_claim_report(
        adjusted_gues, serving_c2
    )
    claim_overrides = {**claim_overrides_c1, **claim_overrides_c2}
    rates_c1 = simulate_pool(
        umac,
        uavs,
        selected_c1,
        serving_c1,
        corridor_id=0,
        claim_overrides=claim_overrides,
    )
    rates_c2 = simulate_pool(
        umac,
        uavs,
        selected_c2,
        serving_c2,
        corridor_id=1,
        claim_overrides=claim_overrides,
    )

    rates = {**rates_c1, **rates_c2}
    selected_all = {**selected_c2, **selected_c1}
    gue_claims_by_bs = {
        str(bs_id): [
            {
                "id": int(gue.ID),
                "claim_prbs": float(claim_overrides[int(gue.ID)]),
            }
            for gue in selected_all[bs_id]
        ]
        for bs_id in selected_all
    }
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
        "gue_claim_range_prbs": [GUE_CLAIM_MIN, GUE_CLAIM_MAX],
        "gue_claim_policy": "reuse every other claim from the previous 20-GUE JSON report without rescaling",
        "gue_selection_policy": "retain entries 1, 3, 5, ..., 19 from the previous report",
        "gue_claims_by_bs": gue_claims_by_bs,
        "monte_carlo_realizations": N_REALIZATIONS,
        "allocation": "fixed pooled physical PRB budget; water-filling when feasible and Talmudic fallback when total claim exceeds the budget",
        "pooled_prb_budget": {
            "Corridor 1": int(len(serving_c1) * PRB_COUNT),
            "Corridor 2": int(len(serving_c2) * PRB_COUNT),
        },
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
