"""Replicate the Fig. 5 water-filling PRB allocation from the Fig. 4 search.

The Fig. 4 optimizer evaluates a deterministic reference deployment with 100
paired channel realizations. This figure reuses that exact context and the
best configuration written by the optimizer, but reduces the view to one
serving BS, twelve associated GUEs, and four associated UAVs.

The chosen BS is Corridor 2's serving BS 3. It is the only Corridor 2
serving BS in the optimized reference state and has all seven selected C2 UAVs,
so four UAVs can be shown without mixing serving-BS budgets. The twelve GUEs
are evenly selected from the same 15-user candidate bank used by the optimizer;
the first paired channel realization is used for the representative snapshot.
The GUE and UAV claims are deliberately varied while keeping every claim
positive and the combined claim total at or below the 275-PRB BS budget.
The allocator is imported from the optimizer so the 275-PRB budget, water-
filling calculation, Talmudic fallback, and integer PRB flooring are identical
to the Fig. 4 optimization.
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

from config import PRB_COUNT
from optimize_fig4_water_filling_config import (
    build_context,
    evenly_select,
    fixed_budget_allocation,
)

RESULTS_DIR = os.path.join(ROOT, "results")
OPTIMIZATION_JSON = os.path.join(
    RESULTS_DIR, "fig4_water_filling_reduced_gue_claims_cdf_optimization.json"
)
OUTPUT_PNG = os.path.join(RESULTS_DIR, "fig5_water_filling_prb_allocation.png")
OUTPUT_EPS = os.path.join(RESULTS_DIR, "fig5_water_filling_prb_allocation.eps")
OUTPUT_ALIAS = os.path.join(RESULTS_DIR, "fig5_waterfall_prb_allocation.png")
OUTPUT_JSON = os.path.join(RESULTS_DIR, "fig5_water_filling_prb_allocation.json")

# Corridor 2 is selected because its single serving BS has at least four of
# the seven selected UAVs associated with it. The IDs are 0-based corridor
# IDs, while BS IDs are the deployment IDs.
CORRIDOR_ID = 1
GUE_CLAIMS_PRB = np.asarray(
    [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 18],
    dtype=float,
)
GUE_COUNT = len(GUE_CLAIMS_PRB)
UAV_CLAIMS_PRB = np.asarray([14, 16, 18, 20], dtype=float)
UAV_COUNT = len(UAV_CLAIMS_PRB)
REALIZATION_INDEX = 0


def load_optimized_config():
    if not os.path.exists(OPTIMIZATION_JSON):
        raise FileNotFoundError(
            "Run analysis/optimize_fig4_water_filling_config.py first; "
            f"missing {OPTIMIZATION_JSON}"
        )
    with open(OPTIMIZATION_JSON, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    try:
        return report["best_config"], report
    except KeyError as exc:
        raise KeyError(
            f"{OPTIMIZATION_JSON} does not contain best_config"
        ) from exc


def representative_allocation():
    config, optimization_report = load_optimized_config()
    umac, serving, selected_base, uavs_by_corridor, channels = build_context()

    serving_bs_ids = serving[CORRIDOR_ID]
    if not serving_bs_ids:
        raise RuntimeError("No serving BS exists for the selected corridor")
    serving_bs_id = serving_bs_ids[0]

    gue_candidates = selected_base[CORRIDOR_ID][serving_bs_id]
    selected_gues = evenly_select(gue_candidates, GUE_COUNT)
    uav_candidates = [
        uav for uav in uavs_by_corridor[CORRIDOR_ID]
        if uav.associated_with is not None
        and uav.associated_with.ID == serving_bs_id
    ]
    if len(uav_candidates) < UAV_COUNT:
        raise RuntimeError(
            f"Serving BS {serving_bs_id} has only {len(uav_candidates)} "
            f"selected UAVs; {UAV_COUNT} are required"
        )
    selected_uavs = uav_candidates[:UAV_COUNT]
    selected_users = selected_gues + selected_uavs

    for user in selected_users:
        user._channel = channels[id(user)][REALIZATION_INDEX]

    sinr_db = np.asarray([
        float(umac.sinr_for_serving([user], user.associated_with)[0])
        for user in selected_users
    ])
    eta = np.log2(1.0 + 10.0 ** (sinr_db / 10.0))

    claims = []
    is_uav = []
    weights = []
    gue_index = 0
    uav_index = 0
    for user in selected_users:
        if user.usertype == "GroundUser":
            claims.append(float(GUE_CLAIMS_PRB[gue_index]))
            is_uav.append(False)
            gue_index += 1
        else:
            uav_claim = float(UAV_CLAIMS_PRB[uav_index])
            if uav_claim > config["uav_cap_c2"]:
                raise RuntimeError("Representative UAV claim exceeds the C2 UAV cap")
            claims.append(uav_claim)
            is_uav.append(True)
            uav_index += 1
        weights.append(int(user.priority))

    if gue_index != GUE_COUNT or uav_index != UAV_COUNT:
        raise RuntimeError("Claim vectors do not match the selected user counts")

    allocations = fixed_budget_allocation(
        claims,
        is_uav,
        weights,
        available_prbs=PRB_COUNT,
        uav_max_prb=config["uav_cap_c2"],
    )
    total_claim = float(np.sum(claims))
    total_allocation = float(np.sum(allocations))
    if total_allocation > PRB_COUNT + 1.0e-8:
        raise RuntimeError(
            f"Serving BS {serving_bs_id} exceeded its {PRB_COUNT}-PRB budget"
        )
    uav_mask = np.asarray(is_uav, dtype=bool)
    if np.any(allocations[uav_mask] > config["uav_cap_c2"] + 1.0e-8):
        raise RuntimeError("UAV allocation exceeded its configured cap")

    return {
        "config": config,
        "optimization_report": optimization_report,
        "serving_bs_id": int(serving_bs_id),
        "selected_gues": selected_gues,
        "selected_uavs": selected_uavs,
        "users": selected_users,
        "sinr_db": sinr_db,
        "eta": eta,
        "claims": np.asarray(claims, dtype=float),
        "is_uav": np.asarray(is_uav, dtype=bool),
        "weights": np.asarray(weights, dtype=int),
        "allocations": np.asarray(allocations, dtype=float),
        "total_claim": total_claim,
        "total_allocation": total_allocation,
        "regime": (
            "water-filling" if total_claim <= PRB_COUNT
            else "Talmudic fallback"
        ),
    }


def plot_allocation(data):
    users = data["users"]
    labels = (
        [f"G{i}" for i in range(1, GUE_COUNT + 1)]
        + [f"U{i}" for i in range(1, UAV_COUNT + 1)]
    )
    claims = data["claims"]
    allocations = data["allocations"]
    equal_split = np.full(len(users), PRB_COUNT / len(users), dtype=float)
    x = np.arange(len(users))
    # Tight grouped bars keep the expanded 16-user view compact.
    width = 0.20

    fig, ax = plt.subplots(figsize=(13.0, 5.6))
    ax.bar(
        x - width,
        claims,
        width,
        label=r"Claimed PRBs $c_e$",
        color="skyblue",
        edgecolor="black",
    )
    ax.bar(
        x,
        allocations,
        width,
        label=r"Allocated PRBs $n_e$ (Water-filling)",
        color="coral",
        edgecolor="black",
    )
    ax.bar(
        x + width,
        equal_split,
        width,
        label=r"Equal split $N_b/|U|$",
        color="gold",
        edgecolor="black",
    )
    ax.axhline(
        data["config"]["uav_cap_c2"],
        color="red",
        linestyle="--",
        linewidth=1.2,
        label=(
            f"C2 UAV max claim "
            f"($n_a^{{max}}={data['config']['uav_cap_c2']}$)"
        ),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=18)
    ax.set_xlabel(
        f"Users associated with serving BS {data['serving_bs_id']} "
        "(12 GUEs + 4 UAVs)",
        fontsize=18,
    )
    ax.set_ylabel("PRBs", fontsize=18)
    ax.tick_params(axis="both", which="major", labelsize=18)
    ax.set_ylim(0, max(float(np.max(claims)), float(np.max(equal_split))) * 1.25)
    ax.legend(fontsize=11, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(OUTPUT_EPS, format="eps", dpi=300)
    fig.savefig(OUTPUT_PNG, dpi=150)
    fig.savefig(OUTPUT_ALIAS, dpi=150)
    plt.close(fig)


def write_report(data):
    users = data["users"]
    report = {
        "source_optimization_report": os.path.relpath(OPTIMIZATION_JSON, ROOT),
        "reference_corridor_height_m": 120.0,
        "corridor_id": CORRIDOR_ID,
        "serving_bs_id": data["serving_bs_id"],
        "selected_gue_ids": [int(user.ID) for user in data["selected_gues"]],
        "selected_uav_ids": [int(user.ID) for user in data["selected_uavs"]],
        "representative_realization_index": REALIZATION_INDEX,
        "physical_prb_budget": PRB_COUNT,
        "surplus_policy": "all user types share feasible surplus in proportion to claims ordered from highest to lowest claim, subject to UAV maximum caps",
        "allocation_regime": data["regime"],
        "total_claim_prbs": data["total_claim"],
        "total_allocated_prbs": data["total_allocation"],
        "equal_split_prbs_per_user": PRB_COUNT / len(users),
        "claim_design": {
            "gue_claims_prbs": GUE_CLAIMS_PRB.tolist(),
            "uav_claims_prbs": UAV_CLAIMS_PRB.tolist(),
            "total_claim_prbs": float(np.sum(GUE_CLAIMS_PRB) + np.sum(UAV_CLAIMS_PRB)),
        },
        "best_config": data["config"],
        "users": [
            {
                "label": (
                    f"G{i + 1}" if not is_uav
                    else f"U{i - GUE_COUNT + 1}"
                ),
                "type": "UAV" if is_uav else "GUE",
                "id": int(user.ID),
                "priority": int(data["weights"][i]),
                "sinr_db": float(data["sinr_db"][i]),
                "spectral_efficiency": float(data["eta"][i]),
                "claim_prbs": float(data["claims"][i]),
                "allocated_prbs": int(data["allocations"][i]),
            }
            for i, (user, is_uav) in enumerate(zip(users, data["is_uav"]))
        ],
        "outputs": [
            os.path.relpath(OUTPUT_PNG, ROOT),
            os.path.relpath(OUTPUT_EPS, ROOT),
        ],
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)


def main():
    data = representative_allocation()
    plot_allocation(data)
    write_report(data)
    print(
        f"BS {data['serving_bs_id']}: {len(data['selected_gues'])} GUEs + "
        f"{len(data['selected_uavs'])} UAVs"
    )
    print(f"Regime: {data['regime']}")
    print(f"Claims: {data['claims'].tolist()}")
    print(f"Integer allocations: {data['allocations'].astype(int).tolist()}")
    print(f"Saved {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
