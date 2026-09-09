"""GUE claim-stress experiment for Corridor 1.

This is a companion to ``fig4_water_filling_cdf``.  The reference deployment
and Algorithm 3 state are recreated first.  For each Corridor-1 serving BS,
only ten of its fifty adjusted GUEs are retained and each retained GUE claim
is multiplied by five.  The fixed per-cell 275-PRB budget is then allocated
with the same water-filling / Talmudic allocation rules used by the model.
A GUE is counted as unsatisfied when its allocated PRBs are below its claim.
For each height, the final bar pools the unsatisfied-GUE count and total-GUE
count across all Corridor-1 serving BSs before computing the percentage.

The requested prompt did not specify a reduction or claim multiplier, so the
choices above are explicit, editable experiment parameters rather than hidden
assumptions.  UAV claims deliberately follow the local claim calculation in
fig4_water_filling_cdf (no 25-PRB cap), so the result is directly comparable
to that figure's claim stress.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys

# Allow ``python analysis/fig4_gue_unsatisfied_height.py`` from the repository
# root as well as execution by absolute path.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algo.optimization import two_stage_alternating_optimization
from algo.prb_allocation import prballocation
from classes.bs import BaseStation
from classes.network import Model
from classes.user import GroundUser, UAV, UAVcorridor
from config import (
    GUE_ARRIVAL_MIN,
    GUE_CLUSTER_RADIUS,
    GUE_MEAN_PACKET_BITS,
    GUE_SHADOW_STD,
    PRB_BANDWIDTH,
    PRB_COUNT,
    UAV_CORRIDOR_MIN_RATES,
    UAV_SHADOW_STD,
    UAV_corridors,
    bs_location,
    rng,
    sample_gue_coords,
    sample_uav_coords,
)
from func.helper import set_claims
from func.model import UMacro

RESULTS_DIR = os.path.join(ROOT, "results")

# ---------------------------------------------------------------------------
# Experiment parameters
# ---------------------------------------------------------------------------
CORRIDOR1_HEIGHTS_M = [25.0, 50.0, 100.0, 150.0]
REDUCED_GUE_COUNT = 10                 # reference: 50 GUEs per C1 BS
GUE_CLAIM_MULTIPLIER = 5.0             # stress each retained GUE claim
N_REALIZATIONS = 1000                  # same Monte-Carlo count as fig4
C1_CORRIDOR_ID = 0

OUTPUT_PNG = os.path.join(
    RESULTS_DIR, "fig4_gue_unsatisfied_vs_corridor1_height.png"
)
OUTPUT_EPS = os.path.join(
    RESULTS_DIR, "fig4_gue_unsatisfied_vs_corridor1_height.eps"
)
OUTPUT_JSON = os.path.join(
    RESULTS_DIR, "fig4_gue_unsatisfied_vs_corridor1_height.json"
)


def build_network(gue_coords, uav_coords):
    """Build the same 57-BS deployment used by main.py."""
    umac = UMacro()
    model = Model(model=umac)

    for i, loc in enumerate(bs_location):
        umac.addstation(BaseStation(location=loc[:2], id=i, phi=loc[2]))

    c1 = UAVcorridor(
        height=150.0,
        coord=list(UAV_corridors[0]),
        corridorID=0,
        minthroughput=UAV_CORRIDOR_MIN_RATES[0],
    )
    c2 = UAVcorridor(
        height=120.0,
        coord=list(UAV_corridors[1]),
        corridorID=1,
        minthroughput=UAV_CORRIDOR_MIN_RATES[1],
    )
    umac.addcorridor(c1)
    umac.addcorridor(c2)

    uavs = []
    uav_id = 1
    for k in [0, 2, 5, 7, 9]:
        uavs.append(UAV(corridor=c1, id=uav_id, coord=uav_coords[0][k]))
        uav_id += 1
    for k in range(10):
        uavs.append(UAV(corridor=c2, id=uav_id, coord=uav_coords[1][k]))
        uav_id += 1

    gues = [GroundUser(id=i, coord=coord)
            for i, coord in enumerate(gue_coords, start=1)]
    umac.set_users(gues + uavs)
    return umac, model, gues, uavs, c1, c2


def refresh_state(umac, model):
    """Refresh SINR, claims, and the model's current PRB state."""
    umac.compute_all_sinr()
    set_claims(umac=umac, model=model)
    for bs in umac.basestations:
        prballocation(bs=bs, model=umac, network=model)


def make_reference_state():
    """Recreate main.py through the post-Algorithm-3 adjusted-GUE state."""
    gue_coords = sample_gue_coords()
    uav_coords = sample_uav_coords()
    umac, model, _, uavs, c1, c2 = build_network(gue_coords, uav_coords)

    # Baseline and Algorithm 3 setup, matching main.py.
    umac.refresh_channels()
    umac.associate_all()
    for bs in umac.basestations:
        bs.theta = 0.0
    refresh_state(umac, model)
    two_stage_alternating_optimization(umac, model)
    refresh_state(umac, model)

    serving_c1 = sorted({
        uav.associated_with.ID
        for uav in uavs
        if uav.corridor.corridorID == C1_CORRIDOR_ID
        and uav.associated_with is not None
    })
    serving_c2 = sorted({
        uav.associated_with.ID
        for uav in uavs
        if uav.corridor.corridorID == 1
        and uav.associated_with is not None
    })

    # This is the same adjusted-GUE construction used immediately before the
    # fig4 simulations in main.py.
    adjusted_gues = []
    gid = 1
    for bs in umac.basestations:
        n_gue = 25 if (bs.ID in serving_c2 and bs.ID not in serving_c1) else 50
        target_load = 1.0e6
        arrival_rate = target_load / (n_gue * GUE_MEAN_PACKET_BITS)
        for _ in range(n_gue):
            radius = GUE_CLUSTER_RADIUS * math.sqrt(rng.uniform())
            azimuth = bs.phi + rng.uniform(
                -np.deg2rad(25.0), np.deg2rad(25.0)
            )
            gue = GroundUser(
                id=gid,
                coord=[
                    bs.location[0] + radius * math.cos(azimuth),
                    bs.location[1] + radius * math.sin(azimuth),
                ],
                arrivalrate=arrival_rate,
            )
            gue.associated_with = bs
            adjusted_gues.append(gue)
            gid += 1

    umac.set_users(adjusted_gues + uavs)
    # Preserve the same attribute spelling as main.py so that the reference
    # claims are generated from the same state as fig4.
    for bs in umac.basestations:
        bs._usersassociated = [
            user for user in umac.users if user.associated_with == bs
        ]
    umac.refresh_channels()
    refresh_state(umac, model)

    return {
        "umac": umac,
        "model": model,
        "adjusted_gues": adjusted_gues,
        "uavs": uavs,
        "c1": c1,
        "c2": c2,
        "serving_c1": serving_c1,
        "serving_c2": serving_c2,
    }


def allocate_fixed_budget(claims, weights, is_uav, available_prbs):
    """Use the same three allocation regimes as algo.prb_allocation.py.

    Unlike the CDF's abundance-only demonstration, this experiment keeps the
    physical per-cell budget fixed at 275 PRBs.  This makes an unsatisfied-GUE
    percentage meaningful when the deliberately increased claims exceed the
    available resource.
    """
    claims = np.asarray(claims, dtype=float)
    weights = np.asarray(weights, dtype=float)
    is_uav = np.asarray(is_uav, dtype=bool)
    allocation = np.zeros(len(claims), dtype=float)
    total_claim = float(np.sum(claims))
    gue_idx = np.flatnonzero(~is_uav)
    uav_idx = np.flatnonzero(is_uav)

    if total_claim <= available_prbs:
        # Water-filling / abundance: UAV claims are protected first, then the
        # remaining PRBs are water-filled over GUE claims.
        allocation[uav_idx] = claims[uav_idx]
        remaining = available_prbs - float(np.sum(claims[uav_idx]))
        if len(gue_idx):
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

    # The requested claims can push the fixed 275-PRB cell into one of the
    # same Talmudic deficit regimes used by the repository's allocator.
    half_claim = total_claim / 2.0
    if available_prbs <= half_claim:
        low, high = 0.0, float(np.max(claims / (2.0 * weights)))
        for _ in range(60):
            middle = (low + high) / 2.0
            if np.sum(np.minimum(claims / 2.0, middle * weights)) < available_prbs:
                low = middle
            else:
                high = middle
        return np.minimum(claims / 2.0, ((low + high) / 2.0) * weights)

    target_loss = total_claim - available_prbs
    low, high = 0.0, float(np.max(claims / (2.0 * weights)))
    for _ in range(60):
        middle = (low + high) / 2.0
        if np.sum(np.minimum(claims / 2.0, middle / weights)) < target_loss:
            low = middle
        else:
            high = middle
    return claims - np.minimum(
        claims / 2.0, ((low + high) / 2.0) / weights
    )


def run_height_sweep(state):
    umac = state["umac"]
    model = state["model"]
    c1 = state["c1"]
    uavs = state["uavs"]
    serving_c1 = state["serving_c1"]
    adjusted_gues = state["adjusted_gues"]

    if not serving_c1:
        raise RuntimeError("No Corridor-1 serving base stations were found")

    # Use only the adjusted GUEs, not the stale pre-adjustment association
    # entries retained by the current main.py compatibility path.
    gues_by_bs = {
        bs_id: [
            gue for gue in adjusted_gues
            if gue.associated_with is not None
            and gue.associated_with.ID == bs_id
        ]
        for bs_id in serving_c1
    }
    selected_gues = {}
    for bs_id, gues in gues_by_bs.items():
        if len(gues) < REDUCED_GUE_COUNT:
            raise RuntimeError(
                f"BS {bs_id} has only {len(gues)} adjusted GUEs"
            )
        positions = np.rint(np.linspace(
            0, len(gues) - 1, REDUCED_GUE_COUNT
        )).astype(int)
        selected_gues[bs_id] = [gues[int(pos)] for pos in positions]

    uavs_by_bs = {
        bs_id: [
            uav for uav in uavs
            if uav.corridor.corridorID == C1_CORRIDOR_ID
            and uav.associated_with is not None
            and uav.associated_with.ID == bs_id
        ]
        for bs_id in serving_c1
    }

    # Claims are increased from the post-Algorithm-3 reference claims.  Keep
    # them fixed during the height sweep so that height affects the channel
    # and UAV demand rather than changing the configured GUE stress itself.
    base_claims = {
        bs_id: np.asarray(
            [max(float(gue.claim), 0.0) for gue in selected_gues[bs_id]],
            dtype=float,
        )
        for bs_id in serving_c1
    }

    # All height cases use identical random channel draws by restoring this
    # state before each case; only Corridor-1 geometry changes.
    sweep_rng_state = copy.deepcopy(umac.rng.bit_generator.state)
    result = np.zeros((len(CORRIDOR1_HEIGHTS_M), len(serving_c1)))
    mean_total_claim = np.zeros_like(result)
    aggregate_unsatisfied_pct = []
    aggregate_unsatisfied_count = []
    aggregate_gue_count = []

    for height_idx, height_m in enumerate(CORRIDOR1_HEIGHTS_M):
        c1._height = float(height_m)
        for uav in c1.users:
            uav._geom = None
        umac.rng.bit_generator.state = copy.deepcopy(sweep_rng_state)

        failures = {bs_id: 0 for bs_id in serving_c1}
        gue_trials = {bs_id: 0 for bs_id in serving_c1}
        claim_sums = {bs_id: [] for bs_id in serving_c1}
        n_bs = len(umac.basestations)

        # Match the user ordering used by fig4_water_filling_cdf: UAVs first,
        # then GUEs grouped by serving BS.
        pool_users = [
            uav for bs_id in serving_c1 for uav in uavs_by_bs[bs_id]
        ] + [
            gue for bs_id in serving_c1 for gue in selected_gues[bs_id]
        ]

        user_index = {id(user): i for i, user in enumerate(pool_users)}
        for _ in range(N_REALIZATIONS):
            for user in pool_users:
                if user.usertype == "GroundUser":
                    shadow = umac.rng.normal(0.0, GUE_SHADOW_STD, n_bs)
                    fading = umac.rng.exponential(1.0, n_bs)
                else:
                    shadow = umac.rng.normal(0.0, UAV_SHADOW_STD, n_bs)
                    fading = np.ones(n_bs)
                user._channel = {"shadow": shadow, "fade": fading}

            sinr_db = np.asarray([
                float(umac.sinr_for_serving(
                    [user], user.associated_with
                )[0])
                for user in pool_users
            ])
            eta = np.log2(1.0 + 10.0 ** (sinr_db / 10.0))

            for bs_id in serving_c1:
                bs_gues = selected_gues[bs_id]
                bs_uavs = uavs_by_bs[bs_id]
                claims = list(
                    base_claims[bs_id] * GUE_CLAIM_MULTIPLIER
                )
                weights = [gue.priority for gue in bs_gues]
                is_uav = [False] * len(bs_gues)

                for uav in bs_uavs:
                    idx = user_index[id(uav)]
                    requested = int(np.ceil(
                        UAV_CORRIDOR_MIN_RATES[C1_CORRIDOR_ID]
                        / (PRB_BANDWIDTH * max(eta[idx], 1.0e-3))
                    ))
                    # Deliberately match fig4_water_filling_cdf: no
                    # UAV_MAX_PRBS clipping in this local claim calculation.
                    claims.append(float(max(requested, 0)))
                    weights.append(uav.priority)
                    is_uav.append(True)

                allocation = allocate_fixed_budget(
                    claims, weights, is_uav, PRB_COUNT
                )
                gue_count = len(bs_gues)
                unsatisfied = np.asarray(allocation[:gue_count]) + 1.0e-9 < np.asarray(claims[:gue_count])
                failures[bs_id] += int(np.sum(unsatisfied))
                gue_trials[bs_id] += gue_count
                claim_sums[bs_id].append(float(np.sum(claims)))

        for bs_idx, bs_id in enumerate(serving_c1):
            result[height_idx, bs_idx] = (
                100.0 * failures[bs_id] / gue_trials[bs_id]
            )
            mean_total_claim[height_idx, bs_idx] = float(
                np.mean(claim_sums[bs_id])
            )

        total_failures = int(sum(failures.values()))
        total_gues = int(sum(gue_trials.values()))
        aggregate_unsatisfied_count.append(total_failures)
        aggregate_gue_count.append(total_gues)
        aggregate_unsatisfied_pct.append(100.0 * total_failures / total_gues)

    return (
        result,
        mean_total_claim,
        serving_c1,
        aggregate_unsatisfied_pct,
        aggregate_unsatisfied_count,
        aggregate_gue_count,
    )


def save_figure(aggregate_unsatisfied_pct):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    x = np.arange(len(CORRIDOR1_HEIGHTS_M), dtype=float)

    fig, ax = plt.subplots(figsize=(9.0, 6.0))
    bars = ax.bar(
        x,
        aggregate_unsatisfied_pct,
        width=0.62,
        color="darkorchid",
        edgecolor="black",
        linewidth=0.8,
    )
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(h)}" for h in CORRIDOR1_HEIGHTS_M])
    ax.set_xlabel("Corridor 1 height (m)")
    ax.set_ylabel("Unsatisfied GUEs (%)")
    ax.set_ylim(0.0, 105.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(OUTPUT_EPS, format="eps", dpi=300)
    fig.savefig(OUTPUT_PNG, dpi=150)
    plt.close(fig)


def main():
    state = make_reference_state()
    (
        per_bs_matrix,
        mean_claims,
        serving_c1,
        aggregate_unsatisfied_pct,
        aggregate_unsatisfied_count,
        aggregate_gue_count,
    ) = run_height_sweep(state)
    save_figure(aggregate_unsatisfied_pct)

    report = {
        "serving_bs_corridor_1": [int(bs_id) for bs_id in serving_c1],
        "corridor1_heights_m": CORRIDOR1_HEIGHTS_M,
        "reference_gue_count_per_serving_bs": 50,
        "reduced_gue_count_per_serving_bs": REDUCED_GUE_COUNT,
        "gue_claim_multiplier": GUE_CLAIM_MULTIPLIER,
        "monte_carlo_realizations": N_REALIZATIONS,
        "unsatisfied_definition": "allocated GUE PRBs < increased GUE claim",
        "aggregation_definition": "100 * total unsatisfied GUEs across all C1 serving BSs / total GUEs across all C1 serving BSs",
        "per_bs_unsatisfied_gue_pct": per_bs_matrix.tolist(),
        "total_unsatisfied_gues": aggregate_unsatisfied_count,
        "total_gues": aggregate_gue_count,
        "aggregate_unsatisfied_gue_pct": aggregate_unsatisfied_pct,
        "mean_total_claim_per_bs": mean_claims.tolist(),
        "outputs": [
            os.path.relpath(OUTPUT_PNG, ROOT),
            os.path.relpath(OUTPUT_EPS, ROOT),
        ],
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print("Serving Corridor-1 BSs:", serving_c1)
    for height, failed, total, percentage in zip(
        CORRIDOR1_HEIGHTS_M,
        aggregate_unsatisfied_count,
        aggregate_gue_count,
        aggregate_unsatisfied_pct,
    ):
        print(
            f"{height:.0f} m: {failed}/{total} unsatisfied GUEs "
            f"= {percentage:.2f}%"
        )
    print(f"Saved {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
