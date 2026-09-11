"""Average the reduced-CDF curves across the two UAV corridors.

This companion figure uses the same optimized reduced-CDF experiment as
fig4_water_filling_reduced_gue_claims_cdf.py, but gives each corridor equal
weight instead of drawing separate Corridor-1 and Corridor-2 curves. It plots
one average GUE CDF and one average UAV CDF, each comparing the Algorithm 3
optimized tilts with the fixed -12-degree, full-base-station-power reference.
The two corridor CDF ordinates are averaged on a common throughput grid, so a
corridor with more serving BSs does not dominate the result.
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

from config import TX_POWER_DBM
from func.helper import empirical_cdf
import importlib.util  # noqa: E402

# Import the reusable experiment functions/constants without running the
# source script; its main() is protected by an if __name__ guard.

_SOURCE_PATH = os.path.join(
    ANALYSIS_DIR, "fig4_water_filling_reduced_gue_claims_cdf.py"
)
_SPEC = importlib.util.spec_from_file_location("reduced_cdf_source", _SOURCE_PATH)
_SOURCE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_SOURCE)

OPTIMIZED_CONFIG = _SOURCE.OPTIMIZED_CONFIG
REFERENCE_TILT_RAD = _SOURCE.REFERENCE_TILT_RAD
REFERENCE_TILT_DEG = _SOURCE.REFERENCE_TILT_DEG
REFERENCE_POWER_DBM = _SOURCE.REFERENCE_POWER_DBM
REFERENCE_C1_HEIGHT_M = _SOURCE.REFERENCE_C1_HEIGHT_M
N_REALIZATIONS = _SOURCE.N_REALIZATIONS
OUTPUT_SOURCE_JSON = _SOURCE.OUTPUT_JSON
build_context = _SOURCE.make_reference_state
select_gues_from_claim_report = _SOURCE.select_gues_from_claim_report
simulate_pool = _SOURCE.simulate_pool
pool_corridor_rates = _SOURCE.pool_corridor_rates

RESULTS_DIR = os.path.join(ROOT, "results")
OUTPUT_PNG = os.path.join(
    RESULTS_DIR, "fig4_water_filling_reduced_gue_claims_cdf_average.png"
)
OUTPUT_EPS = os.path.join(
    RESULTS_DIR, "fig4_water_filling_reduced_gue_claims_cdf_average.eps"
)
OUTPUT_JSON = os.path.join(
    RESULTS_DIR, "fig4_water_filling_reduced_gue_claims_cdf_average.json"
)
THROUGHPUT_GRID = np.linspace(0.0, 50.0, 501)


def average_corridor_cdf(pooled_rates, user_type):
    """Return the equal-weight mean of the C1 and C2 empirical CDFs."""
    curves = []
    for corridor_id in (1, 2):
        values = pooled_rates[f"Corridor {corridor_id} {user_type}"]
        x, y = empirical_cdf(values)
        curves.append(np.interp(THROUGHPUT_GRID, x, y, left=0.0, right=1.0))
    return np.mean(curves, axis=0)


def run_case(umac, uavs, selected_c1, selected_c2, serving_c1, serving_c2,
             rng_state, tilts, power_dbm):
    """Run both corridors with one tilt/power configuration."""
    for bs in umac.basestations:
        bs.theta = tilts if np.isscalar(tilts) else tilts[bs.ID]
        bs._rho = power_dbm
    umac.rng.bit_generator.state = copy.deepcopy(rng_state)
    rates_c1 = simulate_pool(
        umac, uavs, selected_c1, serving_c1, corridor_id=0,
        config=OPTIMIZED_CONFIG,
    )
    rates_c2 = simulate_pool(
        umac, uavs, selected_c2, serving_c2, corridor_id=1,
        config=OPTIMIZED_CONFIG,
    )
    return {
        **pool_corridor_rates(rates_c1, serving_c1, corridor_id=0),
        **pool_corridor_rates(rates_c2, serving_c2, corridor_id=1),
    }


def plot_average_cdfs(optimized, reference):
    optimized_gue = average_corridor_cdf(optimized, "GUEs")
    reference_gue = average_corridor_cdf(reference, "GUEs")
    optimized_uav = average_corridor_cdf(optimized, "UAVs")
    reference_uav = average_corridor_cdf(reference, "UAVs")

    # One shared axes combines the average GUE and UAV distributions. Color
    # identifies the user type; line style identifies the antenna scenario.
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    curves = [
        (
            optimized_gue,
            "darkorchid",
            "-",
            "Average GUEs — Algorithm 3 optimized tilt",
        ),
        (
            optimized_uav,
            "darkorange",
            "-",
            "Average UAVs — Algorithm 3 optimized tilt",
        ),
        (
            reference_gue,
            "darkorchid",
            "--",
            f"Average GUEs — -12 deg tilt, full BS power ({REFERENCE_POWER_DBM:.0f} dBm)",
        ),
        (
            reference_uav,
            "darkorange",
            "--",
            f"Average UAVs — -12 deg tilt, full BS power ({REFERENCE_POWER_DBM:.0f} dBm)",
        ),
    ]
    for cdf, color, linestyle, label in curves:
        ax.plot(
            THROUGHPUT_GRID,
            cdf,
            color=color,
            linestyle=linestyle,
            linewidth=2.3,
            label=label,
        )
    ax.set_xlim(0.0, 50.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Throughput (Mbps)", fontsize=20)
    ax.set_ylabel("Average CDF", fontsize=20)
    ax.set_title("Equal-weight average across Corridors 1 and 2", fontsize=20)
    ax.tick_params(axis="both", which="major", labelsize=20)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=17.5, loc="lower right", framealpha=0.95)
    fig.tight_layout()
    fig.tight_layout()
    fig.savefig(OUTPUT_EPS, format="eps", dpi=300, bbox_inches="tight", pad_inches=0.0)
    fig.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)
    return {
        "optimized": {
            "GUEs": optimized_gue.tolist(),
            "UAVs": optimized_uav.tolist(),
        },
        "minus_12_full_power": {
            "GUEs": reference_gue.tolist(),
            "UAVs": reference_uav.tolist(),
        },
    }


def main():
    state = build_context(
        REFERENCE_C1_HEIGHT_M,
        c1_uav_count=OPTIMIZED_CONFIG["uav_count_c1"],
        c2_uav_count=OPTIMIZED_CONFIG["uav_count_c2"],
    )
    umac = state["umac"]
    uavs = state["uavs"]
    adjusted_gues = state["adjusted_gues"]
    serving_c1 = state["serving_c1"]
    serving_c2 = state["serving_c2"]

    selected_c1, _ = select_gues_from_claim_report(
        adjusted_gues, serving_c1, corridor_id=0,
        gue_count=OPTIMIZED_CONFIG["gue_count_c1"],
    )
    selected_c2, _ = select_gues_from_claim_report(
        adjusted_gues, serving_c2, corridor_id=1,
        gue_count=OPTIMIZED_CONFIG["gue_count_c2"],
    )

    rng_state = copy.deepcopy(umac.rng.bit_generator.state)
    optimized_tilts = {bs.ID: bs.theta for bs in umac.basestations}
    optimized = run_case(
        umac, uavs, selected_c1, selected_c2, serving_c1, serving_c2,
        rng_state, optimized_tilts, TX_POWER_DBM,
    )
    reference = run_case(
        umac, uavs, selected_c1, selected_c2, serving_c1, serving_c2,
        rng_state, REFERENCE_TILT_RAD, REFERENCE_POWER_DBM,
    )
    averaged_curves = plot_average_cdfs(optimized, reference)

    report = {
        "source_figure": "results/fig4_water_filling_reduced_gue_claims_cdf.png",
        "averaging_definition": "equal-weight average of the Corridor-1 and Corridor-2 empirical CDF ordinates on a common 0-50 Mbps grid",
        "reference_corridor1_height_m": REFERENCE_C1_HEIGHT_M,
        "fixed_prbs_per_serving_bs": _SOURCE.PRB_COUNT,
        "monte_carlo_realizations": N_REALIZATIONS,
        "optimized_scenario": "Algorithm 3 optimized antenna tilts with full BS transmit power",
        "reference_scenario": f"all BS tilts fixed at {REFERENCE_TILT_DEG:.0f} degrees and all BSs transmit at {REFERENCE_POWER_DBM:.1f} dBm",
        "serving_bs_corridor_1": [int(bs_id) for bs_id in serving_c1],
        "serving_bs_corridor_2": [int(bs_id) for bs_id in serving_c2],
        "source_sample_counts": {
            "optimized": {key: len(values) for key, values in optimized.items()},
            "minus_12_full_power": {key: len(values) for key, values in reference.items()},
        },
        "mean_throughput_mbps_by_corridor": {
            "optimized": {
                key: float(np.mean(values)) for key, values in optimized.items()
            },
            "minus_12_full_power": {
                key: float(np.mean(values)) for key, values in reference.items()
            },
        },
        "throughput_grid_mbps": THROUGHPUT_GRID.tolist(),
        "average_cdf": averaged_curves,
        "outputs": [
            os.path.relpath(OUTPUT_PNG, ROOT),
            os.path.relpath(OUTPUT_EPS, ROOT),
        ],
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(f"Saved {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
