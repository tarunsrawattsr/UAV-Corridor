"""Write per-figure JSON dumps of config and values used to plot each graph."""
import json
import os
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from config import (
    CARRIER_FREQ, PRB_BANDWIDTH, PRB_COUNT, UAV_CORRIDOR_MIN_RATES, UAV_MAX_PRBS,
    MONTE_CARLO_REALIZATIONS, D_CELL, ISD, GUE_PER_SITE, UAV_corridors,
    UAV_corridor_heights, uav_counts, SITES,
)


def _to_native(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_native(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_native(obj.tolist())
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def write_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(_to_native(payload), f, indent=2)


def summarize_samples(data: Iterable, qs=(0, 5, 10, 25, 50, 75, 90, 95, 100)) -> dict:
    arr = np.asarray(list(data), dtype=float).ravel()
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "percentiles": {str(q): float(np.percentile(arr, q)) for q in qs},
    }


def common_config() -> dict:
    return {
        "carrier_freq_ghz": float(CARRIER_FREQ),
        "isd_m": float(ISD),
        "n_sites": len(SITES),
        "n_bs": len(SITES) * 3,
        "prb_count": int(PRB_COUNT),
        "prb_bandwidth_hz": float(PRB_BANDWIDTH),
        "uav_max_prbs": int(UAV_MAX_PRBS),
        "uav_min_rate_mbps": [r / 1e6 for r in UAV_CORRIDOR_MIN_RATES],
        "gue_per_site": int(GUE_PER_SITE),
        "uav_counts": list(uav_counts),
        "uav_corridor_heights_m": list(UAV_corridor_heights),
        "uav_corridors_xy": [list(c) for c in UAV_corridors],
        "d_cell_s": float(D_CELL),
        "monte_carlo_realizations": int(MONTE_CARLO_REALIZATIONS),
    }


def snapshot_network_claims(umac, model) -> List[dict]:
    """Per-BS GUE/UAV claims and PRB allocations at the current (optimized) state."""
    rows = []
    for bs in umac.basestations:
        gues = [u for u in bs.userassociated if u.usertype == "GroundUser"]
        uavs = [u for u in bs.userassociated if u.usertype != "GroundUser"]
        gue_claims = [float(getattr(u, "claim", 0.0) or 0.0) for u in gues]
        uav_claims = [float(getattr(u, "claim", 0.0) or 0.0) for u in uavs]
        rows.append({
            "bs_id": int(bs.ID),
            "site_orig": int(bs.ID // 3 + 1),
            "x_m": float(bs.location[0]),
            "y_m": float(bs.location[1]),
            "azimuth_deg": float(np.rad2deg(bs.phi)),
            "tilt_deg": float(np.rad2deg(bs.theta)),
            "n_gue": len(gues),
            "n_uav": len(uavs),
            "gue_user_ids": [int(u.ID) for u in gues],
            "uav_user_ids": [int(getattr(u, "ID", -1)) for u in uavs],
            "gue_claims_prb": gue_claims,
            "uav_claims_prb": uav_claims,
            "gue_allocated_prb": [float(getattr(u, "prb", 0.0) or 0.0) for u in gues],
            "uav_allocated_prb": [float(getattr(u, "prb", 0.0) or 0.0) for u in uavs],
            "sum_gue_claim_prb": float(np.sum(gue_claims)) if gue_claims else 0.0,
            "sum_uav_claim_prb": float(np.sum(uav_claims)) if uav_claims else 0.0,
            "F_b_prb": float(np.sum(gue_claims) + np.sum(uav_claims)),
            "N_b_prb": int(PRB_COUNT),
        })
    return rows


def tilt_trajectories(umac, history: dict) -> dict:
    """Before / during / after Algorithm 3 vertical tilts for every BS."""
    theta_hist = history.get("theta", {})
    n_outer = len(history.get("delta_theta", []))
    rows = []
    for bs in umac.basestations:
        traj = [float(x) for x in theta_hist.get(bs.ID, [np.rad2deg(bs.theta)])]
        before = traj[0] if traj else float(np.rad2deg(bs.theta))
        after = traj[-1] if traj else before
        rows.append({
            "bs_id": int(bs.ID),
            "site_orig": int(bs.ID // 3 + 1),
            "x_m": float(bs.location[0]),
            "y_m": float(bs.location[1]),
            "azimuth_deg": float(np.rad2deg(bs.phi)),
            "before_algo3_deg": before,
            "during_after_each_outer_iter_deg": traj[1:],
            "after_algo3_deg": after,
            "delta_before_to_after_deg": after - before,
            "full_trajectory_deg": traj,
        })
    return {
        "note": (
            "before_algo3_deg is the tilt at Algorithm 3 start (typically 0 deg). "
            "during_after_each_outer_iter_deg[k] is the tilt after outer iteration k "
            "(0-based). after_algo3_deg is the final optimized tilt."
        ),
        "n_outer_iterations": int(n_outer),
        "delta_theta_rad": [float(x) for x in history.get("delta_theta", [])],
        "delta_theta_deg": [float(np.rad2deg(x)) for x in history.get("delta_theta", [])],
        "assoc_switches": [int(x) for x in history.get("assoc_switches", [])],
        "delta_prb": [float(x) for x in history.get("delta_prb", [])],
        "base_stations": rows,
    }


def dump_all_figure_json(results_dir: str, ctx: dict) -> None:
    """Write one JSON file per figure plus tilt/claims companion files."""
    umac = ctx["umac"]
    history = ctx["history"]
    claims_snapshot = ctx["claims_snapshot"]
    serving_c1 = list(ctx["serving_c1"])
    serving_c2 = list(ctx["serving_c2"])
    site_display_id = ctx.get("site_display_id", {})
    cfg = common_config()
    serving = {
        "corridor_1_bs_ids": serving_c1,
        "corridor_2_bs_ids": serving_c2,
        "all_serving_bs_ids": sorted(set(serving_c1) | set(serving_c2)),
        "site_display_id_orig_to_fig": {str(k): int(v) for k, v in site_display_id.items()},
    }

    tilts = tilt_trajectories(umac, history)
    write_json(os.path.join(results_dir, "algo3_tilt_history.json"), {
        "config": cfg,
        **tilts,
    })

    rates_c1 = ctx.get("rates_c1", {})
    rates_c2 = ctx.get("rates_c2", {})
    claims_c1 = rates_c1.get("claims", {})
    claims_c2 = rates_c2.get("claims", {})

    fig4_wf = {
        "figure": "fig4_water_filling_cdf",
        "config": {
            **cfg,
            **serving,
            "allocator": "water-filling (UAVs get full claim; leftover to GUEs)",
            "pooling": "corridor-serving cells pooled (N = n_cells * 275)",
            "n_realizations": cfg["monte_carlo_realizations"],
            "x_axis_max_mbps": 50,
        },
        "note": (
            "Monte-Carlo claims are redrawn each realization from SINR/delay. "
            "snapshot_claims_all_base_stations is the optimized-network claim "
            "vector (one channel draw) for every BS at the time the CDF is produced."
        ),
        "snapshot_claims_all_base_stations": claims_snapshot,
        "monte_carlo_claims": {
            "corridor_1": {
                "gue": summarize_samples(claims_c1.get("GroundUser", [])),
                "uav": summarize_samples(claims_c1.get("UAV", [])),
            },
            "corridor_2": {
                "gue": summarize_samples(claims_c2.get("GroundUser", [])),
                "uav": summarize_samples(claims_c2.get("UAV", [])),
            },
        },
        "plotted_throughput_mbps": {
            "corridor_1_gue": summarize_samples(rates_c1.get("water_filling", {}).get("GroundUser", [])),
            "corridor_1_uav": summarize_samples(rates_c1.get("water_filling", {}).get("UAV", [])),
            "corridor_2_gue": summarize_samples(rates_c2.get("water_filling", {}).get("GroundUser", [])),
            "corridor_2_uav": summarize_samples(rates_c2.get("water_filling", {}).get("UAV", [])),
        },
        "r_min_uav_mbps": {"corridor_1": 20.0, "corridor_2": 35.0},
    }
    write_json(os.path.join(results_dir, "fig4_water_filling_cdf.json"), fig4_wf)

    # ---- remaining figures ----
    C1_COLOR = ctx.get("C1_COLOR", "darkorchid")
    C2_COLOR = ctx.get("C2_COLOR", "darkorange")

    write_json(os.path.join(results_dir, "fig1_system_model.json"), {
        "figure": "fig1_system_model",
        "config": {**cfg, **serving, "c1_color": C1_COLOR, "c2_color": C2_COLOR, "corridor_alpha": 0.4},
        "sites_xy_m": [{"orig_id": i, "x_m": float(x), "y_m": float(y)}
                       for i, (x, y) in enumerate(SITES, start=1)],
        "serving_site_colors": {
            "corridor_1_orig_sites": sorted({b // 3 + 1 for b in serving_c1}),
            "corridor_2_orig_sites": sorted({b // 3 + 1 for b in serving_c2}),
        },
    })

    write_json(os.path.join(results_dir, "fig2_convergence.json"), {
        "figure": "fig2_convergence",
        "config": cfg,
        "outer_iterations": list(range(1, len(history.get("delta_theta", [])) + 1)),
        "delta_theta_deg": [float(np.rad2deg(x)) for x in history.get("delta_theta", [])],
        "assoc_switches": [int(x) for x in history.get("assoc_switches", [])],
        "delta_prb": [float(x) for x in history.get("delta_prb", [])],
    })

    write_json(os.path.join(results_dir, "fig3_tilts.json"), {
        "figure": "fig3_tilts",
        "config": cfg,
        "tilts": tilts,
    })

    write_json(os.path.join(results_dir, "fig4_throughput_cdf.json"), {
        "figure": "fig4_throughput_cdf",
        "config": {**cfg, **serving, "x_axis_max_mbps": 50},
        "throughput_mbps": {
            "corridor_1": {reg: {ut: summarize_samples(rates_c1.get(reg, {}).get(ut, []))
                                 for ut in ("GroundUser", "UAV")}
                           for reg in ("scarcity", "relative_abundance", "water_filling")},
            "corridor_2": {reg: {ut: summarize_samples(rates_c2.get(reg, {}).get(ut, []))
                                 for ut in ("GroundUser", "UAV")}
                           for reg in ("scarcity", "relative_abundance", "water_filling")},
        },
    })

    rates_all = ctx.get("rates_all", {})
    write_json(os.path.join(results_dir, "fig4_water_filling_all_cells_cdf.json"), {
        "figure": "fig4_water_filling_all_cells_cdf",
        "config": {**cfg, **serving, "allocator": "per-cell water-filling", "x_axis_max_mbps": 50},
        "throughput_mbps": {k: summarize_samples(v) for k, v in rates_all.items()
                            if k != "claims"},
    })

    write_json(os.path.join(results_dir, "fig4_scarcity_relative_abundance_cdf.json"), {
        "figure": "fig4_scarcity_relative_abundance_cdf",
        "config": {**cfg, **serving, "regimes": ["scarcity", "relative_abundance"], "x_axis_max_mbps": 50},
        "throughput_mbps": {
            "corridor_1_gue": summarize_samples(
                list(rates_c1.get("scarcity", {}).get("GroundUser", []))
                + list(rates_c1.get("relative_abundance", {}).get("GroundUser", []))),
            "corridor_1_uav": summarize_samples(
                list(rates_c1.get("scarcity", {}).get("UAV", []))
                + list(rates_c1.get("relative_abundance", {}).get("UAV", []))),
            "corridor_2_gue": summarize_samples(
                list(rates_c2.get("scarcity", {}).get("GroundUser", []))
                + list(rates_c2.get("relative_abundance", {}).get("GroundUser", []))),
            "corridor_2_uav": summarize_samples(
                list(rates_c2.get("scarcity", {}).get("UAV", []))
                + list(rates_c2.get("relative_abundance", {}).get("UAV", []))),
        },
    })

    gue_claims_5 = ctx.get("gue_claims_5")
    uav_claims_5 = ctx.get("uav_claims_5")
    alloc_5 = ctx.get("alloc_5")
    alloc_wf = ctx.get("alloc_wf")
    N_slice_5 = ctx.get("N_slice_5")
    N_slice_wf = ctx.get("N_slice_wf")
    write_json(os.path.join(results_dir, "fig5_prb_allocation.json"), {
        "figure": "fig5_prb_allocation",
        "config": {**cfg, "serving_site_display": 6, "serving_bs_id": 38,
                   "n_slice": N_slice_5, "regime": "relative abundance (hardcoded toy slice)"},
        "users": ["G1","G2","G3","G4","G5","G6","U1","U2","U3","U4"],
        "gue_claims_prb": _to_native(gue_claims_5),
        "uav_claims_prb": _to_native(uav_claims_5),
        "allocated_prb": _to_native(alloc_5),
        "equal_split_prb": float(N_slice_5) / 10.0 if N_slice_5 else None,
        "uav_max_prbs": int(UAV_MAX_PRBS),
    })
    write_json(os.path.join(results_dir, "fig5_water_filling_prb_allocation.json"), {
        "figure": "fig5_water_filling_prb_allocation",
        "config": {**cfg, "serving_site_display": 6, "serving_bs_id": 38,
                   "n_slice": N_slice_wf, "regime": "water-filling (hardcoded toy slice)"},
        "users": ["G1","G2","G3","G4","G5","G6","U1","U2","U3","U4"],
        "gue_claims_prb": _to_native(gue_claims_5),
        "uav_claims_prb": _to_native(uav_claims_5),
        "allocated_prb_water_filling": _to_native(alloc_wf),
        "equal_split_prb": float(N_slice_wf) / 10.0 if N_slice_wf else None,
        "uav_max_prbs": int(UAV_MAX_PRBS),
    })

    R_gue_fig5 = ctx.get("R_gue_fig5")
    R_uav_fig5 = ctx.get("R_uav_fig5")
    write_json(os.path.join(results_dir, "fig4_water_filling_site6_claims_cdf.json"), {
        "figure": "fig4_water_filling_site6_claims_cdf",
        "config": {**cfg, "n_slice": N_slice_wf, "gue_offered_mbps_ref": 5.033},
        "gue_throughput_mbps": _to_native(R_gue_fig5),
        "uav_throughput_mbps": _to_native(R_uav_fig5),
        "gue_claims_prb": _to_native(gue_claims_5),
        "uav_claims_prb": _to_native(uav_claims_5),
        "allocated_prb_water_filling": _to_native(alloc_wf),
    })

    write_json(os.path.join(results_dir, "fig6_baseline_vs_optimized.json"), {
        "figure": "fig6_baseline_vs_optimized",
        "config": cfg,
        "baseline": ctx.get("baseline"),
        "optimized": ctx.get("optimized"),
    })

    delay_ms = ctx.get("DELAY_SWEEP_MS")
    unsat = ctx.get("bs_uav_unsat_matrix")
    all_serving = ctx.get("all_serving_bs", [])
    write_json(os.path.join(results_dir, "fig7_uav_unsatisfied_vs_delay.json"), {
        "figure": "fig7_uav_unsatisfied_vs_delay",
        "config": {**cfg, **serving, "delay_sweep_ms": _to_native(delay_ms),
                   "n_delay_realizations": ctx.get("N_DELAY_REAL"),
                   "r_eval_uav_mbps": (ctx.get("R_EVAL_UAV") or 0) / 1e6},
        "serving_bs_ids": list(all_serving),
        "unsatisfied_uav_pct": _to_native(unsat),
    })

    write_json(os.path.join(results_dir, "fig8_alloc_regimes.json"), {
        "figure": "fig8_alloc_regimes",
        "config": {**cfg, "pedagogical": True, "F_demo": ctx.get("F_demo")},
        "demo_claims_prb": _to_native(ctx.get("demo_claims")),
    })

    write_json(os.path.join(results_dir, "fig9_scarcity_cdf.json"), {
        "figure": "fig9_scarcity_cdf",
        "config": {**cfg, "regime": "scarcity"},
        "throughput_mbps": {
            "gue": summarize_samples(rates_c1.get("scarcity", {}).get("GroundUser", [])),
            "uav": summarize_samples(rates_c1.get("scarcity", {}).get("UAV", [])),
        },
    })
    write_json(os.path.join(results_dir, "fig10_scarcity_prb_allocation.json"), {
        "figure": "fig10_scarcity_prb_allocation",
        "config": {**cfg, "regime": "scarcity", "pedagogical": True},
        "demo_claims_prb": _to_native(ctx.get("demo_claims")),
        "N_b": ctx.get("N_b_10"),
        "F_b": ctx.get("F_b_10"),
        "lambda_star": ctx.get("lam_star_10"),
    })
    write_json(os.path.join(results_dir, "fig11_scarcity_uav_unsatisfied_vs_delay.json"), {
        "figure": "fig11_scarcity_uav_unsatisfied_vs_delay",
        "config": {**cfg, "regime": "scarcity", "delay_sweep_ms": _to_native(delay_ms)},
        "unsatisfied_uav_pct": _to_native(unsat),
    })
    write_json(os.path.join(results_dir, "fig12_relative_abundance_cdf.json"), {
        "figure": "fig12_relative_abundance_cdf",
        "config": {**cfg, "regime": "relative_abundance"},
        "throughput_mbps": {
            "gue": summarize_samples(rates_c1.get("relative_abundance", {}).get("GroundUser", [])),
            "uav": summarize_samples(rates_c1.get("relative_abundance", {}).get("UAV", [])),
        },
    })
    write_json(os.path.join(results_dir, "fig13_relative_abundance_prb_allocation.json"), {
        "figure": "fig13_relative_abundance_prb_allocation",
        "config": {**cfg, "regime": "relative_abundance", "pedagogical": True},
        "demo_claims_prb": _to_native(ctx.get("demo_claims")),
        "N_b": ctx.get("N_b_13"),
        "F_b": ctx.get("F_b_10"),
        "mu_star": ctx.get("mu_star_13"),
    })
    write_json(os.path.join(results_dir, "fig14_relative_abundance_uav_unsatisfied_vs_delay.json"), {
        "figure": "fig14_relative_abundance_uav_unsatisfied_vs_delay",
        "config": {**cfg, "regime": "relative_abundance", "delay_sweep_ms": _to_native(delay_ms)},
        "unsatisfied_uav_pct": _to_native(unsat),
    })
