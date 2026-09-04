"""Simulation of "Analysis of Cellular-Connected UAV Corridor".

Reproduces the system model of the paper, runs the proposed two-stage
alternating optimization (Algorithm 3), and produces the result figures:

  1. Network deployment (19 sites x 3 sectors = 57 BSs + corridors + users)
  2. Convergence of Algorithm 3 (tilt change / association / PRB change)
  3. Optimized vertical tilts per site
  4. CDF of per-user downlink throughput (feasible vs deficit regime)
  5. Per-cell PRB allocation (claims vs WTA allocation vs equal split)
  6. Baseline (theta=0) vs optimized performance
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from config import (
    bs_location, UAV_corridors, UAV_corridor_heights, uav_count, gue_count,
    PRB_BANDWIDTH, PRB_COUNT, UAV_MIN_DOWNLINK_RATE,
    MONTE_CARLO_REALIZATIONS,
)
from func.helper import set_claims, empirical_cdf, calculate_throughput
from classes.bs import BaseStation
from classes.user import GroundUser, UAVcorridor, UAV
from classes.network import Model
from func.model import UMacro
from algo.optimization import two_stage_alternating_optimization
from algo.prb_allocation import prballocation, water_filling_level

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def refresh_state(umac, model):
    """Re-evaluate SINR, claims and PRB allocations at the current tilts."""
    umac.compute_all_sinr()
    set_claims(umac=umac, model=model)
    for bs in umac.basestations:
        prballocation(bs=bs, model=umac, network=model)


def perf_metrics(umac, model):
    gue_rates, uav_rates = [], []
    deficit = 0
    for bs in umac.basestations:
        if model.prbdemand(bs) > PRB_COUNT:
            deficit += 1
        for u in bs.userassociated:
            r = (u.prb * PRB_BANDWIDTH
                 * model.spectralefficiency(bs, u))
            (gue_rates if u.usertype == "GroundUser" else uav_rates).append(r)
    gue_rates, uav_rates = np.array(gue_rates), np.array(uav_rates)
    return {
        "gue_mean_mbps": float(np.mean(gue_rates) / 1e6),
        "gue_median_mbps": float(np.median(gue_rates) / 1e6),
        "uav_mean_mbps": float(np.mean(uav_rates) / 1e6),
        "uav_min_mbps": float(np.min(uav_rates) / 1e6) if len(uav_rates) else 0.0,
        "uav_meet_rmin_pct": float(np.mean(uav_rates >= UAV_MIN_DOWNLINK_RATE) * 100),
        "deficit_cells": deficit,
    }


# ======================================================================
# 1. Deployment (paper Table: 57 BSs, 4 corridors, uniform GUEs in QG)
# ======================================================================
umac = UMacro()
model = Model(model=umac)

for i, loc in enumerate(bs_location):
    umac.addstation(BaseStation(location=loc[:2], id=i, phi=loc[2]))

gues = [GroundUser(id=i) for i in range(1, gue_count + 1)]

for i, (coord, height) in enumerate(zip(UAV_corridors, UAV_corridor_heights)):
    umac.addcorridor(UAVcorridor(height=height, coord=coord, corridorID=i))

uavs = []
uav_id = 1
for corridor in umac.corridors:
    for _ in range(uav_count):
        uavs.append(UAV(corridor=corridor, id=uav_id))
        uav_id += 1

umac.set_users(gues + uavs)
print(f"Deployed {len(umac.basestations)} BSs, {len(gues)} GUEs, "
      f"{len(uavs)} UAVs in {len(umac.corridors)} corridors.")

# Single channel realization shared by baseline, optimization and summary
umac.refresh_channels()

# ------------------- Baseline: theta = 0 (no optimization) ---------------
umac.associate_all()
for bs in umac.basestations:
    bs.theta = 0.0
refresh_state(umac, model)
baseline = perf_metrics(umac, model)
print("\nBaseline (theta=0):", {k: round(v, 3) for k, v in baseline.items()})

# ======================================================================
# 2. Run Algorithm 3 (two-stage alternating optimization)
# ======================================================================
print("\nRunning Algorithm 3 (two-stage alternating optimization) ...")
theta_opt, prb_opt, history = two_stage_alternating_optimization(umac, model)
refresh_state(umac, model)
optimized = perf_metrics(umac, model)

# ======================================================================
# 3. Figures
# ======================================================================

# ---- Fig 1: deployment -------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 9))
for i, loc in enumerate(bs_location):
    x, y = loc[0], loc[1]
    for az in (0, 120, 240):
        dx, dy = 55 * np.cos(np.deg2rad(az)), 55 * np.sin(np.deg2rad(az))
        ax.arrow(x, y, dx, dy, head_width=8, length_includes_head=True,
                 color="tab:red", alpha=0.6)
for corridor in umac.corridors:
    x0, x1, y0, y1 = corridor.coord
    ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                   fill=True, facecolor="tab:green",
                                   alpha=0.10, edgecolor="tab:green",
                                   linewidth=2, zorder=2))
    ax.text((x0 + x1) / 2, y1 + 30, f"Q{corridor.corridorID + 1} "
            f"(h={corridor.height:.0f} m)", ha="center", fontsize=8,
            color="darkgreen")
ax.scatter([u.coord[0] for u in gues], [u.coord[1] for u in gues],
           s=3, color="tab:blue", alpha=0.45, label="GUEs")
ax.scatter([u.coord[0] for u in uavs], [u.coord[1] for u in uavs],
           s=40, marker="x", color="black", label="UAVs")
ax.add_patch(patches.Rectangle((-750, -750), 1500, 1500, fill=False,
                               edgecolor="tab:gray", linestyle="--"))
ax.set_xlim(-1100, 1100)
ax.set_ylim(-1100, 1100)
ax.set_aspect("equal")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_title("Simulated network: 19 sites $\\times$ 3 sectors = 57 BSs, "
             "4 UAV corridors, GUEs uniform in $[-750,750]^2$")
ax.grid(alpha=0.3)
ax.legend(loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig1_system_model.png"), dpi=150)
plt.close(fig)

# ---- Fig 2: Algorithm 3 convergence -------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
r = np.arange(len(history["delta_theta"]))
axes[0].plot(r + 1, np.rad2deg(history["delta_theta"]), "o-")
axes[0].set_xlabel("Outer iteration")
axes[0].set_ylabel(r"$\max_b|\Delta\theta_b|$ (deg)")
axes[0].set_title("Tilt convergence")
axes[0].grid(alpha=0.3)
axes[1].plot(r + 1, history["assoc_switches"], "s-", color="tab:orange")
axes[1].set_xlabel("Outer iteration")
axes[1].set_ylabel("Association switches")
axes[1].set_title("User re-association")
axes[1].grid(alpha=0.3)
axes[2].plot(r + 1, history["delta_prb"], "^-", color="tab:green")
axes[2].set_xlabel("Outer iteration")
axes[2].set_ylabel(r"$\max|\Delta n_e|$")
axes[2].set_title("PRB allocation convergence")
axes[2].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig2_convergence.png"), dpi=150)
plt.close(fig)

# ---- Fig 3: optimized tilts (per site, mean over sectors) ---------------
fig, ax = plt.subplots(figsize=(9, 9))
site_x, site_y, site_tilt = [], [], []
for site in sorted({(bs.location[0], bs.location[1]) for bs in umac.basestations}):
    tilts = [np.rad2deg(bs.theta) for bs in umac.basestations
             if (bs.location[0], bs.location[1]) == site]
    site_x.append(site[0])
    site_y.append(site[1])
    site_tilt.append(float(np.mean(tilts)))
sc = ax.scatter(site_x, site_y, c=site_tilt, s=280, cmap="coolwarm",
                edgecolor="k", linewidth=0.5)
for x, y, t in zip(site_x, site_y, site_tilt):
    ax.text(x, y, f"{t:.0f}", ha="center", va="center", fontsize=6)
for corridor in umac.corridors:
    x0, x1, y0, y1 = corridor.coord
    ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                   fill=False, edgecolor="tab:green",
                                   linewidth=1.5))
plt.colorbar(sc, ax=ax, label=r"$\theta_b$ (deg, $+$ = up-tilt)")
ax.set_xlim(-1250, 1250)
ax.set_ylim(-1250, 1250)
ax.set_aspect("equal")
ax.set_title("Optimized vertical tilts (mean over 3 sectors per site)")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig3_tilts.png"), dpi=150)
plt.close(fig)

# ---- Fig 5: PRB allocation on a representative cell --------------------
# Algorithm 2: in the feasible regime (F_b <= N_b) the allocation is
#   n_a*  = n_a^min                        (UAVs, Eq. 27)
#   n_g*  = max(c_g, nu*)                  (GUEs, Eq. 30)
# i.e. the leftover budget N_b - F_b is water-filled into GUEs, so a GUE
# may legitimately receive MORE PRBs than its claim c_g.
cells = [bs for bs in umac.basestations
         if any(u.usertype == "GroundUser" for u in bs.userassociated)
         and any(u.usertype != "GroundUser" for u in bs.userassociated)]
if not cells:
    cells = sorted(umac.basestations, key=lambda b: b.usercount, reverse=True)
target = max(cells, key=lambda bs: (bs.usercount, bs.guecount))
users = target.userassociated
labels = [f"G{u.ID}" if u.usertype == "GroundUser" else f"U{u.ID}"
          for u in users]
claims = np.array([max(u.claim, 0.0) for u in users])
allocated = np.array([float(u.prb) for u in users])

# Water level nu* for the GUE pool (from Eq. 31, same helper as allocator)
n_a_min = float(sum(u.claim for u in users if u.usertype != "GroundUser"))
nu_star, _ = water_filling_level(
    [c for c, u in zip(claims, users) if u.usertype == "GroundUser"],
    PRB_COUNT - n_a_min)
# Water-filled top-up (only GUEs receive it; UAVs are capped at n_a^min)
surplus = np.array([max(a - c, 0.0) for c, a in zip(claims, allocated)])

equal = PRB_COUNT / max(len(users), 1)
xidx = np.arange(len(users))
width = 0.28
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(xidx - width, claims, width, label="Claimed PRBs $c_e$",
       color="skyblue", edgecolor="black")
ax.bar(xidx, surplus, width, bottom=claims,
       label="Water-filled surplus $n_e-c_e$ (Eq. 30)",
       color="mediumturquoise", edgecolor="black")
ax.bar(xidx, allocated, width, label="Allocated PRBs $n_e$",
       color="none", edgecolor="coral", linewidth=1.4)
ax.bar(xidx + width, [equal] * len(users), width,
       label="Equal split $N_b/|U_b|$", color="gold", edgecolor="black")
# water level line across the GUE slots
gue_x = [xidx[i] - width for i, u in enumerate(users)
         if u.usertype == "GroundUser"]
if gue_x:
    ax.hlines(nu_star, min(gue_x) - width, max(gue_x) + width,
              colors="tab:red", linestyles=":", linewidth=2,
              label=fr"water level $\nu^*$ = {nu_star:.1f}")
ax.set_xticks(xidx)
ax.set_xticklabels(labels, rotation=30 if len(labels) > 8 else 0, fontsize=8)
ax.set_xlabel(f"Users attached to BS {target.ID}")
ax.set_ylabel("PRBs")
ax.set_title(
    f"Per-cell PRB allocation (BS {target.ID}, $N_b$={PRB_COUNT}, "
    f"$F_b$={model.prbdemand(target):.1f})\n"
    f"feasible regime: $n_g^*=\\max(c_g,\\nu^*)$ (Eq. 30), "
    f"$n_a^*=n_a^{{\\min}}$ (Eq. 27)", fontsize=10)
ax.legend(fontsize=8, loc="upper right")
ax.grid(axis="y", linestyle="--", alpha=0.5)
ax.set_ylim(0, max(allocated.max(), equal, nu_star) * 1.35)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig5_prb_allocation.png"), dpi=150)
plt.close(fig)

# ---- Fig 6: baseline vs optimized ---------------------------------------
fig, ax = plt.subplots(figsize=(9, 5))
keys = ["gue_mean_mbps", "uav_mean_mbps", "uav_min_mbps", "uav_meet_rmin_pct"]
labels6 = ["GUE mean\nrate (Mbps)", "UAV mean\nrate (Mbps)",
           "UAV min\nrate (Mbps)", "UAV meeting\n$R_{min}^u$ (%)"]
xpos = np.arange(len(keys))
b0 = [baseline[k] for k in keys]
b1 = [optimized[k] for k in keys]
ax.bar(xpos - 0.19, b0, 0.38, color="tab:gray", label="$\\theta=0$ (baseline)")
ax.bar(xpos + 0.19, b1, 0.38, color="tab:blue", label="Algorithm 3 ($\\theta^*$)")
for i, (v0, v1) in enumerate(zip(b0, b1)):
    ax.text(i - 0.19, v0, f"{v0:.2f}", ha="center", va="bottom", fontsize=8)
    ax.text(i + 0.19, v1, f"{v1:.2f}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(xpos)
ax.set_xticklabels(labels6, fontsize=9)
ax.set_ylabel("Value")
ax.set_title("Algorithm 3 vs no optimization (same channel realization)")
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.5)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig6_baseline_vs_optimized.png"), dpi=150)
plt.close(fig)

# ---- Fig 4: throughput CDF (feasible vs deficit) — last, uses fresh draws
print(f"\nMonte-Carlo CDF with {MONTE_CARLO_REALIZATIONS} realizations ...")
throughput_feasible, throughput_deficit = [], []
for _ in range(MONTE_CARLO_REALIZATIONS):
    umac.refresh_channels()
    umac.compute_all_sinr()
    set_claims(umac=umac, model=model)
    for bs in umac.basestations:
        demand = model.prbdemand(bs)
        prballocation(bs=bs, model=umac, network=model)
        for u in bs.userassociated:
            eta = model.spectralefficiency(bs, u)
            rate = calculate_throughput([u.prb], [eta], PRB_BANDWIDTH)[0]
            (throughput_feasible if demand <= PRB_COUNT
             else throughput_deficit).append(rate)

x_f, y_f = empirical_cdf(throughput_feasible)
x_d, y_d = empirical_cdf(throughput_deficit)
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(x_f / 1e6, y_f, "--", linewidth=2, color="tab:blue",
        label=r"$F_b \leq N_b$ (feasible)")
ax.plot(x_d / 1e6, y_d, "-", linewidth=2, color="tab:red",
        label=r"$F_b > N_b$ (deficit)")
ax.set_xlabel("User downlink throughput (Mbps)")
ax.set_ylabel("CDF")
ax.set_title(f"CDF of user throughput "
             f"({MONTE_CARLO_REALIZATIONS} channel realizations)")
ax.grid(alpha=0.3)
ax.legend()
ax.set_xlim(left=0)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig4_throughput_cdf.png"), dpi=150)
plt.close(fig)

# ======================================================================
# 4. Summary
# ======================================================================
summary = {
    "n_bs": len(umac.basestations),
    "n_gue": len(gues),
    "n_uav": len(uavs),
    "corridors": UAV_corridors,
    "corridor_heights": UAV_corridor_heights,
    "prb_bandwidth_hz": PRB_BANDWIDTH,
    "n_b": PRB_COUNT,
    "uav_min_rate_mbps": UAV_MIN_DOWNLINK_RATE / 1e6,
    "opt_outer_iterations": len(history["delta_theta"]),
    "final_delta_theta_deg": float(np.rad2deg(history["delta_theta"][-1])),
    "final_assoc_switches": int(history["assoc_switches"][-1]),
    "final_delta_prb": float(history["delta_prb"][-1]),
    "baseline": baseline,
    "optimized": optimized,
    "mc_realizations": MONTE_CARLO_REALIZATIONS,
    "mc_feasible_points": int(len(throughput_feasible)),
    "mc_deficit_points": int(len(throughput_deficit)),
    "mc_mean_feasible_mbps": float(np.mean(throughput_feasible) / 1e6),
    "mc_mean_deficit_mbps": float(np.mean(throughput_deficit) / 1e6),
    "tilt_deg_min": float(np.min(np.rad2deg([bs.theta for bs in umac.basestations]))),
    "tilt_deg_max": float(np.max(np.rad2deg([bs.theta for bs in umac.basestations]))),
    "tilt_deg_mean": float(np.mean(np.rad2deg([bs.theta for bs in umac.basestations]))),
}
with open(os.path.join(RESULTS_DIR, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("\n==================== SUMMARY ====================")
for k, v in summary.items():
    if isinstance(v, dict):
        print(f"{k}: { {kk: round(vv, 3) for kk, vv in v.items()} }")
    else:
        print(f"{k:36s}: {v}")
print("=================================================")
print(f"\nFigures saved to: {RESULTS_DIR}")
