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
    GUE_PER_SITE, GUE_CLUSTER_RADIUS, sample_gue_coords, sample_uav_coords,
    uav_pool_indices,
    UAV_POOL_MAX, PRB_BANDWIDTH, PRB_COUNT, UAV_MIN_DOWNLINK_RATE, D_CELL,
    MONTE_CARLO_REALIZATIONS,
)
from func.helper import set_claims, empirical_cdf, calculate_throughput
from classes.bs import BaseStation
from classes.user import GroundUser, UAVcorridor, UAV
from classes.network import Model
from func.model import UMacro
from algo.optimization import two_stage_alternating_optimization
from algo.prb_allocation import prballocation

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


def build_network(uavs_per_corridor, gue_coords=None, uav_coords=None):
    """Build a fresh deployment: 57 BSs, 4 corridors,
    GUE_PER_SITE=50 GUEs in a 250 m disk around each site, and
    `uavs_per_corridor` UAVs per corridor (taken from the first positions of
    a fixed per-corridor pool, so the 10-UAV network contains the 3-UAV one).

    Pass gue_coords/uav_coords to share the exact same deployment between
    networks (used for the 3- vs 10-UAV/corridor comparison).
    """
    u = UMacro()
    m = Model(model=u)
    for i, loc in enumerate(bs_location):
        u.addstation(BaseStation(location=loc[:2], id=i, phi=loc[2]))
    if gue_coords is None:
        gue_coords = sample_gue_coords()
    if uav_coords is None:
        uav_coords = sample_uav_coords()
    g = [GroundUser(id=i, coord=c) for i, c in enumerate(gue_coords, 1)]
    for i, (coord, height) in enumerate(zip(UAV_corridors,
                                            UAV_corridor_heights)):
        u.addcorridor(UAVcorridor(height=height, coord=coord, corridorID=i))
    v = []
    vid = 1
    for cid, corridor in enumerate(u.corridors):
        for k in uav_pool_indices(uavs_per_corridor):
            v.append(UAV(corridor=corridor, id=vid,
                         coord=uav_coords[cid][k]))
            vid += 1
    u.set_users(g + v)
    return u, m, g, v


# ======================================================================
# 1. Deployment: 57 BSs, 4 corridors, 50 GUEs scattered in a 250 m disk
#    around each of the 19 site locations (instead of uniform over QG)
# ======================================================================
GUE_COORDS = sample_gue_coords()
UAV_COORDS = sample_uav_coords()
umac, model, gues, uavs = build_network(uav_count, GUE_COORDS, UAV_COORDS)
print(f"Deployed {len(umac.basestations)} BSs, {len(gues)} GUEs "
      f"({GUE_PER_SITE} per site in a {GUE_CLUSTER_RADIUS:.0f} m disk), "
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
           s=60, marker="^", facecolor="gold", edgecolor="black",
           linewidth=0.8, zorder=4, label=f"UAVs ({uav_count} per corridor)")
for u in uavs:
    ax.annotate(str(u.ID), (u.coord[0], u.coord[1]),
                xytext=(6, 2), textcoords="offset points", fontsize=6,
                zorder=5)
ax.add_patch(patches.Rectangle((-750, -750), 1500, 1500, fill=False,
                               edgecolor="tab:gray", linestyle="--"))
ax.text(-740, 770, "paper region $Q_G$", color="tab:gray", fontsize=8)
ax.set_xlim(-1300, 1300)
ax.set_ylim(-1300, 1300)
ax.set_aspect("equal")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_title("Simulated network: 19 sites $\\times$ 3 sectors = 57 BSs, "
             "4 UAV corridors, "
             f"{GUE_PER_SITE} GUEs around each site "
             f"({GUE_CLUSTER_RADIUS:.0f} m disk)")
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
cells = [bs for bs in umac.basestations
         if any(u.usertype == "GroundUser" for u in bs.userassociated)
         and any(u.usertype != "GroundUser" for u in bs.userassociated)]
if not cells:
    cells = sorted(umac.basestations, key=lambda b: b.usercount, reverse=True)
target = max(cells, key=lambda bs: (bs.usercount, bs.guecount))
users = target.userassociated
labels = [f"G{u.ID}" if u.usertype == "GroundUser" else f"U{u.ID}"
          for u in users]
claims = [max(u.claim, 0.0) for u in users]
allocated = [float(u.prb) for u in users]
equal = PRB_COUNT / max(len(users), 1)
xidx = np.arange(len(users))
width = 0.28
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(xidx - width, claims, width, label="Claimed PRBs $c_e$",
       color="skyblue", edgecolor="black")
ax.bar(xidx, allocated, width, label="Allocated PRBs $n_e$",
       color="coral", edgecolor="black")
ax.bar(xidx + width, [equal] * len(users), width,
       label="Equal split $N_b/|U_b|$", color="gold", edgecolor="black")
ax.set_xticks(xidx)
ax.set_xticklabels(labels, rotation=30 if len(labels) > 8 else 0, fontsize=8)
ax.set_xlabel(f"Users attached to BS {target.ID}")
ax.set_ylabel("PRBs")
ax.set_title(f"Per-cell PRB allocation (BS {target.ID}, $N_b$={PRB_COUNT}, "
             f"$F_b$={model.prbdemand(target):.1f})")
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.5)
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

# ---- Fig 8: Algorithm 2 regimes - water-filling vs weighted-Talmud ------
# Reports the two PRB-allocation regimes defined in the paper and the
# weighted-Talmud rule: water-filling for F_b <= N_b (Eqs. 30-31), and the
# weighted Talmud allocation for F_b > N_b (Eqs. 33-34: scarcity when
# N_b <= F_b/2, relative-abundance otherwise).  prballocation() remains
# the operative allocator; algo2_scenario() below re-derives the regime
# and its tuning parameter (nu* / lambda* / mu*) for reporting only.

def algo2_scenario(bs):
    """Mirror of Algorithm 2 for one cell -> (x_e, regime, F_b, params)."""
    users = bs.userassociated
    if not users:
        return np.zeros(0), "feasible", 0.0, {}
    claims = np.array([max(u.claim, 0.0) for u in users])
    weights = np.array([float(u.priority) for u in users])
    F_b = float(claims.sum())
    N_b = float(umac.prbcount)
    x = np.zeros(len(users))
    params = {}
    if F_b <= N_b:
        # Regime 1: water-filling (Eqs. 30-31). UAV claims are n_a^min
        # (Eq. 27) and are granted fully; the leftover is water-filled
        # into the GUEs up to the common level nu*.
        is_uav = np.array([u.usertype != "GroundUser" for u in users])
        n_tilde = N_b - float(claims[is_uav].sum())
        cg = claims[~is_uav]
        nu_star = 0.0
        if len(cg) > 0:
            cs = np.sort(cg)
            for k in range(1, len(cs) + 1):
                nu_k = (n_tilde - cs[k:].sum()) / k
                if cs[k - 1] <= nu_k:
                    nu_star = nu_k
            x[~is_uav] = np.maximum(cg, nu_star)
            params["nu_star"] = nu_star
        x[is_uav] = claims[is_uav]
        regime = "feasible"
    elif N_b <= F_b / 2.0:
        # Regime 2a: weighted-Talmud scarcity phase (Eq. 33)
        hi0 = float(np.max(claims / (2.0 * weights)))
        lo, hi = 0.0, hi0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if np.minimum(claims / 2.0, mid * weights).sum() < N_b:
                lo = mid
            else:
                hi = mid
        lam = 0.5 * (lo + hi)
        x = np.minimum(claims / 2.0, lam * weights)
        params["lambda"] = lam
        regime = "scarcity"
    else:
        # Regime 2b: weighted-Talmud relative-abundance phase (Eq. 34)
        target = F_b - N_b
        hi0 = float(np.max(claims / (2.0 * weights)))
        lo, hi = 0.0, hi0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if np.minimum(claims / 2.0, mid / weights).sum() < target:
                lo = mid
            else:
                hi = mid
        mu = 0.5 * (lo + hi)
        x = claims - np.minimum(claims / 2.0, mu / weights)
        params["mu"] = mu
        regime = "relative_abundance"
    return x, regime, F_b, params

regime_order = ["feasible", "scarcity", "relative_abundance"]
regime_labels = {
    "feasible": r"$F_b \leq N_b$",
    "scarcity": r"$F_b > N_b,\; N_b \leq F_b/2$",
    "relative_abundance": r"$F_b > N_b,\; N_b > F_b/2$",
}

regime_cells = {r: [] for r in regime_order}
regime_stats = {r: dict(cells=0, f_sum=0.0, c_sum=0.0,
                        gue_rate=[], uav_rate=[])
                for r in regime_order}
for bs in umac.basestations:
    if not bs.userassociated:
        continue
    _, regime, F_b, _ = algo2_scenario(bs)
    regime_cells[regime].append(bs)
    st = regime_stats[regime]
    st["cells"] += 1
    st["f_sum"] += F_b
    st["c_sum"] += float(sum(u.claim for u in bs.userassociated))
    for u in bs.userassociated:
        rate = u.prb * PRB_BANDWIDTH * model.spectralefficiency(bs, u)
        if u.usertype != "GroundUser":
            st["uav_rate"].append(rate)
        else:
            st["gue_rate"].append(rate)

regime_results = {}
for r in regime_order:
    st = regime_stats[r]
    uav_arr = np.array(st["uav_rate"]) if st["uav_rate"] else np.array([-1.0])
    regime_results[r] = {
        "cells": st["cells"],
        "mean_F_b": st["f_sum"] / max(st["cells"], 1),
        # sum(n_e)/sum(c_e): >100% in the feasible regime because the
        # water-filling surplus is granted; <100% in the Talmudic
        # deficit regimes.
        "sum_n_over_sum_c_pct": (100.0 * sum(u.prb for bs in regime_cells[r]
                                             for u in bs.userassociated)
                                 / st["c_sum"] if st["c_sum"] > 0 else 0.0),
        "mean_gue_rate_mbps": float(np.mean(st["gue_rate"]) / 1e6
                                    if st["gue_rate"] else 0.0),
        "mean_uav_rate_mbps": float(np.mean(uav_arr) / 1e6),
        "uav_meet_rmin_pct": float(
            100.0 * np.mean(uav_arr >= UAV_MIN_DOWNLINK_RATE)
            if len(uav_arr) else 0.0),
    }

# ---- Fig 8: 2x2 panels ------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
colors = {"feasible": "tab:blue", "scarcity": "tab:red",
          "relative_abundance": "tab:orange"}

# (a) Regime distribution across cells
ax = axes[0][0]
counts = [regime_stats[r]["cells"] for r in regime_order]
bars = ax.barh(np.arange(len(regime_order))[::-1], counts,
               color=[colors[r] for r in regime_order], edgecolor="black")
ax.set_yticks(np.arange(len(regime_order))[::-1])
ax.set_yticklabels([regime_labels[r] for r in regime_order], fontsize=9)
ax.set_xlabel("Cells (out of active cells)")
ax.set_title("(a) Cells per allocation regime at $\\theta^*$")
for bar, c in zip(bars, counts):
    ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2,
            f"{c}", va="center", fontsize=9)
ax.set_xlim(0, max(counts) * 1.2)
ax.grid(axis="x", alpha=0.3)


def _panel(ax, bs, regime, params, title):
    users = bs.userassociated
    labels = [f"G{u.ID}" if u.usertype == "GroundUser" else f"U{u.ID}"
              for u in users]
    claims = np.array([max(u.claim, 0.0) for u in users])
    half = claims / 2.0
    alloc = np.array([float(u.prb) for u in users])
    xidx = np.arange(len(users))
    wdt = 0.30
    ax.bar(xidx - wdt, claims, wdt, label="Claim $c_e$",
           color="skyblue", edgecolor="black")
    ax.bar(xidx, half, wdt, label="Half-claim $c_e/2$",
           color="#dddddd", edgecolor="gray", hatch="//")
    ax.bar(xidx + wdt, alloc, wdt, label="Allocated $n_e$",
           color="coral", edgecolor="black")
    ax.set_xticks(xidx)
    ax.set_xticklabels(labels, rotation=30 if len(labels) > 8 else 0,
                       fontsize=7)
    ax.set_ylabel("PRBs")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(axis="y", alpha=0.3)


# (b) feasible example, (c) scarcity example, (d) relative-abundance
ex = {}
for r in regime_order:
    if regime_cells[r]:
        ex[r] = max(regime_cells[r], key=lambda b: b.usercount)
for r, target in [("feasible", "feasible"), ("scarcity", "scarcity"),
                  ("relative_abundance", "relative_abundance")]:
    if r not in ex:
        continue
    bs = ex[r]
    _, _, F_b, params = algo2_scenario(bs)
    extra = ""
    if "nu_star" in params:
        extra = fr", $\nu^*$={params['nu_star']:.1f}"
    elif "lambda" in params:
        extra = fr", $\lambda^*$={params['lambda']:.3f}"
    elif "mu" in params:
        extra = fr", $\mu^*$={params['mu']:.3f}"
    title = (f"({ 'b' if r == 'feasible' else ('c' if r == 'scarcity' else 'd')}) "
             + f"{regime_labels[r]} - BS {bs.ID}, "
             f"$F_b$={F_b:.0f}, $N_b$={PRB_COUNT}{extra}")
    _panel(axes[0][1] if r == "feasible" else
           (axes[1][0] if r == "scarcity" else axes[1][1]),
           bs, r, params, title)

fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig8_alloc_regimes.png"), dpi=150)
plt.close(fig)

print("\nAllocation regimes at theta* (Talmudic approach, Algorithm 2):")
for r in regime_order:
    st = regime_results[r]
    print(f"  {regime_labels[r]:34s} cells={st['cells']:3d}  "
          f"mean F_b={st['mean_F_b']:7.1f}  "
          f"sum(n_e)/sum(c_e)={st['sum_n_over_sum_c_pct']:6.1f}%  "
          f"UAV meet Rmin={st['uav_meet_rmin_pct']:5.1f}%")

# ---- Fig 7: % UAVs below R_min vs cell delay deadline --------------------
# The delay requirement D_cell enters the model only through the GUE
# minimum PRB reservation N_b^GUE,min (Eq. 14 -> Eq. 15); the tilt stage
# (Eqs. 22-25) does not depend on it.  So we keep the optimized tilts
# theta* and re-evaluate claims + Algorithm 2 for every deadline.
# The same sweep is restricted to each PRB regime (Fig 11: scarcity,
# Fig 14: relative abundance), i.e. only UAVs in cells whose F_b falls
# in that regime are counted.
print("\nSweeping cell-delay deadline (UAV unsatisfaction) ...")
DELAY_SWEEP_MS = [5, 10, 20, 30, 40, 50, 60, 80, 100, 125, 150, 200]
N_DELAY_REAL = 100
theta0 = {bs.ID: 0.0 for bs in umac.basestations}
theta_star = {bs.ID: bs.theta for bs in umac.basestations}

DELAY_REGIMES = ["all", "scarcity", "relative_abundance"]


def _regime_of(demand):
    if demand <= PRB_COUNT:
        return "feasible"
    if PRB_COUNT <= demand / 2.0:
        return "scarcity"
    return "relative_abundance"


def assign_uav_regimes(umac, model, uavs, theta_ref_map):
    """Assign each UAV to a scenario at the reference point (theta_ref, D_CELL).

    The reference tilts are chosen per regime (see SCEN_REF): scarcity at
    theta=0 (where the corridor cells are scarcity), relative-abundance at
    theta* (where they are relative).  Deficit-majority vote over
    N_DELAY_REAL channel draws: only deficit realizations vote, and
    scarcity wins ties over relative-abundance.
    """
    for bs in umac.basestations:
        bs.theta = theta_ref_map[bs.ID]
        bs.delay = D_CELL
    uav_regime_count = {}
    for _ in range(N_DELAY_REAL):
        umac.refresh_channels()
        umac.associate_all()
        umac.compute_all_sinr()
        set_claims(umac=umac, model=model)
        for bs in umac.basestations:
            reg = _regime_of(model.prbdemand(bs))
            for u in bs.userassociated:
                if u.usertype != "GroundUser":
                    cnt = uav_regime_count.setdefault(
                        id(u), {"feasible": 0, "scarcity": 0,
                                "relative_abundance": 0})
                    cnt[reg] += 1
    scenario_ids = {"scarcity": set(), "relative_abundance": set()}
    for u in uavs:
        cnt = uav_regime_count.get(id(u), {})
        # Deficit-majority vote: only deficit (scarcity / relative-abundance)
        # realizations vote; a UAV whose cell is feasible in a particular
        # draw contributes no vote.  Scarcity wins ties over relative.
        nonfeas = {k: cnt.get(k, 0)
                   for k in ("scarcity", "relative_abundance")}
        nonfeas = {k: c for k, c in nonfeas.items() if c > 0}
        if not nonfeas:
            continue
        best = max(nonfeas, key=lambda k: (nonfeas[k], k == "scarcity"))
        scenario_ids[best].add(id(u))
    return scenario_ids


def uav_unsatisfied_stats(umac, model, theta_map, delay_s, scenario_uav_ids):
    """% of UAVs below R_min^u at theta, D_cell, overall and per regime.

    "Per regime" uses the FIXED scenario UAV sets assigned at the regime's
    reference point (scarcity: theta=0, D_cell; relative-abundance: theta*,
    D_cell) via assign_uav_regimes().  The delay sweep then evaluates
    exactly those UAVs, so the baseline and optimized curves are comparable
    and the scenario membership cannot flip between delay points.
    """
    for bs in umac.basestations:
        bs.theta = theta_map[bs.ID]
        bs.delay = delay_s
    fail = {r: 0 for r in DELAY_REGIMES}
    total = {r: 0 for r in DELAY_REGIMES}
    for _ in range(N_DELAY_REAL):
        umac.refresh_channels()
        umac.associate_all()
        umac.compute_all_sinr()
        set_claims(umac=umac, model=model)
        for bs in umac.basestations:
            prballocation(bs=bs, model=umac, network=model)
            for u in bs.userassociated:
                if u.usertype != "GroundUser":
                    rate = (u.prb * PRB_BANDWIDTH
                            * model.spectralefficiency(bs, u))
                    for r in ("all", "scarcity", "relative_abundance"):
                        if r == "all" or id(u) in scenario_uav_ids[r]:
                            total[r] += 1
                            if rate < UAV_MIN_DOWNLINK_RATE:
                                fail[r] += 1
    # NaN (not 0 %) when the regime holds no UAV of the fixed scenario set
    return {r: (100.0 * fail[r] / total[r] if total[r] else float('nan'))
            for r in DELAY_REGIMES}


def delay_sweep(umac, model, theta0_map, theta_star_map, scenario_uav_ids):
    """Run the delay-deadline sweep for one network; returns baseline/opt stats."""
    stat_base = [uav_unsatisfied_stats(umac, model, theta0_map, d / 1e3,
                                       scenario_uav_ids)
                 for d in DELAY_SWEEP_MS]
    stat_opt = [uav_unsatisfied_stats(umac, model, theta_star_map, d / 1e3,
                                      scenario_uav_ids)
                for d in DELAY_SWEEP_MS]
    return stat_base, stat_opt


# --- primary network (uav_count per corridor) ----------------------------
# Scenario UAV sets, fixed at the reference where each regime's cells serve
# the corridor UAVs: scarcity at theta=0, relative-abundance at theta*.
print(f"Scenario UAV membership (scarcity @ theta=0, "
      f"relative @ theta*) at D_cell: ", end="")
scenario_uav_ids = {
    "scarcity": assign_uav_regimes(umac, model, uavs, theta0)["scarcity"],
    "relative_abundance": assign_uav_regimes(
        umac, model, uavs, theta_star)["relative_abundance"],
}
print(f"scarcity={len(scenario_uav_ids['scarcity'])}, "
      f"relative_abundance={len(scenario_uav_ids['relative_abundance'])}")

stat_baseline, stat_optimized = delay_sweep(umac, model, theta0, theta_star,
                                            scenario_uav_ids)
unsat_baseline = [s["all"] for s in stat_baseline]
unsat_optimized = [s["all"] for s in stat_optimized]

for bs in umac.basestations:           # restore optimized configuration
    bs.theta = theta_star[bs.ID]
    bs.delay = D_CELL


def plot_unsatisfaction_vs_delay(ax, base_vals, opt_vals, title,
                                 extra_series=None):
    """Fig-7 style: % UAVs below R_min^u vs delay deadline (D_cell).

    extra_series: optional list of (values, style_kwargs, label) lines that
    are drawn in the same style after the two baseline curves.
    """
    ax.plot(DELAY_SWEEP_MS, base_vals, "s--", color="tab:gray",
            linewidth=2, label=r"$\theta=0$ (baseline)")
    ax.plot(DELAY_SWEEP_MS, opt_vals, "o-", color="tab:blue",
            linewidth=2, label=r"Algorithm 3 ($\theta^*$)")
    if extra_series:
        for vals, style, label in extra_series:
            if np.all(np.isnan(vals)):
                # regime empty for this network: keep the legend entry but
                # state that explicitly instead of drawing a fake 0 % line
                ax.plot([], [], linewidth=2, **style,
                        label=label + "\n(no UAV in this regime)")
                continue
            ax.plot(DELAY_SWEEP_MS, vals, linewidth=2, label=label, **style)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel(r"Delay deadline $D_{cell}$ (ms) — max delay a UAV can afford")
    ax.set_ylabel(r"UAVs below $R_{min}^u$ (%)")
    ax.set_title(title)
    ax.set_xticks(DELAY_SWEEP_MS)
    ax.set_xticklabels(DELAY_SWEEP_MS, rotation=45, fontsize=8)
    ax.set_ylim(-2, 102)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


fig, ax = plt.subplots(figsize=(8, 5))
plot_unsatisfaction_vs_delay(
    ax, unsat_baseline, unsat_optimized,
    f"Unsatisfied UAVs vs cell delay deadline "
    f"($R_{{min}}^u$={UAV_MIN_DOWNLINK_RATE/1e6:.0f} Mbps, "
    f"{N_DELAY_REAL} realizations per point)")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig7_uav_unsatisfied_vs_delay.png"),
            dpi=150)
plt.close(fig)
# The regime of a cell (feasible vs Talmudic relative-abundance) depends on
# the channel draw through the claims; a given draw usually places the only
# mixed cell (BS 12: 1 GUE + 4 UAVs) in ONE regime.  We therefore search
# each scenario independently and snapshot its representative cell's PRB
# data as soon as a suitable draw is found.
scen_order = ["scarcity", "relative_abundance"]
scen_data = {}   # scenario -> snapshot of its representative cell


def _snapshot_scenario(r, max_draws=120):
    """Best representative cell of regime r over max_draws channel draws.

    Ranks candidate cells by (number of UAVs, total users), so a cell that
    actually carries corridor UAVs is preferred; falls back to GUE-only
    cells so the regime can still be demonstrated (e.g. a theta* scarcity
    cell without UAVs).
    """
    best, best_key = None, (-1, -1)
    for _ in range(max_draws):
        umac.refresh_channels()
        umac.associate_all()
        umac.compute_all_sinr()
        set_claims(umac=umac, model=model)
        for bs in umac.basestations:
            prballocation(bs=bs, model=umac, network=model)
        # Any non-empty cell qualifies (UAV-only cells included: at theta*
        # the corridor UAVs are served by GUE-free feasible/relative cells).
        cands = [bs for bs in umac.basestations
                 if algo2_scenario(bs)[1] == r and bs.usercount > 0]
        if not cands:
            continue
        bs = max(cands, key=lambda b: (b.usercount - b.guecount, b.usercount))
        key = (bs.usercount - bs.guecount, bs.usercount)
        if key > best_key:
            best_key = key
            _, _, F_b, params = algo2_scenario(bs)
            users = bs.userassociated
            best = {
                "bs_id": bs.ID,
                "F_b": float(F_b),
                "gue": bs.guecount,
                "uav": bs.usercount - bs.guecount,
                "labels": [f"G{u.ID}" if u.usertype == "GroundUser"
                           else f"U{u.ID}" for u in users],
                "claims": [max(float(u.claim), 0.0) for u in users],
                "half": [max(float(u.claim), 0.0) / 2.0 for u in users],
                "alloc": [float(u.prb) for u in users],
                "params": params,
            }
    return best


# Per-scenario demonstration.  Each Talmud regime is studied at the
# reference state where its cells actually serve the corridor UAVs (with
# 50 GUEs clustered around each site, the theta* scarcity cells are
# GUE-only, while theta=0 pushes the corridor cells into scarcity):
#   scarcity          -> reference theta = 0     (baseline deployment)
#   relative-abundance -> reference theta = theta* (optimized deployment)
# UAVs are assigned to a regime by deficit-majority vote at that reference.
def scenario_monte_carlo(umac, model, n_realizations):
    """Per-regime rates / UAV metrics at the current tilt/delay state."""
    rates = {r: {"GroundUser": [], "UAV": []} for r in
             ["feasible", "scarcity", "relative_abundance"]}
    uav = {r: {"claim_sum": 0.0, "alloc_sum": 0.0, "alloc_total": 0.0,
               "n_uav": 0, "n_full_claim": 0, "n_meet_rmin": 0}
           for r in ["feasible", "scarcity", "relative_abundance"]}
    for _ in range(n_realizations):
        umac.refresh_channels()
        umac.compute_all_sinr()
        set_claims(umac=umac, model=model)
        for bs in umac.basestations:
            demand = model.prbdemand(bs)
            prballocation(bs=bs, model=umac, network=model)
            if demand <= PRB_COUNT:
                reg = "feasible"
            elif PRB_COUNT <= demand / 2.0:
                reg = "scarcity"
            else:
                reg = "relative_abundance"
            for u in bs.userassociated:
                eta = model.spectralefficiency(bs, u)
                rate = calculate_throughput([u.prb], [eta], PRB_BANDWIDTH)[0]
                rates[reg][u.usertype].append(rate)
                su = uav[reg]
                su["alloc_total"] += u.prb
                if u.usertype != "GroundUser":
                    su["claim_sum"] += u.claim
                    su["alloc_sum"] += u.prb
                    su["n_uav"] += 1
                    if u.prb >= u.claim - 1e-9:
                        su["n_full_claim"] += 1
                    if rate >= UAV_MIN_DOWNLINK_RATE:
                        su["n_meet_rmin"] += 1
    return rates, uav


SCEN_REF = {"scarcity": theta0, "relative_abundance": theta_star}
scen_data = {}
scen_rates = {}
scen_uav = {}
for r in scen_order:
    ref = SCEN_REF[r]
    for bs in umac.basestations:
        bs.theta = ref[bs.ID]
        bs.delay = D_CELL
    scen_data[r] = _snapshot_scenario(r)
    if scen_data[r] is not None:
        d = scen_data[r]
        ref_label = "$\\theta=0$" if r == "scarcity" else "$\\theta^*$"
        print(f"Scenario '{r}' representative cell: BS {d['bs_id']} "
              f"(reference {ref_label}, F_b={d['F_b']:.1f}, "
              f"{d['gue']} GUEs, {d['uav']} UAVs)")
    print(f"Monte-Carlo CDF ({r}, reference "
          f"{'theta=0' if r == 'scarcity' else 'theta*'}) with "
          f"{MONTE_CARLO_REALIZATIONS} realizations ...")
    all_rates, all_uav = scenario_monte_carlo(umac, model,
                                              MONTE_CARLO_REALIZATIONS)
    scen_rates[r] = all_rates[r]
    scen_uav[r] = all_uav[r]

# Back to the optimized configuration for Fig 4 / Fig 8 (theta* regimes)
for bs in umac.basestations:
    bs.theta = theta_star[bs.ID]
    bs.delay = D_CELL

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(DELAY_SWEEP_MS, unsat_baseline, "s--", color="tab:gray",
        linewidth=2, label=r"$\theta=0$ (baseline)")
ax.plot(DELAY_SWEEP_MS, unsat_optimized, "o-", color="tab:blue",
        linewidth=2, label=r"Algorithm 3 ($\theta^*$)")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xlabel(r"Delay deadline $D_{cell}$ (ms) — max delay a UAV can afford")
ax.set_ylabel(r"UAVs below $R_{min}^u$ (%)")
ax.set_title(f"Unsatisfied UAVs vs cell delay deadline "
             f"($R_{{min}}^u$={UAV_MIN_DOWNLINK_RATE/1e6:.0f} Mbps, "
             f"{N_DELAY_REAL} realizations per point)")
ax.set_xticks(DELAY_SWEEP_MS)
ax.set_xticklabels(DELAY_SWEEP_MS, rotation=45, fontsize=8)
ax.set_ylim(-2, 102)
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig7_uav_unsatisfied_vs_delay.png"),
            dpi=150)
plt.close(fig)

# ---- Fig 4: throughput CDF per user type (feasible vs deficit) ----------
# One CDF per (user type x PRB regime): GUE/UAV x {F_b <= N_b, F_b > N_b},
# evaluated at the optimized tilts theta* (as in Fig 8).
print(f"\nMonte-Carlo CDF at theta* with {MONTE_CARLO_REALIZATIONS} realizations ...")
mc_rates = {"feasible": {"GroundUser": [], "UAV": []},
            "deficit": {"GroundUser": [], "UAV": []}}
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
            bucket = "feasible" if demand <= PRB_COUNT else "deficit"
            mc_rates[bucket][u.usertype].append(rate)

fig, ax = plt.subplots(figsize=(8, 5))
cdf_styles = {
    ("GroundUser", "feasible"): dict(color="tab:blue", linestyle="--",
                                     label="GUE, $F_b \\leq N_b$"),
    ("GroundUser", "deficit"): dict(color="tab:blue", linestyle="-",
                                    label="GUE, $F_b > N_b$"),
    ("UAV", "feasible"): dict(color="tab:red", linestyle="--",
                              label="UAV, $F_b \\leq N_b$"),
    ("UAV", "deficit"): dict(color="tab:red", linestyle="-",
                             label="UAV, $F_b > N_b$"),
}
for (utype, bucket), style in cdf_styles.items():
    data = mc_rates[bucket][utype]
    if data:
        x, y = empirical_cdf(data)
        ax.plot(np.asarray(x) / 1e6, y, linewidth=2, **style)
ax.set_xlabel("User downlink throughput (Mbps)")
ax.set_ylabel("CDF")
ax.set_title(f"CDF of downlink throughput per user type and PRB regime "
             f"({MONTE_CARLO_REALIZATIONS} channel realizations)")
ax.grid(alpha=0.3)
ax.legend()
ax.set_xlim(left=0)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig4_throughput_cdf.png"), dpi=150)
plt.close(fig)

# ======================================================================
# 5. Scenario demonstration (individual figures per scenario)
#    A) F_b > N_b, N_b <= F_b/2 : weighted-Talmud scarcity       (Eq. 33)
#    B) F_b > N_b, N_b > F_b/2  : weighted-Talmud relative abundance (Eq. 34)
#    Each scenario gets its own CDF, PRB-allocation and UAV-percentage
#    figure (figs 9-11 for scarcity, figs 12-14 for relative abundance).
# ======================================================================
SCEN_NICE = {
    "scarcity": ("A", r"$F_b > N_b$, $N_b \leq F_b/2$ (Talmud scarcity)"),
    "relative_abundance": ("B", r"$F_b > N_b$, $N_b > F_b/2$ (Talmud rel.-abundance)"),
}
SCEN_PREFIX = {
    "scarcity": "scarcity",
    "relative_abundance": "relative_abundance",
}
SCEN_FIG_BASE = {
    "scarcity": 9,               # fig9 cdf, fig10 prb, fig11 uav
    "relative_abundance": 12,    # fig12 cdf, fig13 prb, fig14 uav
}

# ---- fig {base}: individual throughput CDF per scenario ------------------
# (drawn below, after the 10-UAV/corridor scenario CDFs are computed)

# ---- fig {base+1}: individual PRB allocation per scenario -----------------
for r in scen_order:
    d = scen_data[r]
    claims = np.array(d["claims"])
    half = np.array(d["half"])
    alloc = np.array(d["alloc"])
    xidx = np.arange(len(claims))
    wdt = 0.30
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(xidx - wdt, claims, wdt, label="Claim $c_e$",
           color="skyblue", edgecolor="black")
    ax.bar(xidx, half, wdt, label="Half-claim $c_e/2$",
           color="#dddddd", edgecolor="gray", hatch="//")
    ax.bar(xidx + wdt, alloc, wdt, label="Allocated $n_e$",
           color="coral", edgecolor="black")
    params = d["params"]
    extra = (fr", $\nu^*$={params['nu_star']:.1f}" if "nu_star" in params
             else (fr", $\lambda^*$={params['lambda']:.3f}"
                   if "lambda" in params
                   else fr", $\mu^*$={params['mu']:.3f}"))
    ax.set_xticks(xidx)
    ax.set_xticklabels(d["labels"], rotation=30 if len(d["labels"]) > 8 else 0,
                       fontsize=7)
    ax.set_ylabel("PRBs")
    ax.set_title(f"({SCEN_NICE[r][0]}) BS {d['bs_id']}: {SCEN_NICE[r][1]}\n"
                 f"$F_b$={d['F_b']:.0f}, $N_b$={PRB_COUNT}{extra}", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(
        RESULTS_DIR,
        f"fig{SCEN_FIG_BASE[r] + 1}_{SCEN_PREFIX[r]}_prb_allocation.png"),
        dpi=150)
    plt.close(fig)

# ---- fig {base+2}: UAV unsatisfaction vs delay deadline (Fig-7 style) ----
# Same chart as Fig 7 (y = % UAVs below R_min^u, x = delay deadline,
# gray dashed = theta=0, blue solid = Algorithm 3), but counting only the
# UAVs attached to cells in that scenario's PRB regime at the baseline
# reference point (theta=0, D_cell).
scen_uav_metrics = {}
for r in scen_order:
    su = scen_uav[r]
    scen_uav_metrics[r] = {
        "claims_satisfied_pct": (100.0 * su["alloc_sum"] / su["claim_sum"]
                                 if su["claim_sum"] > 0 else 0.0),
        "full_claim_pct": (100.0 * su["n_full_claim"] / su["n_uav"]
                           if su["n_uav"] else 0.0),
        "prb_share_pct": (100.0 * su["alloc_sum"] / su["alloc_total"]
                          if su["alloc_total"] > 0 else 0.0),
        "meet_rmin_pct": (100.0 * su["n_meet_rmin"] / su["n_uav"]
                          if su["n_uav"] else 0.0),
        "n_uav_samples": su["n_uav"],
    }
# ----------------------------------------------------------------------
# Comparison network: same deployment (shared GUE/UAV position pools) but
# 10 UAVs per corridor (Algorithm 3 only - third curve of Figs 11/14)
# ----------------------------------------------------------------------
UAV10_PER_CORRIDOR = UAV_POOL_MAX
print(f"\nRunning Algorithm 3 on comparison network "
      f"({UAV10_PER_CORRIDOR} UAVs per corridor) ...")
umac10, model10, gues10, uavs10 = build_network(UAV10_PER_CORRIDOR,
                                                GUE_COORDS, UAV_COORDS)
umac10.refresh_channels()
theta10_opt, _, hist10 = two_stage_alternating_optimization(umac10, model10)
refresh_state(umac10, model10)
theta10_0 = {bs.ID: 0.0 for bs in umac10.basestations}
scenario10_ids = {
    "scarcity": assign_uav_regimes(umac10, model10, uavs10,
                                   theta10_0)["scarcity"],
    "relative_abundance": assign_uav_regimes(
        umac10, model10, uavs10, theta10_opt)["relative_abundance"],
}
print(f"  10-UAV network scenario membership (scarcity @ theta=0, "
      f"relative @ theta*): "
      f"scarcity={len(scenario10_ids['scarcity'])}, "
      f"relative_abundance={len(scenario10_ids['relative_abundance'])}, "
      f"total UAVs={len(uavs10)}")
stat10_baseline, stat10_optimized = delay_sweep(umac10, model10, theta10_0,
                                                theta10_opt, scenario10_ids)
perf10 = perf_metrics(umac10, model10)

# ---- Fig 7 (updated): overall with 10-UAV overlay + Fig 15: 10-UAV standalone ----
# Updated Fig 7 now overlays the 10-UAVs/corridor optimized curve (green dash-dot)
# analogous to Figs 11/14; Fig 15 is the dedicated 10-UAV overall figure.
# Per user request: Fig 7 has no title, no theta=0 curve, x-label = "Delay deadline (ms)".
unsat10_baseline = [s["all"] for s in stat10_baseline]
unsat10_optimized = [s["all"] for s in stat10_optimized]
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(DELAY_SWEEP_MS, unsat_optimized, "o-", color="tab:blue",
        linewidth=2, label=r"Algorithm 3 ($\theta^*$, 3 UAVs/corridor)")
ax.plot(DELAY_SWEEP_MS, unsat10_optimized, linestyle="-.", color="tab:green",
        marker="^", markersize=6, linewidth=2,
        label=rf"Algorithm 3 ($\theta^*$, {UAV10_PER_CORRIDOR} UAVs/corridor)")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xlabel("Delay deadline (ms)")
ax.set_ylabel(r"UAVs below $R_{min}^u$ (%)")
ax.set_xticks(DELAY_SWEEP_MS)
ax.set_xticklabels(DELAY_SWEEP_MS, rotation=45, fontsize=8)
ax.set_ylim(-2, 102)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig7_uav_unsatisfied_vs_delay.png"), dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
plot_unsatisfaction_vs_delay(
    ax, unsat10_baseline, unsat10_optimized,
    f"Unsatisfied UAVs vs cell delay deadline "
    f"($R_{{min}}^u$={UAV_MIN_DOWNLINK_RATE/1e6:.0f} Mbps, "
    f"{N_DELAY_REAL} realizations per point)\\n"
    f"10 UAVs/corridor (40 UAVs total) — overall")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig15_10uav_uav_unsatisfied_vs_delay.png"), dpi=150)
plt.close(fig)
# Alias for discoverability (same figure under Fig-7 naming)
import shutil as _shutil
_shutil.copy(os.path.join(RESULTS_DIR, "fig15_10uav_uav_unsatisfied_vs_delay.png"),
             os.path.join(RESULTS_DIR, "fig7b_10uav_uav_unsatisfied_vs_delay.png"))

# Per-scenario CDF / UAV rates on the comparison network, at the same
# per-regime references as the primary network (scarcity @ theta=0,
# relative-abundance @ theta*) — feeds Figs 9/12 (third series).
print(f"Monte-Carlo CDF (10 UAVs/corridor, per-scenario references) ...")
SCEN_REF10 = {"scarcity": theta10_0, "relative_abundance": theta10_opt}
scen10_rates = {}
scen10_uav = {}
for r in scen_order:
    ref = SCEN_REF10[r]
    for bs in umac10.basestations:
        bs.theta = ref[bs.ID]
        bs.delay = D_CELL
    all_rates, all_uav = scenario_monte_carlo(umac10, model10,
                                              MONTE_CARLO_REALIZATIONS)
    scen10_rates[r] = all_rates[r]
    scen10_uav[r] = all_uav[r]
scen10_uav_metrics = {}
for r in scen_order:
    su = scen10_uav[r]
    scen10_uav_metrics[r] = {
        "claims_satisfied_pct": (100.0 * su["alloc_sum"] / su["claim_sum"]
                                 if su["claim_sum"] > 0 else 0.0),
        "full_claim_pct": (100.0 * su["n_full_claim"] / su["n_uav"]
                           if su["n_uav"] else 0.0),
        "prb_share_pct": (100.0 * su["alloc_sum"] / su["alloc_total"]
                          if su["alloc_total"] > 0 else 0.0),
        "meet_rmin_pct": (100.0 * su["n_meet_rmin"] / su["n_uav"]
                          if su["n_uav"] else 0.0),
        "n_uav_samples": su["n_uav"],
    }

# ---- fig {base}: individual throughput CDF per scenario (3 vs 10 UAVs) ---
for r in scen_order:
    fig, ax = plt.subplots(figsize=(8, 5))
    for utype, color, ls, nm, n_uav, lw, mk in [
            ("GroundUser", "tab:blue", "--", "GUE", uav_count, 2.4, None),
            ("UAV", "tab:red", "-", "UAV", uav_count, 2.4, None),
            ("GroundUser", "tab:green", "-.", "GUE", UAV10_PER_CORRIDOR,
             1.6, "^"),
            ("UAV", "tab:olive", "-.", "UAV", UAV10_PER_CORRIDOR,
             1.6, "v")]:
        data = scen_rates[r][utype] if n_uav == uav_count \
            else scen10_rates[r][utype]
        if data:
            x, y = empirical_cdf(data)
            x = np.asarray(x) / 1e6
            ax.plot(x, y, color=color, linestyle=ls, linewidth=lw,
                    marker=mk, markersize=5,
                    markevery=max(1, len(x) // 20),
                    label=rf"{nm} ({n_uav} UAVs/corridor)")
    ax.set_xlabel("User downlink throughput (Mbps)")
    ax.set_ylabel("CDF")
    ax.set_title(f"({SCEN_NICE[r][0]}) {SCEN_NICE[r][1]}\n"
                 f"CDF of downlink throughput "
                 f"({MONTE_CARLO_REALIZATIONS} realizations per curve, "
                 f"{uav_count} vs {UAV10_PER_CORRIDOR} UAVs/corridor)\n"
                 "Reference: "
                 + ("$\\theta=0$" if r == "scarcity" else "$\\theta^*$"),
                 fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_xlim(left=0)
    all_data = np.concatenate([scen_rates[r]["GroundUser"],
                               scen_rates[r]["UAV"],
                               scen10_rates[r]["GroundUser"],
                               scen10_rates[r]["UAV"]]) / 1e6
    ax.set_xlim(0, np.percentile(all_data, 99.5) * 1.15)
    fig.tight_layout()
    fig.savefig(os.path.join(
        RESULTS_DIR,
        f"fig{SCEN_FIG_BASE[r]}_{SCEN_PREFIX[r]}_cdf.png"), dpi=150)
    plt.close(fig)

for r in scen_order:
    opt_vals = [s[r] for s in stat_optimized]
    opt_vals10 = [s[r] for s in stat10_optimized]
    fig, ax = plt.subplots(figsize=(8, 5))
    # Template matching the provided image: two curves only, no theta=0,
    # titles as "Talmudic scarcity/relative abundance (...)", x-label long form,
    # y-label "UAVs below R_min^u (%)", grid light, legend with Proposed Algorithm labels.
    ax.plot(DELAY_SWEEP_MS, opt_vals, "o-", color="tab:blue", linewidth=2, markersize=6,
            label=r"Proposed Algorithm ($\theta^*$)")
    if np.all(np.isnan(opt_vals10)):
        ax.plot([], [], linestyle="-.", color="tab:green", marker="^", markersize=6,
                linewidth=2, label=r"Proposed Algorithm ($\theta^*$, 10 UAVs/corridor)" + "\n(no UAV in this regime)")
    else:
        ax.plot(DELAY_SWEEP_MS, opt_vals10, "^-.", color="tab:green", linewidth=2, markersize=6,
                label=r"Proposed Algorithm ($\theta^*$, 10 UAVs/corridor)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel(r"Delay deadline $D_{cell}$ (ms) — max delay a UAV can afford")
    ax.set_ylabel(r"UAVs below $R_{min}^u$ (%)")
    if r == "scarcity":
        ax.set_title(r"Talmudic scarcity ($F_b > N_b, N_b \leq F_b/2$)")
    else:
        ax.set_title(r"Talmudic relative abundance ($F_b > N_b, N_b > F_b/2$)")
    ax.set_xticks(DELAY_SWEEP_MS)
    ax.set_xticklabels(DELAY_SWEEP_MS, rotation=45, fontsize=9)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(-2, 102)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="best", frameon=True, framealpha=0.95, edgecolor="0.8")
    fig.tight_layout()
    fig.savefig(os.path.join(
        RESULTS_DIR,
        f"fig{SCEN_FIG_BASE[r] + 2}_{SCEN_PREFIX[r]}_uav_unsatisfied_vs_delay.png"),
        dpi=150)
    plt.close(fig)

def _r3(v):
    """round to 3 dp, mapping NaN (empty regime) to null in summary.json"""
    return None if (v is None or np.isnan(v)) else round(float(v), 3)


# Scenario summary for the console and summary.json
scenario_results = {}
for r in scen_order:
    sr = scen_rates[r]
    m = scen_uav_metrics[r]
    d = scen_data[r]
    scenario_results[r] = {
        "label": SCEN_NICE[r][1],
        "representative_cell": ({"bs_id": d["bs_id"], "F_b": d["F_b"],
                                 "gue": d["gue"], "uav": d["uav"]}
                                if d is not None else None),
        "cdf_points": {"gue": len(sr["GroundUser"]), "uav": len(sr["UAV"])},
        "mean_gue_rate_mbps": float(np.mean(sr["GroundUser"]) / 1e6
                                    if sr["GroundUser"] else 0.0),
        "mean_uav_rate_mbps": float(np.mean(sr["UAV"]) / 1e6
                                    if sr["UAV"] else 0.0),
        "median_uav_rate_mbps": float(np.median(sr["UAV"]) / 1e6
                                      if sr["UAV"] else 0.0),
        **{k: round(v, 3) for k, v in m.items()},
    }
uav10_results = {}
for r in scen_order:
    sr10 = scen10_rates[r]
    m10 = scen10_uav_metrics[r]
    uav10_results[r] = {
        "label": SCEN_NICE[r][1],
        "cdf_points": {"gue": len(sr10["GroundUser"]), "uav": len(sr10["UAV"])},
        "mean_gue_rate_mbps": float(np.mean(sr10["GroundUser"]) / 1e6
                                    if sr10["GroundUser"] else 0.0),
        "mean_uav_rate_mbps": float(np.mean(sr10["UAV"]) / 1e6
                                    if sr10["UAV"] else 0.0),
        "median_uav_rate_mbps": float(np.median(sr10["UAV"]) / 1e6
                                      if sr10["UAV"] else 0.0),
        **{k: round(v, 3) for k, v in m10.items()},
    }
print("\nScenario demonstration (Algorithm 2 states):")
for r in scen_order:
    s = scenario_results[r]
    info = s.get("representative_cell") or {}
    fig_base = SCEN_FIG_BASE[r]
    print(f"  ({SCEN_NICE[r][0]}) {SCEN_NICE[r][1]}")
    if info:
        print(f"      representative cell BS {info['bs_id']}: "
              f"F_b={info['F_b']:.1f}, {info['gue']} GUEs, "
              f"{info['uav']} UAVs")
    print(f"      mean rate  GUE={s['mean_gue_rate_mbps']:.2f} Mbps | "
          f"UAV={s['mean_uav_rate_mbps']:.2f} Mbps")
    print(f"      UAV claims satisfied={s['claims_satisfied_pct']:.1f}% | "
          f"full claim={s['full_claim_pct']:.1f}% | "
          f"PRB share={s['prb_share_pct']:.1f}% | "
          f"meet Rmin={s['meet_rmin_pct']:.1f}%")
    print(f"      figures: fig{fig_base}_{SCEN_PREFIX[r]}_cdf.png, "
          f"fig{fig_base+1}_{SCEN_PREFIX[r]}_prb_allocation.png, "
          f"fig{fig_base+2}_{SCEN_PREFIX[r]}_uav_unsatisfied_vs_delay.png")
    s10 = uav10_results[r]
    print(f"      10 UAVs/corridor: mean GUE={s10['mean_gue_rate_mbps']:.2f} "
          f"Mbps | UAV={s10['mean_uav_rate_mbps']:.2f} Mbps | "
          f"claims {s10['claims_satisfied_pct']:.1f}% | "
          f"PRB share {s10['prb_share_pct']:.1f}% | "
          f"meet Rmin={s10['meet_rmin_pct']:.1f}%")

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
    "mc_feasible_gue_points": int(len(mc_rates["feasible"]["GroundUser"])),
    "mc_feasible_uav_points": int(len(mc_rates["feasible"]["UAV"])),
    "mc_deficit_gue_points": int(len(mc_rates["deficit"]["GroundUser"])),
    "mc_deficit_uav_points": int(len(mc_rates["deficit"]["UAV"])),
    "mc_mean_feasible_gue_mbps": float(np.mean(mc_rates["feasible"]["GroundUser"]) / 1e6),
    "mc_mean_feasible_uav_mbps": float(np.mean(mc_rates["feasible"]["UAV"]) / 1e6),
    "mc_mean_deficit_gue_mbps": float(np.mean(mc_rates["deficit"]["GroundUser"]) / 1e6),
    "mc_mean_deficit_uav_mbps": float(np.mean(mc_rates["deficit"]["UAV"]) / 1e6),
    "delay_sweep_ms": DELAY_SWEEP_MS,
    "delay_sweep_realizations": N_DELAY_REAL,
    "uav_unsatisfied_pct_baseline": [round(v, 3) for v in unsat_baseline],
    "uav_unsatisfied_pct_optimized": [round(v, 3) for v in unsat_optimized],
    "uav_unsatisfied_pct_by_regime_baseline": {
        r: [_r3(s[r]) for s in stat_baseline]
        for r in DELAY_REGIMES
    },
    "uav_unsatisfied_pct_by_regime_optimized": {
        r: [_r3(s[r]) for s in stat_optimized]
        for r in DELAY_REGIMES
    },
    "uav10_comparison": {
        "uavs_per_corridor": UAV10_PER_CORRIDOR,
        "total_uavs": len(uavs10),
        "outer_iterations": len(hist10["delta_theta"]),
        "perf": {k: round(v, 3) for k, v in perf10.items()},
        "scenario_uav_membership": {
            r: len(scenario10_ids[r]) for r in ("scarcity", "relative_abundance")
        },
        "uav_unsatisfied_pct_by_regime_baseline": {
            r: [_r3(s[r]) for s in stat10_baseline]
            for r in DELAY_REGIMES
        },
        "uav_unsatisfied_pct_by_regime_optimized": {
            r: [_r3(s[r]) for s in stat10_optimized]
            for r in DELAY_REGIMES
        },
        "scenario_results": uav10_results,
    },
    "alloc_regime_results": {
        r: {k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in regime_results[r].items()}
        for r in regime_order
    },
    "scenario_results": scenario_results,
    "tilt_deg_min": float(np.min(np.rad2deg([bs.theta for bs in umac.basestations]))),
    "tilt_deg_max": float(np.max(np.rad2deg([bs.theta for bs in umac.basestations]))),
    "tilt_deg_mean": float(np.mean(np.rad2deg([bs.theta for bs in umac.basestations]))),
}
with open(os.path.join(RESULTS_DIR, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("\n==================== SUMMARY ====================")


def _pp(value, indent=0):
    pad = " " * indent
    if isinstance(value, dict):
        for k, v in value.items():
            if isinstance(v, dict):
                print(f"{pad}{k}:")
                _pp(v, indent + 2)
            elif isinstance(v, list):
                print(f"{pad}{k}: " +
                      ", ".join(f"{x:.3f}" if isinstance(x, float) else str(x)
                                for x in v))
            else:
                print(f"{pad}{k}: {round(v, 3) if isinstance(v, float) else v}")
    else:
        print(f"{pad}{round(value, 3) if isinstance(value, float) else value}")


_pp(summary)
print("=================================================")
print(f"\nFigures saved to: {RESULTS_DIR}")
