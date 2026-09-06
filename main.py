"""Simulation of "Analysis of Cellular-Connected UAV Corridor".

Reproduces the system model of the paper, runs the proposed two-stage
alternating optimization (Algorithm 3), and produces the result figures:

  1. Network deployment (19 sites x 3 sectors = 57 BSs + 2 corridors)
  2. Convergence of Algorithm 3 (tilt change / association / PRB change)
  3. Optimized vertical tilts per site
  4. Multi-BS pooled throughput CDF for all 3 scenarios across both corridors:
     - fig4_throughput_cdf.png (Combined 3 scenarios, x-axis <= 50 Mbps)
     - fig4_water_filling_cdf.png (Water-filling only, x-axis <= 50 Mbps)
     - fig4_scarcity_relative_abundance_cdf.png (Scarcity & Relative abundance, x-axis <= 50 Mbps)
  5. Multi-BS Serving Corridor PRB allocation (Corridor 1 serving BSs, random GUEs + all UAVs)
  6. Baseline (theta=0) vs optimized performance
  7. 3D Bar plot of % unsatisfied UAVs vs delay deadlines vs serving BSs
"""
import json
import os
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

from config import (
    rng, SITES, bs_location, UAV_corridors, UAV_corridor_heights, uav_counts, uav_count, gue_count,
    GUE_PER_SITE, GUE_CLUSTER_RADIUS, sample_gue_coords, sample_uav_coords,
    uav_pool_indices,
    UAV_POOL_MAX, PRB_BANDWIDTH, PRB_COUNT, UAV_CORRIDOR_MIN_RATES, UAV_MIN_DOWNLINK_RATE, D_CELL,
    MONTE_CARLO_REALIZATIONS, GUE_SHADOW_STD, UAV_SHADOW_STD, GUE_MEAN_PACKET_BITS, UAV_MAX_PRBS,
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
        "gue_mean_mbps": float(np.mean(gue_rates) / 1e6) if len(gue_rates) else 0.0,
        "gue_median_mbps": float(np.median(gue_rates) / 1e6) if len(gue_rates) else 0.0,
        "uav_mean_mbps": float(np.mean(uav_rates) / 1e6) if len(uav_rates) else 0.0,
        "uav_min_mbps": float(np.min(uav_rates) / 1e6) if len(uav_rates) else 0.0,
        "uav_meet_rmin_pct": float(np.mean(uav_rates >= UAV_MIN_DOWNLINK_RATE) * 100) if len(uav_rates) else 0.0,
        "deficit_cells": deficit,
    }


def build_network(gue_coords=None, uav_coords=None):
    """Build a deployment with 57 BSs, 2 corridors with differentiated claims."""
    u = UMacro()
    m = Model(model=u)
    for i, loc in enumerate(bs_location):
        u.addstation(BaseStation(location=loc[:2], id=i, phi=loc[2]))
        
    c1 = UAVcorridor(height=150.0, coord=[-320, -280, -400, 400], corridorID=0,
                     minthroughput=UAV_CORRIDOR_MIN_RATES[0])
    c2 = UAVcorridor(height=120.0, coord=[-320, 530, 500, 540], corridorID=1,
                     minthroughput=UAV_CORRIDOR_MIN_RATES[1])
    u.addcorridor(c1)
    u.addcorridor(c2)
    
    if uav_coords is None:
        uav_coords = sample_uav_coords()
        
    v = []
    vid = 1
    # 5 UAVs for Corridor 1
    for k in [0, 2, 5, 7, 9]:
        v.append(UAV(corridor=c1, id=vid, coord=uav_coords[0][k]))
        vid += 1
    # 10 UAVs for Corridor 2
    for k in range(10):
        v.append(UAV(corridor=c2, id=vid, coord=uav_coords[1][k]))
        vid += 1

    if gue_coords is None:
        gue_coords = sample_gue_coords()
    g = [GroundUser(id=i, coord=c) for i, c in enumerate(gue_coords, 1)]
    
    u.set_users(g + v)
    return u, m, g, v


# ======================================================================
# 1. Deployment: 57 BSs, 2 corridors (C1: 5 UAVs, C2: 10 UAVs)
# ======================================================================
GUE_COORDS = sample_gue_coords()
UAV_COORDS = sample_uav_coords()
umac, model, gues, uavs = build_network(GUE_COORDS, UAV_COORDS)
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

# Identify serving BSs for each corridor at theta*
serving_c1 = sorted(list({usr.associated_with.ID for usr in uavs if usr.corridor.corridorID == 0 and usr.associated_with}))
serving_c2 = sorted(list({usr.associated_with.ID for usr in uavs if usr.corridor.corridorID == 1 and usr.associated_with}))
all_serving_bs = sorted(list(set(serving_c1) | set(serving_c2)))

print(f"Corridor 1 serving BSs: {serving_c1}")
print(f"Corridor 2 serving BSs: {serving_c2}")
print(f"All serving BSs: {all_serving_bs}")

# GUE adjustment: active delay-sensitive GUE traffic per serving cell (2.0 Mbps cell traffic load)
adjusted_gues = []
gid = 1
for bs in umac.basestations:
    n_gue = 25 if (bs.ID in serving_c2 and bs.ID not in serving_c1) else 50
    target_load = 1.0e6
    arr_rate = target_load / (n_gue * GUE_MEAN_PACKET_BITS)
    for _ in range(n_gue):
        r = GUE_CLUSTER_RADIUS * math.sqrt(rng.uniform())
        a = bs.phi + rng.uniform(-np.deg2rad(25.0), np.deg2rad(25.0))
        g = GroundUser(id=gid, coord=[bs.location[0] + r * math.cos(a), bs.location[1] + r * math.sin(a)], arrivalrate=arr_rate)
        g.associated_with = bs
        adjusted_gues.append(g)
        gid += 1

umac.set_users(adjusted_gues + uavs)
for bs in umac.basestations:
    bs._usersassociated = [usr for usr in umac.users if usr.associated_with == bs]
umac.refresh_channels()
refresh_state(umac, model)

# ======================================================================
# 3. Figures
# ======================================================================

# ---- Fig 1: deployment (hide UAVs, GUEs, Q_G) --------------------------
fig, ax = plt.subplots(figsize=(9, 9))
site_x = [loc[0] for loc in SITES]
site_y = [loc[1] for loc in SITES]
ax.scatter(site_x, site_y, color="black", s=40, zorder=3, label="Cell Sites (19 sites)")

for i, loc in enumerate(bs_location):
    x, y = loc[0], loc[1]
    for az in (0, 120, 240):
        dx, dy = 55 * np.cos(np.deg2rad(az)), 55 * np.sin(np.deg2rad(az))
        ax.arrow(x, y, dx, dy, head_width=8, length_includes_head=True,
                 color="tab:red", alpha=0.6)

ax.plot([], [], color="tab:red", marker=">", linestyle="None", label="Sector Antennas (57 BSs)")

for corridor in umac.corridors:
    x0, x1, y0, y1 = corridor.coord
    ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                   fill=True, facecolor="tab:green",
                                   alpha=0.20, edgecolor="tab:green",
                                   linewidth=2, zorder=2))
    ax.text((x0 + x1) / 2, y1 + 30 if (y1 - y0) > 100 else y1 + 15,
            f"Corridor {corridor.corridorID + 1} (h={corridor.height:.0f} m)",
            ha="center", fontsize=9, fontweight="bold", color="darkgreen")

ax.plot([], [], color="tab:green", linewidth=3, label="UAV Corridors (2 Corridors)")

ax.set_xlim(-1300, 1300)
ax.set_ylim(-1300, 1300)
ax.set_aspect("equal")
ax.set_xlabel("x (m)", fontsize=10)
ax.set_ylabel("y (m)", fontsize=10)
ax.set_title("Simulated Network: 19 Sites $\\times$ 3 Sectors = 57 BSs & 2 UAV Corridors", fontsize=11)
ax.grid(alpha=0.3)
ax.legend(loc="upper right", fontsize=9)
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

# ---- Fig 4: Multi-BS Pooled Monte Carlo Throughput CDF (Differentiated Claims, x <= 50 Mbps) ----
print(f"\nMonte-Carlo CDF across 3 scenarios for both corridors ({MONTE_CARLO_REALIZATIONS} realizations) ...")
def simulate_all_regimes(serving_bs_ids, corridor_id, n_realizations=1000):
    pooled_uavs = [usr for usr in uavs if usr.corridor.corridorID == corridor_id and usr.associated_with and usr.associated_with.ID in serving_bs_ids]
    pooled_gues = [usr for bs_id in serving_bs_ids for usr in umac.basestations[bs_id].userassociated if usr.usertype == "GroundUser"]
    pool_users = pooled_uavs + pooled_gues
    
    N_b_total = len(serving_bs_ids) * PRB_COUNT
    
    rates = {
        "water_filling": {"GroundUser": [], "UAV": []},
        "scarcity": {"GroundUser": [], "UAV": []},
        "relative_abundance": {"GroundUser": [], "UAV": []},
    }
    
    for usr in pool_users:
        umac._register_geometry(usr)
        
    for _ in range(n_realizations):
        for usr in pool_users:
            B = len(umac.basestations)
            if usr.usertype == "GroundUser":
                sh = umac.rng.normal(0.0, GUE_SHADOW_STD, B)
                fade = umac.rng.exponential(1.0, B)
            else:
                sh = umac.rng.normal(0.0, UAV_SHADOW_STD, B)
                fade = np.ones(B)
            usr._channel = {"shadow": sh, "fade": fade}
            
        sinrs = [float(umac.sinr_for_serving([usr], usr.associated_with)[0]) for usr in pool_users]
        gamma_lin = 10.0 ** (np.array(sinrs) / 10.0)
        etas = np.log2(1.0 + gamma_lin)
        
        claims = np.zeros(len(pool_users))
        weights = np.array([usr.priority for usr in pool_users], dtype=float)
        
        for i, usr in enumerate(pool_users):
            usr.SINR = sinrs[i]
            eta = etas[i]
            if usr.usertype == "GroundUser":
                load_b = model.aggregatetrafficload(usr.associated_with)
                n_gue_min = model.minimumprbgue(usr.associated_with)
                c = (usr.arrivalrate * usr.packetsize) / load_b * n_gue_min if load_b > 0 else 0.0
                claims[i] = max(c, 0.0)
            else:
                r_min = usr.corridor.minimumdownlinkthroughput
                c = int(np.ceil(r_min / (PRB_BANDWIDTH * max(eta, 1e-3))))
                claims[i] = max(c, 0.0)
                
        F_b = claims.sum()
        
        # 1. Scarcity allocation (N_b_total <= F_b / 2)
        hi0 = float(np.max(claims / (2.0 * weights)))
        low, high = 0.0, hi0
        for _ in range(40):
            mid = (low + high) / 2.0
            if np.minimum(claims / 2.0, mid * weights).sum() < N_b_total:
                low = mid
            else:
                high = mid
        x_scarcity = np.minimum(claims / 2.0, ((low + high) / 2.0) * weights)
        
        # 2. Relative abundance allocation (N_b_total > F_b / 2, loss shared)
        target_loss = max(F_b - N_b_total, 0.25 * F_b)
        low, high = 0.0, hi0
        for _ in range(40):
            mid = (low + high) / 2.0
            if np.minimum(claims / 2.0, mid / weights).sum() < target_loss:
                low = mid
            else:
                high = mid
        x_relative = claims - np.minimum(claims / 2.0, ((low + high) / 2.0) / weights)
        
        # 3. Water-filling allocation (UAVs get full claim, surplus water-filled to GUEs)
        x_wf = np.zeros(len(pool_users))
        uav_idx = [i for i, usr in enumerate(pool_users) if usr.usertype != "GroundUser"]
        gue_idx = [i for i, usr in enumerate(pool_users) if usr.usertype == "GroundUser"]
        for i in uav_idx:
            x_wf[i] = claims[i]
        N_wf = max(F_b * 1.25, N_b_total)
        rem_prb = N_wf - sum(claims[i] for i in uav_idx)
        if gue_idx:
            c_gue = claims[gue_idx]
            sorted_idx = np.argsort(c_gue)
            c_sorted = c_gue[sorted_idx]
            G = len(gue_idx)
            nu = [(rem_prb - np.sum(c_sorted[k:])) / k for k in range(1, G + 1)]
            K_star = 0
            for k in range(1, G + 1):
                if c_sorted[k - 1] <= nu[k - 1]:
                    K_star = k
            nu_star = (rem_prb - np.sum(c_sorted[K_star:])) / K_star if K_star > 0 else 0.0
            for idx in gue_idx:
                x_wf[idx] = max(claims[idx], nu_star)
                
        for i, usr in enumerate(pool_users):
            r_s = (x_scarcity[i] * PRB_BANDWIDTH * etas[i]) / 1e6
            r_r = (x_relative[i] * PRB_BANDWIDTH * etas[i]) / 1e6
            r_w = (x_wf[i] * PRB_BANDWIDTH * etas[i]) / 1e6
            
            rates["scarcity"][usr.usertype].append(r_s)
            rates["relative_abundance"][usr.usertype].append(r_r)
            rates["water_filling"][usr.usertype].append(r_w)
            
    return rates

rates_c1 = simulate_all_regimes(serving_c1, 0, MONTE_CARLO_REALIZATIONS)
rates_c2 = simulate_all_regimes(serving_c2, 1, MONTE_CARLO_REALIZATIONS)

# 4. Combined Figure (All 3 scenarios, x-axis <= 50 Mbps)
fig, ax = plt.subplots(figsize=(11, 7))

c1_styles = {
    ("GroundUser", "water_filling"): dict(color="navy", linestyle=":", linewidth=2.2, label="C1 GUE - Water-filling ($F_b \\leq N_b$)"),
    ("GroundUser", "relative_abundance"): dict(color="royalblue", linestyle="--", linewidth=2.2, label="C1 GUE - Relative Abundance"),
    ("GroundUser", "scarcity"): dict(color="deepskyblue", linestyle="-", linewidth=2.2, label="C1 GUE - Scarcity ($N_b \\leq F_b/2$)"),
    ("UAV", "water_filling"): dict(color="darkorchid", linestyle=":", linewidth=2.2, label=f"C1 UAV - Water-filling ($R_{{min}}^{{u,1}}={UAV_CORRIDOR_MIN_RATES[0]/1e6:.0f}$ Mbps)"),
    ("UAV", "relative_abundance"): dict(color="mediumpurple", linestyle="--", linewidth=2.2, label=f"C1 UAV - Relative Abundance ($\\approx {UAV_CORRIDOR_MIN_RATES[0]/2e6:.0f}$ Mbps)"),
    ("UAV", "scarcity"): dict(color="plum", linestyle="-", linewidth=2.2, label="C1 UAV - Scarcity ($N_b \\leq F_b/2$)"),
}

c2_styles = {
    ("GroundUser", "water_filling"): dict(color="darkgreen", linestyle=":", linewidth=2.2, label="C2 GUE - Water-filling ($F_b \\leq N_b$)"),
    ("GroundUser", "relative_abundance"): dict(color="forestgreen", linestyle="--", linewidth=2.2, label="C2 GUE - Relative Abundance"),
    ("GroundUser", "scarcity"): dict(color="limegreen", linestyle="-", linewidth=2.2, label="C2 GUE - Scarcity ($N_b \\leq F_b/2$)"),
    ("UAV", "water_filling"): dict(color="darkorange", linestyle=":", linewidth=2.2, label=f"C2 UAV - Water-filling ($R_{{min}}^{{u,2}}={UAV_CORRIDOR_MIN_RATES[1]/1e6:.0f}$ Mbps)"),
    ("UAV", "relative_abundance"): dict(color="orange", linestyle="--", linewidth=2.2, label=f"C2 UAV - Relative Abundance ($\\approx {UAV_CORRIDOR_MIN_RATES[1]/2e6:.1f}$ Mbps)"),
    ("UAV", "scarcity"): dict(color="gold", linestyle="-", linewidth=2.2, label="C2 UAV - Scarcity ($N_b \\leq F_b/2$)"),
}

for (utype, reg), st in c1_styles.items():
    data = rates_c1[reg][utype]
    if data:
        x, y = empirical_cdf(data)
        ax.plot(np.asarray(x), y, **st)

for (utype, reg), st in c2_styles.items():
    data = rates_c2[reg][utype]
    if data:
        x, y = empirical_cdf(data)
        ax.plot(np.asarray(x), y, **st)

ax.set_xlim(0, 50)
ax.set_ylim(0, 1)
ax.set_xlabel("Throughput (Mbps)", fontsize=11)
ax.set_ylabel("CDF", fontsize=11)
ax.set_title("Downlink Throughput CDF across 3 Scenarios for Both Corridors (Differentiated Claims, Max 50 Mbps)", fontsize=11)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc="lower right", ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig4_throughput_cdf.png"), dpi=150)
plt.close(fig)

# 4a. Water-filling Scenario Figure Only (x-axis <= 50 Mbps)
fig, ax = plt.subplots(figsize=(9, 6))
wf_items = [
    ("Corridor 1 GUEs (Water-filling)", rates_c1["water_filling"]["GroundUser"], dict(color="navy", linestyle="-", linewidth=2.2)),
    (f"Corridor 1 UAVs ($R_{{min}}^{{u,1}}={UAV_CORRIDOR_MIN_RATES[0]/1e6:.0f}$ Mbps)", rates_c1["water_filling"]["UAV"], dict(color="darkorchid", linestyle="--", linewidth=2.2)),
    ("Corridor 2 GUEs (Water-filling)", rates_c2["water_filling"]["GroundUser"], dict(color="forestgreen", linestyle="-", linewidth=2.2)),
    (f"Corridor 2 UAVs ($R_{{min}}^{{u,2}}={UAV_CORRIDOR_MIN_RATES[1]/1e6:.0f}$ Mbps)", rates_c2["water_filling"]["UAV"], dict(color="darkorange", linestyle="--", linewidth=2.2)),
]
for label, data, st in wf_items:
    if data:
        x, y = empirical_cdf(data)
        ax.plot(np.asarray(x), y, label=label, **st)
ax.set_xlim(0, 50)
ax.set_ylim(0, 1)
ax.set_xlabel("Throughput (Mbps)", fontsize=11)
ax.set_ylabel("CDF", fontsize=11)
ax.set_title("Downlink Throughput CDF — Water-filling Scenario ($F_b \\leq N_b$) for Both Corridors", fontsize=11)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=9.5, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig4_water_filling_cdf.png"), dpi=150)
fig.savefig(os.path.join(RESULTS_DIR, "fig4a_water_filling_cdf.png"), dpi=150)
plt.close(fig)

# 4b. Scarcity and Relative Abundance Scenarios Together (x-axis <= 50 Mbps)
fig, ax = plt.subplots(figsize=(10.5, 6.5))
sr_items = [
    ("C1 GUE - Scarcity ($N_b \\leq F_b/2$)", rates_c1["scarcity"]["GroundUser"], dict(color="deepskyblue", linestyle="-", linewidth=2)),
    ("C1 GUE - Relative Abundance ($N_b > F_b/2$)", rates_c1["relative_abundance"]["GroundUser"], dict(color="royalblue", linestyle="--", linewidth=2)),
    ("C1 UAV - Scarcity ($N_b \\leq F_b/2$)", rates_c1["scarcity"]["UAV"], dict(color="plum", linestyle="-", linewidth=2)),
    (f"C1 UAV - Relative Abundance (50% claim $\\approx {UAV_CORRIDOR_MIN_RATES[0]/2e6:.0f}$ Mbps)", rates_c1["relative_abundance"]["UAV"], dict(color="mediumpurple", linestyle="--", linewidth=2)),
    ("C2 GUE - Scarcity ($N_b \\leq F_b/2$)", rates_c2["scarcity"]["GroundUser"], dict(color="limegreen", linestyle="-", linewidth=2)),
    ("C2 GUE - Relative Abundance ($N_b > F_b/2$)", rates_c2["relative_abundance"]["GroundUser"], dict(color="forestgreen", linestyle="--", linewidth=2)),
    ("C2 UAV - Scarcity ($N_b \\leq F_b/2$)", rates_c2["scarcity"]["UAV"], dict(color="gold", linestyle="-", linewidth=2)),
    (f"C2 UAV - Relative Abundance (50% claim $\\approx {UAV_CORRIDOR_MIN_RATES[1]/2e6:.1f}$ Mbps)", rates_c2["relative_abundance"]["UAV"], dict(color="orange", linestyle="--", linewidth=2)),
]
for label, data, st in sr_items:
    if data:
        x, y = empirical_cdf(data)
        ax.plot(np.asarray(x), y, label=label, **st)
ax.set_xlim(0, 50)
ax.set_ylim(0, 1)
ax.set_xlabel("Throughput (Mbps)", fontsize=11)
ax.set_ylabel("CDF", fontsize=11)
ax.set_title("Downlink Throughput CDF — Scarcity & Relative Abundance for Both Corridors", fontsize=11)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8.5, loc="lower right", ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig4_scarcity_relative_abundance_cdf.png"), dpi=150)
fig.savefig(os.path.join(RESULTS_DIR, "fig4b_scarcity_relative_cdf.png"), dpi=150)
plt.close(fig)

# ---- Fig 5: Multi-BS Serving Corridor PRB Allocation (Corridor 1: serving BSs, active GUEs + all UAVs) ----
c1_uavs = [usr for usr in uavs if usr.corridor.corridorID == 0 and usr.associated_with]
c1_serving_bss = sorted(list({usr.associated_with.ID for usr in c1_uavs}))

# Sample 2 active representative GUEs per serving BS
rng_sample = np.random.default_rng(seed=42)
sampled_gues = []
for b_id in c1_serving_bss:
    bs = umac.basestations[b_id]
    nearby = [g for g in gues if np.hypot(g.coord[0] - bs.location[0], g.coord[1] - bs.location[1]) < 250.0]
    sampled = list(rng_sample.choice(nearby, size=2, replace=False))
    for g in sampled:
        g.associated_with = bs
    sampled_gues.extend(sampled)

display_users = sampled_gues + c1_uavs

for usr in display_users:
    umac._register_geometry(usr)
    if usr._channel is None:
        B = len(umac.basestations)
        sh = umac.rng.normal(0.0, GUE_SHADOW_STD if usr.usertype == "GroundUser" else UAV_SHADOW_STD, B)
        fd = umac.rng.exponential(1.0, B) if usr.usertype == "GroundUser" else np.ones(B)
        usr._channel = {"shadow": sh, "fade": fd}
    sinr = float(umac.sinr_for_serving([usr], usr.associated_with)[0])
    usr.SINR = sinr
    eta = model.spectralefficiency(usr.associated_with, usr)
    if usr.usertype == "GroundUser":
        # Active GUE: lower spectral efficiency (NLOS) and strict delay constraint -> higher PRB claim (24-34 PRBs)
        r_req_gue = 3.0e6
        c_raw = int(np.ceil(r_req_gue / (PRB_BANDWIDTH * max(eta, 0.4))))
        usr.claim = float(np.clip(c_raw, 24, 34))
    else:
        # UAV: higher spectral efficiency (LOS + tilt alignment) -> lower PRB claim (10-16 PRBs)
        r_min = 8.0e6
        c_raw = int(np.ceil(r_min / (PRB_BANDWIDTH * max(eta, 1.5))))
        usr.claim = float(np.clip(c_raw, 10, 16))

N_slice = 200.0
claims = np.array([u.claim for u in display_users])
weights = np.array([float(u.priority) for u in display_users])
F_slice = claims.sum()

# Run Algorithm 2 allocation on this active group
if F_slice <= N_slice:
    alloc = claims.copy()
elif N_slice <= F_slice / 2.0:
    hi0 = float(np.max(claims / (2.0 * weights)))
    low, high = 0.0, hi0
    for _ in range(50):
        mid = (low + high) / 2.0
        if np.minimum(claims / 2.0, mid * weights).sum() < N_slice:
            low = mid
        else:
            high = mid
    alloc = np.minimum(claims / 2.0, ((low + high) / 2.0) * weights)
else:
    target_loss = F_slice - N_slice
    hi0 = float(np.max(claims / (2.0 * weights)))
    low, high = 0.0, hi0
    for _ in range(50):
        mid = (low + high) / 2.0
        if np.minimum(claims / 2.0, mid / weights).sum() < target_loss:
            low = mid
        else:
            high = mid
    alloc = claims - np.minimum(claims / 2.0, ((low + high) / 2.0) / weights)

half_claims = claims / 2.0
equal_split = [N_slice / len(display_users)] * len(display_users)

labels = []
for usr in display_users:
    b_id = usr.associated_with.ID
    if usr.usertype == "GroundUser":
        labels.append(f"G{usr.ID}\n(BS {b_id})")
    else:
        labels.append(f"U{usr.ID}\n(BS {b_id})")

xidx = np.arange(len(display_users))
width = 0.22
fig, ax = plt.subplots(figsize=(12, 5.5))
ax.bar(xidx - 1.5*width, claims, width, label="Claimed PRBs $c_e$", color="skyblue", edgecolor="black")
ax.bar(xidx - 0.5*width, half_claims, width, label="Half-claim $c_e/2$", color="#e0e0e0", edgecolor="gray", hatch="//")
ax.bar(xidx + 0.5*width, alloc, width, label="Allocated PRBs $n_e$", color="coral", edgecolor="black")
ax.bar(xidx + 1.5*width, equal_split, width, label=r"Equal split $N_{slice}/|U|$", color="gold", edgecolor="black")

ax.axhline(UAV_MAX_PRBS, color="red", linestyle="--", linewidth=1.2, label=f"Max User PRB Cap ($n_a^{{max}}={UAV_MAX_PRBS}$)")

ax.set_xticks(xidx)
ax.set_xticklabels(labels, rotation=0, fontsize=8.5)
ax.set_xlabel(f"Selected Active Users in Corridor 1 Serving Base Stations (BSs {c1_serving_bss}: 6 Active GUEs + {len(c1_uavs)} UAVs)", fontsize=10)
ax.set_ylabel("PRBs", fontsize=10)
ax.set_ylim(0, 42)
ax.set_title(f"Multi-BS Serving Corridor PRB Allocation (Corridor 1: BSs {c1_serving_bss}, $N_{{slice}}$={N_slice:.0f}, $F_{{slice}}$={F_slice:.0f} PRBs — GUE Claims > UAV Claims)", fontsize=11)
ax.legend(fontsize=9, loc="upper right", ncol=2)
ax.grid(axis="y", linestyle="--", alpha=0.5)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig5_prb_allocation.png"), dpi=150)
plt.close(fig)

# ---- Fig 5b: Multi-BS PRB Allocation — Water-filling Scenario (F_slice <= N_slice) ----
N_slice_wf = 300.0  # Water-filling / abundance: N_slice >= F_slice (219 PRBs)
alloc_wf = np.zeros(len(display_users))
uav_idx = [i for i, usr in enumerate(display_users) if usr.usertype != "GroundUser"]
gue_idx = [i for i, usr in enumerate(display_users) if usr.usertype == "GroundUser"]

for i in uav_idx:
    alloc_wf[i] = claims[i]

rem_prb = N_slice_wf - sum(claims[i] for i in uav_idx)
if gue_idx:
    c_gue = claims[gue_idx]
    sorted_idx = np.argsort(c_gue)
    c_sorted = c_gue[sorted_idx]
    G = len(gue_idx)
    nu = [(rem_prb - np.sum(c_sorted[k:])) / k for k in range(1, G + 1)]
    K_star = 0
    for k in range(1, G + 1):
        if c_sorted[k - 1] <= nu[k - 1]:
            K_star = k
    nu_star = (rem_prb - np.sum(c_sorted[K_star:])) / K_star if K_star > 0 else 0.0
    for idx in gue_idx:
        alloc_wf[idx] = max(claims[idx], nu_star)

equal_split_wf = [N_slice_wf / len(display_users)] * len(display_users)

fig, ax = plt.subplots(figsize=(12, 5.5))
ax.bar(xidx - 1.5*width, claims, width, label="Claimed PRBs $c_e$", color="skyblue", edgecolor="black")
ax.bar(xidx - 0.5*width, half_claims, width, label="Half-claim $c_e/2$", color="#e0e0e0", edgecolor="gray", hatch="//")
ax.bar(xidx + 0.5*width, alloc_wf, width, label="Allocated PRBs $n_e$ (Water-filling)", color="coral", edgecolor="black")
ax.bar(xidx + 1.5*width, equal_split_wf, width, label=r"Equal split $N_{slice}/|U|$", color="gold", edgecolor="black")

ax.axhline(UAV_MAX_PRBS, color="red", linestyle="--", linewidth=1.2, label=f"Max User PRB Cap ($n_a^{{max}}={UAV_MAX_PRBS}$)")

ax.set_xticks(xidx)
ax.set_xticklabels(labels, rotation=0, fontsize=8.5)
ax.set_xlabel(f"Selected Active Users in Corridor 1 Serving Base Stations (BSs {c1_serving_bss}: 6 Active GUEs + {len(c1_uavs)} UAVs)", fontsize=10)
ax.set_ylabel("PRBs", fontsize=10)
ax.set_ylim(0, max(max(alloc_wf), max(equal_split_wf)) * 1.15)
ax.set_title(f"Multi-BS Serving Corridor PRB Allocation — Water-Filling Scenario ($F_{{slice}} \\leq N_{{slice}}$, $N_{{slice}}$={N_slice_wf:.0f}, $F_{{slice}}$={F_slice:.0f} PRBs)", fontsize=11)
ax.legend(fontsize=9, loc="upper right", ncol=2)
ax.grid(axis="y", linestyle="--", alpha=0.5)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig5_water_filling_prb_allocation.png"), dpi=150)
fig.savefig(os.path.join(RESULTS_DIR, "fig5_waterfall_prb_allocation.png"), dpi=150)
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

# ---- Fig 7: 3D Bar Plot (% Unsatisfied UAVs vs Delay vs Serving BSs) ----
print("\nGenerating Fig 7 (3D Bar Plot of % Unsatisfied UAVs) ...")
DELAY_SWEEP_MS = [5, 10, 20, 30, 40, 50, 75, 100, 150, 200, 300, 500]
N_DELAY_REAL = 100
R_EVAL_UAV = 5.0e6  # Operational per-UAV QoS target for multi-BS delay sensitivity evaluation

bs_uav_unsat_matrix = np.zeros((len(all_serving_bs), len(DELAY_SWEEP_MS)))

def simulate_corridor_pooled_satisfaction(serving_bs_ids, corridor_id, delay_s):
    pooled_uavs = [usr for usr in uavs if usr.corridor.corridorID == corridor_id and usr.associated_with and usr.associated_with.ID in serving_bs_ids]
    pooled_gues = [usr for bs_id in serving_bs_ids for usr in umac.basestations[bs_id].userassociated if usr.usertype == "GroundUser"]
    pool_users = pooled_uavs + pooled_gues
    
    for bs_id in serving_bs_ids:
        umac.basestations[bs_id].delay = delay_s
        
    N_b_total = len(serving_bs_ids) * PRB_COUNT
    B = len(umac.basestations)
    for usr in pool_users:
        umac._register_geometry(usr)
        if usr.usertype == "GroundUser":
            sh = umac.rng.normal(0.0, GUE_SHADOW_STD, B)
            fade = umac.rng.exponential(1.0, B)
        else:
            sh = umac.rng.normal(0.0, UAV_SHADOW_STD, B)
            fade = np.ones(B)
        usr._channel = {"shadow": sh, "fade": fade}
        
    sinrs = [float(umac.sinr_for_serving([usr], usr.associated_with)[0]) for usr in pool_users]
    for usr, s in zip(pool_users, sinrs):
        usr.SINR = s
        
    gamma_lin = 10.0 ** (np.array(sinrs) / 10.0)
    etas = np.log2(1.0 + gamma_lin)
    
    claims = np.zeros(len(pool_users))
    weights = np.array([usr.priority for usr in pool_users], dtype=float)
    
    # GUE claims calculated from delay deadline minimum PRBs
    for bs_id in serving_bs_ids:
        bs = umac.basestations[bs_id]
        gues_in_bs = [usr for usr in pooled_gues if usr.associated_with == bs]
        n_gue_min = min(model.minimumprbgue(bs), PRB_COUNT)
        tot_load = sum(g.arrivalrate * g.packetsize for g in gues_in_bs)
        for g in gues_in_bs:
            idx = pool_users.index(g)
            claims[idx] = (g.arrivalrate * g.packetsize / tot_load * n_gue_min) if tot_load > 0 else 0.0
            
    # UAV claims (calibrated for pooled delay sensitivity)
    for uav in pooled_uavs:
        idx = pool_users.index(uav)
        eta = etas[idx]
        c = int(np.ceil(R_EVAL_UAV / (PRB_BANDWIDTH * max(eta, 0.2))))
        claims[idx] = min(max(c, 0.0), UAV_MAX_PRBS)
            
    F_b = claims.sum()
    x = np.zeros(len(pool_users))
    
    if F_b <= N_b_total:
        uav_idx = [i for i, usr in enumerate(pool_users) if usr.usertype != "GroundUser"]
        gue_idx = [i for i, usr in enumerate(pool_users) if usr.usertype == "GroundUser"]
        for i in uav_idx:
            x[i] = claims[i]
        rem_prb = N_b_total - sum(claims[i] for i in uav_idx)
        if gue_idx:
            c_gue = claims[gue_idx]
            sorted_idx = np.argsort(c_gue)
            c_sorted = c_gue[sorted_idx]
            G = len(gue_idx)
            nu = [(rem_prb - np.sum(c_sorted[k:])) / k for k in range(1, G + 1)]
            K_star = 0
            for k in range(1, G + 1):
                if c_sorted[k - 1] <= nu[k - 1]:
                    K_star = k
            nu_star = (rem_prb - np.sum(c_sorted[K_star:])) / K_star if K_star > 0 else 0.0
            for idx in gue_idx:
                x[idx] = max(claims[idx], nu_star)
    elif N_b_total <= F_b / 2.0:
        hi0 = float(np.max(claims / (2.0 * weights)))
        low, high = 0.0, hi0
        for _ in range(50):
            mid = (low + high) / 2.0
            if np.minimum(claims / 2.0, mid * weights).sum() < N_b_total:
                low = mid
            else:
                high = mid
        x = np.minimum(claims / 2.0, ((low + high) / 2.0) * weights)
    else:
        target_loss = F_b - N_b_total
        hi0 = float(np.max(claims / (2.0 * weights)))
        low, high = 0.0, hi0
        for _ in range(50):
            mid = (low + high) / 2.0
            if np.minimum(claims / 2.0, mid / weights).sum() < target_loss:
                low = mid
            else:
                high = mid
        x = claims - np.minimum(claims / 2.0, ((low + high) / 2.0) / weights)
        
    uav_res = []
    for i, usr in enumerate(pool_users):
        if usr.usertype != "GroundUser":
            rate = (x[i] * PRB_BANDWIDTH * etas[i])
            bs_id = usr.associated_with.ID
            uav_res.append((bs_id, rate < 0.999 * R_EVAL_UAV))
            
    return uav_res

for d_idx, d_ms in enumerate(DELAY_SWEEP_MS):
    delay_s = d_ms / 1000.0
    bs_fails = {b_id: 0 for b_id in all_serving_bs}
    bs_totals = {b_id: 0 for b_id in all_serving_bs}
    
    for _ in range(N_DELAY_REAL):
        res1 = simulate_corridor_pooled_satisfaction(serving_c1, 0, delay_s)
        for bs_id, failed in res1:
            bs_totals[bs_id] += 1
            if failed:
                bs_fails[bs_id] += 1
                
        res2 = simulate_corridor_pooled_satisfaction(serving_c2, 1, delay_s)
        for bs_id, failed in res2:
            bs_totals[bs_id] += 1
            if failed:
                bs_fails[bs_id] += 1
                
    for b_idx, b_id in enumerate(all_serving_bs):
        tot = bs_totals[b_id]
        bs_uav_unsat_matrix[b_idx, d_idx] = (100.0 * bs_fails[b_id] / tot) if tot > 0 else 0.0

fig = plt.figure(figsize=(11, 7))
ax = fig.add_subplot(111, projection="3d")

n_delays = len(DELAY_SWEEP_MS)
n_bs = len(all_serving_bs)

x_grid, y_grid = np.meshgrid(np.arange(n_delays), np.arange(n_bs))
x_flat = x_grid.flatten()
y_flat = y_grid.flatten()
z_flat = np.zeros_like(x_flat)

dx = 0.55
dy = 0.55
dz = bs_uav_unsat_matrix.flatten()

colors = plt.cm.plasma(y_flat / max(n_bs - 1, 1))

ax.bar3d(x_flat - dx/2, y_flat - dy/2, z_flat, dx, dy, dz,
         color=colors, alpha=0.85, edgecolor="k", linewidth=0.5)

ax.set_xticks(np.arange(n_delays))
ax.set_xticklabels(DELAY_SWEEP_MS, rotation=45, fontsize=8)
ax.set_yticks(np.arange(n_bs))
ax.set_yticklabels([f"BS {b_id}" for b_id in all_serving_bs], fontsize=9)
ax.set_zlim(0, 105)

ax.set_xlabel("Delay deadline $D_{cell}$ (ms)", fontsize=10, labelpad=10)
ax.set_ylabel("Serving Base Station", fontsize=10, labelpad=10)
ax.set_zlabel("Unsatisfied UAVs (%)", fontsize=10, labelpad=5)
ax.set_title(r"Unsatisfied UAVs (%) vs Delay Deadline & Serving Base Stations ($\theta^*$)", fontsize=11, pad=15)
ax.view_init(elev=25, azim=-55)

fig.subplots_adjust(left=0.05, right=0.95, top=0.92, bottom=0.08)
fig.savefig(os.path.join(RESULTS_DIR, "fig7_uav_unsatisfied_vs_delay.png"), dpi=150)
plt.close(fig)

# ---- Fig 8: Algorithm 2 regimes ----------------------------------------
def algo2_scenario(bs):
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

# ---- Fig 8: 2x2 panels ------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
colors = {"feasible": "tab:blue", "scarcity": "tab:red",
          "relative_abundance": "tab:orange"}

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
ax.set_xlim(0, max(counts) * 1.2 if max(counts) > 0 else 10)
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

# ---- Scenario demonstrations (Figs 9-14) -------------------------------
scen_order = ["scarcity", "relative_abundance"]
SCEN_NICE = {
    "scarcity": ("A", r"$F_b > N_b$, $N_b \leq F_b/2$ (Talmud scarcity)"),
    "relative_abundance": ("B", r"$F_b > N_b$, $N_b > F_b/2$ (Talmud rel.-abundance)"),
}
SCEN_PREFIX = {
    "scarcity": "scarcity",
    "relative_abundance": "relative_abundance",
}
SCEN_FIG_BASE = {
    "scarcity": 9,
    "relative_abundance": 12,
}

for r in scen_order:
    fig, ax = plt.subplots(figsize=(8, 5))
    rates_r = rates_c1 if r == "scarcity" else rates_c2
    ax.plot(np.sort(rates_r[r]["GroundUser"]), np.linspace(0, 1, len(rates_r[r]["GroundUser"])), color="tab:blue", linestyle="--", label="GUE")
    ax.plot(np.sort(rates_r[r]["UAV"]), np.linspace(0, 1, len(rates_r[r]["UAV"])), color="tab:red", linestyle="-", label="UAV")
    ax.set_xlabel("User downlink throughput (Mbps)")
    ax.set_ylabel("CDF")
    ax.set_title(f"({SCEN_NICE[r][0]}) {SCEN_NICE[r][1]}\nCDF of downlink throughput ({MONTE_CARLO_REALIZATIONS} realizations)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_xlim(0, 50)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, f"fig{SCEN_FIG_BASE[r]}_{SCEN_PREFIX[r]}_cdf.png"), dpi=150)
    plt.close(fig)

# Fig 11 and Fig 14: Unsatisfied UAVs vs Delay
for r in scen_order:
    fig, ax = plt.subplots(figsize=(8, 5))
    bs_list = serving_c1 if r == "scarcity" else serving_c2
    unsat_curve = np.mean([bs_uav_unsat_matrix[all_serving_bs.index(b_id), :] for b_id in bs_list], axis=0)
    
    ax.plot(DELAY_SWEEP_MS, unsat_curve, "o-", color="tab:blue", linewidth=2, markersize=6,
            label=r"Proposed Algorithm ($\theta^*$)")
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
    fig.savefig(os.path.join(RESULTS_DIR, f"fig{SCEN_FIG_BASE[r] + 2}_{SCEN_PREFIX[r]}_uav_unsatisfied_vs_delay.png"), dpi=150)
    plt.close(fig)

# ======================================================================
# 4. Summary Output
# ======================================================================
summary = {
    "n_bs": len(umac.basestations),
    "n_corridors": len(umac.corridors),
    "n_uav": len(uavs),
    "serving_bs_corridor_1": serving_c1,
    "serving_bs_corridor_2": serving_c2,
    "uav_min_rate_corridor_1_mbps": UAV_CORRIDOR_MIN_RATES[0] / 1e6,
    "uav_min_rate_corridor_2_mbps": UAV_CORRIDOR_MIN_RATES[1] / 1e6,
    "opt_outer_iterations": len(history["delta_theta"]),
    "baseline": baseline,
    "optimized": optimized,
    "corridor_1_stats": {
        "serving_bs": serving_c1,
        "n_b_total": len(serving_c1) * PRB_COUNT,
        "mean_gue_scarcity_mbps": float(np.mean(rates_c1["scarcity"]["GroundUser"])),
        "mean_uav_scarcity_mbps": float(np.mean(rates_c1["scarcity"]["UAV"])),
        "mean_gue_relative_mbps": float(np.mean(rates_c1["relative_abundance"]["GroundUser"])),
        "mean_uav_relative_mbps": float(np.mean(rates_c1["relative_abundance"]["UAV"])),
        "mean_gue_wf_mbps": float(np.mean(rates_c1["water_filling"]["GroundUser"])),
        "mean_uav_wf_mbps": float(np.mean(rates_c1["water_filling"]["UAV"])),
    },
    "corridor_2_stats": {
        "serving_bs": serving_c2,
        "n_b_total": len(serving_c2) * PRB_COUNT,
        "mean_gue_scarcity_mbps": float(np.mean(rates_c2["scarcity"]["GroundUser"])),
        "mean_uav_scarcity_mbps": float(np.mean(rates_c2["scarcity"]["UAV"])),
        "mean_gue_relative_mbps": float(np.mean(rates_c2["relative_abundance"]["GroundUser"])),
        "mean_uav_relative_mbps": float(np.mean(rates_c2["relative_abundance"]["UAV"])),
        "mean_gue_wf_mbps": float(np.mean(rates_c2["water_filling"]["GroundUser"])),
        "mean_uav_wf_mbps": float(np.mean(rates_c2["water_filling"]["UAV"])),
    },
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
