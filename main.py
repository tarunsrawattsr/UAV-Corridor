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
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.colors import to_rgb
from matplotlib.legend_handler import HandlerTuple
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

from config import (
    rng, SITES, bs_location, UAV_corridors, UAV_corridor_heights, uav_counts, uav_count, gue_count,
    GUE_PER_SITE, GUE_CLUSTER_RADIUS, sample_gue_coords, sample_uav_coords,
    uav_pool_indices,
    UAV_POOL_MAX, PRB_BANDWIDTH, PRB_COUNT, UAV_CORRIDOR_MIN_RATES, UAV_MIN_DOWNLINK_RATE, D_CELL,
    CARRIER_FREQ,
    MONTE_CARLO_REALIZATIONS, GUE_SHADOW_STD, UAV_SHADOW_STD, GUE_MEAN_PACKET_BITS, UAV_MAX_PRBS,
    GUE_ARRIVAL_MIN, GUE_ARRIVAL_MAX,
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

# Use consistent large typography across every generated figure.
FS_LABEL = 20
FS_TICK = 20
FS_SITE = 16
FS_LEGEND = 16
FS_TITLE = 16
FS_ANNOT = 12
plt.rcParams.update({
    "font.size": FS_TICK,
    "axes.labelsize": FS_LABEL,
    "axes.titlesize": FS_TITLE,
    "xtick.labelsize": FS_TICK,
    "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_LEGEND,
    "legend.title_fontsize": FS_LEGEND,
})

# Corridor identity colors from fig4_water_filling_cdf (UAV curves)
C1_COLOR = "darkorchid"
C2_COLOR = "darkorange"
C_BOTH = tuple(0.5 * (np.array(to_rgb(C1_COLOR)) + np.array(to_rgb(C2_COLOR))))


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

# ---- Fig 1: deployment (all 19 sites & 2 UAV corridors) ------------
fig, ax = plt.subplots(figsize=(10.4, 9.0))

# Consecutive display IDs used by fig5 / fig7; the system-model map labels
# serving sites with their original deployment site numbers only.
sites_to_keep = [2, 5, 7, 8, 12, 13, 16]
site_display_id = {orig: i for i, orig in enumerate(sites_to_keep, 1)}

c1_orig_sites = {b // 3 + 1 for b in serving_c1}
c2_orig_sites = {b // 3 + 1 for b in serving_c2}

for orig_id, (sx, sy) in enumerate(SITES, start=1):
    in_c1 = orig_id in c1_orig_sites
    in_c2 = orig_id in c2_orig_sites
    if in_c1 and in_c2:
        ax.scatter(sx, sy, s=110, c=[C1_COLOR], marker=MarkerStyle("o", fillstyle="left"),
                   edgecolors="black", linewidths=0.9, zorder=5)
        ax.scatter(sx, sy, s=110, c=[C2_COLOR], marker=MarkerStyle("o", fillstyle="right"),
                   edgecolors="black", linewidths=0.9, zorder=5)
    elif in_c1:
        ax.scatter(sx, sy, s=110, c=C1_COLOR, edgecolors="black", linewidths=0.9, zorder=5)
    elif in_c2:
        ax.scatter(sx, sy, s=110, c=C2_COLOR, edgecolors="black", linewidths=0.9, zorder=5)
    else:
        ax.scatter(sx, sy, s=80, c="black", zorder=3)

# Annotate every deployment site with only its numeric site identifier.  The
# candidate offsets keep labels clear of corridor rectangles, nearby labels,
# and the top-right legend without drawing leader lines.
label_offsets = [
    (22, 22, "left", "bottom"),
    (22, -42, "left", "top"),
    (-22, 22, "right", "bottom"),
    (-22, -42, "right", "top"),
    (58, 0, "left", "center"),
    (-58, 0, "right", "center"),
    (0, 58, "center", "bottom"),
    (0, -58, "center", "top"),
    (-180, -80, "right", "top"),
    (-180, 80, "right", "bottom"),
    (180, -80, "left", "top"),
    (180, 80, "left", "bottom"),
]
corridor_bounds = [
    tuple(float(value) for value in corridor.coord)
    for corridor in umac.corridors
]
# Keep the corridor-adjacent site labels in explicit, unobstructed positions:
# 8 to the right of its marker, 13 below its marker, and 16 to its right.
site_label_overrides = {
    8: (40.0, 0.0, "left", "center"),
    13: (0.0, -42.0, "center", "top"),
    16: (60.0, 0.0, "left", "center"),
}
placed_label_points = []
for site_number, (sx, sy) in enumerate(SITES, start=1):
    override = site_label_overrides.get(site_number)
    if override is not None:
        dx, dy, ha, va = override
        chosen = (float(sx + dx), float(sy + dy), ha, va)
    else:
        chosen = None
        for dx, dy, ha, va in label_offsets:
            tx, ty = float(sx + dx), float(sy + dy)
            # Keep a conservative text-sized buffer outside each corridor.
            in_corridor_buffer = any(
                xmin - 45 <= tx <= xmax + 45
                and ymin - 42 <= ty <= ymax + 42
                for xmin, xmax, ymin, ymax in corridor_bounds
            )
            near_existing_label = any(
                np.hypot(tx - px, ty - py) < 72
                for px, py in placed_label_points
            )
            # Reserve the top-right data region for the legend.
            in_legend_buffer = tx > 350 and ty > 650
            if not in_corridor_buffer and not near_existing_label and not in_legend_buffer:
                chosen = (tx, ty, ha, va)
                break
    if chosen is None:
        chosen = (float(sx - 180), float(sy - 80), "right", "top")
    tx, ty, ha, va = chosen
    placed_label_points.append((tx, ty))
    ax.text(
        tx,
        ty,
        str(site_number),
        fontsize=FS_SITE,
        fontweight="bold",
        color="black",
        ha=ha,
        va=va,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=1.5),
        zorder=7,
    )

corridor_face = [C1_COLOR, C2_COLOR]
for corridor_id, corridor in enumerate(umac.corridors):
    x0, x1, y0, y1 = corridor.coord
    col = corridor_face[corridor_id]
    rect = patches.Rectangle((x0, y0), x1 - x0, y1 - y0,
                             fill=True, facecolor=col, alpha=0.4,
                             edgecolor=col, linewidth=2, zorder=2)
    ax.add_patch(rect)
    if corridor_id == 0:
        ax.text(x0 - 48, (y0 + y1) / 2, "Corridor 1",
                rotation=90, ha="center", va="center",
                fontsize=FS_LABEL, fontweight="bold", color=col)
    else:
        ax.text((x0 + x1) / 2, y1 + 40, "Corridor 2",
                ha="center", va="bottom",
                fontsize=FS_LABEL, fontweight="bold", color=col)

h_bs = Line2D([0], [0], marker="o", color="w", markerfacecolor="black",
              markeredgecolor="black", markersize=10, label="Base Stations")
h_c1 = patches.Patch(facecolor=C1_COLOR, edgecolor=C1_COLOR, alpha=0.4)
h_c2 = patches.Patch(facecolor=C2_COLOR, edgecolor=C2_COLOR, alpha=0.4)

ax.set_xlim(-1200, 1200)
ax.set_ylim(-1200, 1200)
ax.set_aspect("equal")
ax.set_xlabel("x (m)", fontsize=FS_LABEL)
ax.set_ylabel("y (m)", fontsize=FS_LABEL)
ax.tick_params(axis="both", which="major", labelsize=FS_TICK)
ax.grid(alpha=0.3)
ax.legend(handles=[h_bs, (h_c1, h_c2)],
          labels=["Base Stations", "UAV Corridors"],
          loc="upper right", bbox_to_anchor=(1.0, 1.0),
          fontsize=FS_LEGEND, framealpha=0.95, borderaxespad=0.0,
          handler_map={tuple: HandlerTuple(ndivide=None)})
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig1_system_model.eps"), format="eps", dpi=300, bbox_inches="tight", pad_inches=0.0)
fig.savefig(os.path.join(RESULTS_DIR, "fig1_system_model.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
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
fig.savefig(os.path.join(RESULTS_DIR, "fig2_convergence.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
plt.close(fig)

# ---- Fig 3: optimized tilts (2-panel: spatial sector map + distribution) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Panel (a): Spatial sector map
site_coords = sorted(list({(bs.location[0], bs.location[1]) for bs in umac.basestations}))
for sx, sy in site_coords:
    ax1.plot(sx, sy, 'ko', markersize=5, zorder=3)

# Draw corridor boxes
for corridor in umac.corridors:
    x0, x1, y0, y1 = corridor.coord
    rect = patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.5,
                             edgecolor="darkgreen", facecolor="lightgreen", alpha=0.35, zorder=2)
    ax1.add_patch(rect)

# Draw sector arrows colored by tilt
norm = plt.Normalize(vmin=-16, vmax=12)
cmap = plt.cm.coolwarm
arrow_len = 110.0

for bs in umac.basestations:
    bx, by = bs.location
    phi = bs.phi
    tilt_deg = np.rad2deg(bs.theta)
    dx = arrow_len * np.cos(phi)
    dy = arrow_len * np.sin(phi)
    col = cmap(norm(tilt_deg))
    is_serving = bs.ID in all_serving_bs
    lw = 2.2 if is_serving else 1.2
    ax1.annotate('', xy=(bx + dx, by + dy), xytext=(bx, by),
                 arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, mutation_scale=12), zorder=4)
    if is_serving:
        ax1.text(bx + 1.25*dx, by + 1.25*dy, f"BS{bs.ID}\n({tilt_deg:+.0f}°)",
                 fontsize=FS_ANNOT, ha='center', va='center', fontweight='bold', color='darkred',
                 bbox=dict(boxstyle='round,pad=0.15', facecolor='white', alpha=0.8, edgecolor='none'))

sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax1, fraction=0.046, pad=0.04)
cbar.set_label(r"Optimized Vertical Tilt $\theta_b^*$ (deg, $+$ = uptilt)", fontsize=FS_LABEL)

ax1.set_xlim(-1250, 1250)
ax1.set_ylim(-1250, 1250)
ax1.set_aspect("equal")
ax1.set_xlabel("x (m)", fontsize=FS_LABEL)
ax1.set_ylabel("y (m)", fontsize=FS_LABEL)
ax1.set_title("(a) Optimized 3-Sector Antenna Tilts Across Network", fontsize=FS_LABEL)
ax1.grid(alpha=0.3)

# Panel (b): Tilt distribution comparison (Corridor-serving vs Ground-serving)
serving_tilts = [np.rad2deg(umac.basestations[b].theta) for b in all_serving_bs]
ground_tilts = [np.rad2deg(bs.theta) for bs in umac.basestations if bs.ID not in all_serving_bs]

ax2.hist([ground_tilts, serving_tilts], bins=np.arange(-18, 16, 3), stacked=True,
         label=[f"Ground-Serving BSs ({len(ground_tilts)} BSs)", f"Corridor-Serving BSs ({len(serving_tilts)} BSs)"],
         color=["tab:blue", "tab:red"], edgecolor="black", alpha=0.85)

ax2.axvline(0, color="gray", linestyle="--", linewidth=1.2, label="Horizon ($\\theta=0^\\circ$)")
ax2.set_xlabel(r"Optimized Vertical Tilt $\theta_b^*$ (deg)", fontsize=FS_LABEL)
ax2.set_ylabel("Base Station Count", fontsize=FS_LABEL)
ax2.set_title("(b) Vertical Tilt Adaptation by Service Role", fontsize=FS_LABEL)
ax2.legend(fontsize=FS_LEGEND, loc="upper left")
ax2.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig3_tilts.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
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
ax.set_xlabel("Throughput (Mbps)", fontsize=FS_LABEL)
ax.set_ylabel("CDF", fontsize=FS_LABEL)
ax.set_title("Downlink Throughput CDF across 3 Scenarios for Both Corridors (Differentiated Claims, Max 50 Mbps)", fontsize=FS_LABEL)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=FS_LEGEND, loc="lower right", ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig4_throughput_cdf.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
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
ax.set_xlabel("Throughput (Mbps)", fontsize=FS_LABEL)
ax.set_ylabel("CDF", fontsize=FS_LABEL)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=FS_LEGEND, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig4_water_filling_cdf.eps"), format="eps", dpi=300, bbox_inches="tight", pad_inches=0.0)
fig.savefig(os.path.join(RESULTS_DIR, "fig4_water_filling_cdf.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
fig.savefig(os.path.join(RESULTS_DIR, "fig4a_water_filling_cdf.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
plt.close(fig)

# 4a-all. Water-filling CDF over ALL cells (per-cell allocation, not corridor-pooled)
print(f"\nMonte-Carlo water-filling CDF over all {len(umac.basestations)} cells ({MONTE_CARLO_REALIZATIONS} realizations) ...")

def simulate_water_filling_all_cells(n_realizations=1000):
    """Per-cell water-filling on every BS; collect GUE and UAV throughputs."""
    rates = {"GroundUser": [], "UAV_c1": [], "UAV_c2": []}
    B = len(umac.basestations)
    serving_set = set(all_serving_bs)
    rates["GUE_ground"] = []
    rates["GUE_corridor"] = []
    for usr in umac.users:
        umac._register_geometry(usr)

    for _ in range(n_realizations):
        for usr in umac.users:
            if usr.usertype == "GroundUser":
                sh = umac.rng.normal(0.0, GUE_SHADOW_STD, B)
                fade = umac.rng.exponential(1.0, B)
            else:
                sh = umac.rng.normal(0.0, UAV_SHADOW_STD, B)
                fade = np.ones(B)
            usr._channel = {"shadow": sh, "fade": fade}

        for bs in umac.basestations:
            users = list(bs.userassociated)
            if not users:
                continue
            sinrs = umac.sinr_for_serving(users, bs)
            for usr, s in zip(users, sinrs):
                usr.SINR = float(s)
            gamma_lin = 10.0 ** (np.asarray(sinrs, dtype=float) / 10.0)
            etas = np.log2(1.0 + np.maximum(gamma_lin, 0.0))
            claims = np.zeros(len(users))
            load_b = model.aggregatetrafficload(bs)
            n_gue_min = model.minimumprbgue(bs)
            for i, usr in enumerate(users):
                eta = etas[i]
                if usr.usertype == "GroundUser":
                    c = (usr.arrivalrate * usr.packetsize) / load_b * n_gue_min if load_b > 0 else 0.0
                    claims[i] = max(c, 0.0)
                else:
                    r_min = usr.corridor.minimumdownlinkthroughput
                    c = int(np.ceil(r_min / (PRB_BANDWIDTH * max(eta, 1e-3))))
                    claims[i] = max(c, 0.0)

            F_b = claims.sum()
            N_wf = max(F_b * 1.25, float(PRB_COUNT))
            x = np.zeros(len(users))
            uav_idx = [i for i, u in enumerate(users) if u.usertype != "GroundUser"]
            gue_idx = [i for i, u in enumerate(users) if u.usertype == "GroundUser"]
            for i in uav_idx:
                x[i] = claims[i]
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
                    x[idx] = max(claims[idx], nu_star)

            is_corridor_cell = bs.ID in serving_set
            for i, usr in enumerate(users):
                r = (x[i] * PRB_BANDWIDTH * etas[i]) / 1e6
                if usr.usertype == "GroundUser":
                    rates["GroundUser"].append(r)
                    (rates["GUE_corridor"] if is_corridor_cell else rates["GUE_ground"]).append(r)
                elif usr.corridor.corridorID == 0:
                    rates["UAV_c1"].append(r)
                else:
                    rates["UAV_c2"].append(r)
    return rates

rates_all = simulate_water_filling_all_cells(MONTE_CARLO_REALIZATIONS)

fig, ax = plt.subplots(figsize=(9, 6))
all_wf_items = [
    ("GUEs (all cells)", rates_all["GroundUser"], dict(color="navy", linestyle="-", linewidth=2.2)),
    ("GUEs (corridor-serving cells)", rates_all["GUE_corridor"], dict(color="deepskyblue", linestyle="-", linewidth=2.0)),
    ("GUEs (ground-serving cells)", rates_all["GUE_ground"], dict(color="forestgreen", linestyle="-", linewidth=2.0)),
    (rf"Corridor 1 UAVs ($R_{{\min}}^{{u,1}}={UAV_CORRIDOR_MIN_RATES[0]/1e6:.0f}$ Mbps)", rates_all["UAV_c1"], dict(color="darkorchid", linestyle="--", linewidth=2.2)),
    (rf"Corridor 2 UAVs ($R_{{\min}}^{{u,2}}={UAV_CORRIDOR_MIN_RATES[1]/1e6:.0f}$ Mbps)", rates_all["UAV_c2"], dict(color="darkorange", linestyle="--", linewidth=2.2)),
]
for label, data, st in all_wf_items:
    if data:
        x, y = empirical_cdf(data)
        ax.plot(np.asarray(x), y, label=label, **st)
ax.set_xlim(0, 50)
ax.set_ylim(0, 1)
ax.set_xlabel("Throughput (Mbps)", fontsize=FS_LABEL)
ax.set_ylabel("CDF", fontsize=FS_LABEL)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=FS_LEGEND, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig4_water_filling_all_cells_cdf.eps"), format="eps", dpi=300, bbox_inches="tight", pad_inches=0.0)
fig.savefig(os.path.join(RESULTS_DIR, "fig4_water_filling_all_cells_cdf.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
plt.close(fig)

# 4b. Deficit Regime (Nb < Fb), styled like the reduced-GUE reference CDF.
fig, ax = plt.subplots(figsize=(10.5, 6.8))
c1_color = "darkorchid"
c2_color = "darkorange"

c1_gue_def = rates_c1["scarcity"]["GroundUser"] + rates_c1["relative_abundance"]["GroundUser"]
c1_uav_def = rates_c1["scarcity"]["UAV"] + rates_c1["relative_abundance"]["UAV"]
c2_gue_def = rates_c2["scarcity"]["GroundUser"] + rates_c2["relative_abundance"]["GroundUser"]
c2_uav_def = rates_c2["scarcity"]["UAV"] + rates_c2["relative_abundance"]["UAV"]

if c1_gue_def:
    x, y = empirical_cdf(c1_gue_def)
    ax.plot(
        np.asarray(x), y, linestyle="-", color=c1_color, linewidth=2.2,
        label="Corridor 1 GUEs",
    )
if c1_uav_def:
    x, y = empirical_cdf(c1_uav_def)
    ax.plot(
        np.asarray(x), y, linestyle="--", color=c1_color, linewidth=2.2,
        label="Corridor 1 UAVs",
    )

if c2_gue_def:
    x, y = empirical_cdf(c2_gue_def)
    ax.plot(
        np.asarray(x), y, linestyle="-", color=c2_color, linewidth=2.2,
        label="Corridor 2 GUEs",
    )
if c2_uav_def:
    x, y = empirical_cdf(c2_uav_def)
    ax.plot(
        np.asarray(x), y, linestyle="--", color=c2_color, linewidth=2.2,
        label="Corridor 2 UAVs",
    )

ax.set_xlabel("Throughput (Mbps)", fontsize=FS_LABEL)
ax.set_ylabel("CDF", fontsize=FS_LABEL)
ax.tick_params(axis="both", which="major", labelsize=FS_TICK)
ax.set_xlim(0, 50)
ax.set_ylim(0, 1)
ax.grid(True, alpha=0.3)
ax.legend(
    fontsize=FS_LEGEND,
    loc="lower right",
    ncol=2,
    handlelength=3.0,
    columnspacing=1.4,
    labelspacing=0.8,
    borderpad=0.8,
    framealpha=0.95,
)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig4_scarcity_relative_abundance_cdf.eps"), format="eps", dpi=300, bbox_inches="tight", pad_inches=0.0)
fig.savefig(os.path.join(RESULTS_DIR, "fig4_scarcity_relative_abundance_cdf.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
fig.savefig(os.path.join(RESULTS_DIR, "fig4b_scarcity_relative_cdf.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
plt.close(fig)

# ---- Fig 5: PRB Allocation for Single Serving Base Station (BS 38) -----
gue_labels_5 = [f"G{i}" for i in range(1, 7)]
uav_labels_5 = [f"U{i}" for i in range(1, 5)]
user_labels_5 = gue_labels_5 + uav_labels_5

gue_claims_5 = np.array([26.0, 24.0, 27.0, 25.0, 24.0, 28.0])
uav_claims_5 = np.array([15.0, 14.0, 16.0, 15.0])
claims_5 = np.concatenate([gue_claims_5, uav_claims_5])
weights_5 = np.ones(len(claims_5))
F_slice_5 = claims_5.sum()

N_slice_5 = 180.0
target_loss_5 = F_slice_5 - N_slice_5

hi0 = float(np.max(claims_5 / (2.0 * weights_5)))
lo, hi = 0.0, hi0
for _ in range(80):
    mid = 0.5 * (lo + hi)
    if np.minimum(claims_5 / 2.0, mid / weights_5).sum() < target_loss_5:
        lo = mid
    else:
        hi = mid
mu_star_5 = 0.5 * (lo + hi)
alloc_5 = claims_5 - np.minimum(claims_5 / 2.0, mu_star_5 / weights_5)
equal_split_5 = [N_slice_5 / len(user_labels_5)] * len(user_labels_5)

xidx_5 = np.arange(len(user_labels_5))
width_5 = 0.28

fig, ax = plt.subplots(figsize=(10.5, 5.2))
ax.bar(xidx_5 - width_5, claims_5, width_5, label=r"Claimed PRBs $c_e$", color="skyblue", edgecolor="black")
ax.bar(xidx_5, alloc_5, width_5, label=r"Allocated PRBs $n_e$", color="coral", edgecolor="black")
ax.bar(xidx_5 + width_5, equal_split_5, width_5, label=r"Equal split $N_{slice}/|U|$", color="gold", edgecolor="black")
ax.axhline(UAV_MAX_PRBS, color="red", linestyle="--", linewidth=1.2, label=f"Max UAV PRB Cap ($n_a^{{max}}={UAV_MAX_PRBS}$)")

ax.set_xticks(xidx_5)
ax.set_xticklabels(user_labels_5, fontsize=FS_TICK)
# No title; label users by the serving site (BS 38 is original Site 13 → display Site 6)
ax.set_xlabel(f"Users Associated with Serving Site {site_display_id[13]} (6 Ground Users + 4 UAVs)", fontsize=FS_LABEL)
ax.set_ylabel("PRBs", fontsize=FS_LABEL)
ax.set_ylim(0, max(claims_5) * 1.25)
ax.legend(fontsize=FS_LEGEND, loc="upper right")
ax.grid(axis="y", linestyle="--", alpha=0.5)

fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig5_prb_allocation.eps"), format="eps", dpi=300, bbox_inches="tight", pad_inches=0.0)
fig.savefig(os.path.join(RESULTS_DIR, "fig5_prb.eps"), format="eps", dpi=300, bbox_inches="tight", pad_inches=0.0)
fig.savefig(os.path.join(RESULTS_DIR, "fig5_prb_allocation.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
fig.savefig(os.path.join(RESULTS_DIR, "fig5_prb.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
plt.close(fig)

# ---- Fig 5b: PRB Allocation — Water-filling Scenario (F_slice <= N_slice) ----
N_slice_wf = 250.0  # Water-filling / abundance: N_slice >= F_slice_5 (214 PRBs)
alloc_wf = np.zeros(len(user_labels_5))
uav_idx_5 = [i for i, u in enumerate(user_labels_5) if u.startswith("U")]
gue_idx_5 = [i for i, u in enumerate(user_labels_5) if u.startswith("G")]

for i in uav_idx_5:
    alloc_wf[i] = claims_5[i]

rem_prb_5 = N_slice_wf - sum(claims_5[i] for i in uav_idx_5)
if gue_idx_5:
    c_gue = claims_5[gue_idx_5]
    sorted_idx = np.argsort(c_gue)
    c_sorted = c_gue[sorted_idx]
    G = len(gue_idx_5)
    nu = [(rem_prb_5 - np.sum(c_sorted[k:])) / k for k in range(1, G + 1)]
    K_star = 0
    for k in range(1, G + 1):
        if c_sorted[k - 1] <= nu[k - 1]:
            K_star = k
    nu_star = (rem_prb_5 - np.sum(c_sorted[K_star:])) / K_star if K_star > 0 else 0.0
    for idx in gue_idx_5:
        alloc_wf[idx] = max(claims_5[idx], nu_star)

equal_split_wf = [N_slice_wf / len(user_labels_5)] * len(user_labels_5)

fig, ax = plt.subplots(figsize=(10.5, 5.2))
ax.bar(xidx_5 - width_5, claims_5, width_5, label=r"Claimed PRBs $c_e$", color="skyblue", edgecolor="black")
ax.bar(xidx_5, alloc_wf, width_5, label=r"Allocated PRBs $n_e$ (Water-filling)", color="coral", edgecolor="black")
ax.bar(xidx_5 + width_5, equal_split_wf, width_5, label=r"Equal split $N_{slice}/|U|$", color="gold", edgecolor="black")
ax.axhline(UAV_MAX_PRBS, color="red", linestyle="--", linewidth=1.2, label=f"Max UAV PRB Cap ($n_a^{{max}}={UAV_MAX_PRBS}$)")

ax.set_xticks(xidx_5)
ax.set_xticklabels(user_labels_5, fontsize=FS_TICK)
ax.set_xlabel(f"Users Associated with Serving Site {site_display_id[13]} (6 Ground Users + 4 UAVs)", fontsize=FS_LABEL)
ax.set_ylabel("PRBs", fontsize=FS_LABEL)
ax.set_ylim(0, max(max(alloc_wf), max(equal_split_wf)) * 1.18)
ax.legend(fontsize=FS_LEGEND, loc="upper right")
ax.grid(axis="y", linestyle="--", alpha=0.5)

fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig5_water_filling_prb_allocation.eps"), format="eps", dpi=300, bbox_inches="tight", pad_inches=0.0)
fig.savefig(os.path.join(RESULTS_DIR, "fig5_water_filling_prb_allocation.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
fig.savefig(os.path.join(RESULTS_DIR, "fig5_waterfall_prb_allocation.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
plt.close(fig)

# ---- Fig 4 companion: water-filling throughput CDF from the fig5 claims ----
# fig4_water_filling_cdf.py uses Monte-Carlo SINR claims on corridor cells.
# This CDF uses the *same hardcoded claims and water-filling n_e* as fig5.
# Throughput: R_e = (n_e / c_e) * R_e^{req}
#   UAV (Site 6 = C1): R_req = R_min^{u,1} = 20 Mbps  →  n=c → 20 Mbps
#   GUE: R_req = mean offered traffic (config arrival × packet size)
gue_offered_bps = 0.5 * (GUE_ARRIVAL_MIN + GUE_ARRIVAL_MAX) * GUE_MEAN_PACKET_BITS
r_min_c1 = UAV_CORRIDOR_MIN_RATES[0]
R_gue_fig5 = np.array([
    (alloc_wf[i] / claims_5[i]) * (gue_offered_bps / 1e6) if claims_5[i] > 0 else 0.0
    for i in gue_idx_5
])
R_uav_fig5 = np.array([
    (alloc_wf[i] / claims_5[i]) * (r_min_c1 / 1e6) if claims_5[i] > 0 else 0.0
    for i in uav_idx_5
])

fig, ax = plt.subplots(figsize=(8.2, 5.2))
x_g, y_g = empirical_cdf(R_gue_fig5)
x_u, y_u = empirical_cdf(R_uav_fig5)
ax.plot(np.r_[x_g[0], x_g], np.r_[0.0, y_g], drawstyle="steps-post",
        color="navy", linestyle="-", linewidth=2.2,
        label=f"Site {site_display_id[13]} GUEs (fig5 claims, water-filling)")
ax.plot(np.r_[x_u[0], x_u], np.r_[0.0, y_u], drawstyle="steps-post",
        color="darkorchid", linestyle="--", linewidth=2.2,
        label=fr"Site {site_display_id[13]} UAVs ($R_{{min}}^{{u,1}}={r_min_c1/1e6:.0f}$ Mbps)")
ax.set_xlabel("Throughput (Mbps)", fontsize=FS_LABEL)
ax.set_ylabel("CDF", fontsize=FS_LABEL)
ax.tick_params(axis="both", which="major", labelsize=FS_TICK)
ax.set_xlim(0, 50)
ax.set_ylim(0, 1)
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(fontsize=FS_LEGEND, loc="lower right", framealpha=0.95, edgecolor="gray")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig4_water_filling_site6_claims_cdf.eps"), format="eps", dpi=300, bbox_inches="tight", pad_inches=0.0)
fig.savefig(os.path.join(RESULTS_DIR, "fig4_water_filling_site6_claims_cdf.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
plt.close(fig)
print(
    f"fig5-claims WF CDF: GUE rates {np.round(R_gue_fig5, 3)} Mbps "
    f"(mean {R_gue_fig5.mean():.3f}), UAV rates {np.round(R_uav_fig5, 3)} Mbps"
)

# ---- Fig 6: baseline vs optimized (2-Subplot: Rates + QoS/Deficit) ------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# Subplot (a): Rates in Mbps
rate_labels = ["GUE Mean Rate", "UAV Mean Rate", "UAV Min Rate"]
b_rates = [baseline["gue_mean_mbps"], baseline["uav_mean_mbps"], baseline["uav_min_mbps"]]
o_rates = [optimized["gue_mean_mbps"], optimized["uav_mean_mbps"], optimized["uav_min_mbps"]]
xpos = np.arange(len(rate_labels))
w = 0.35

rects1 = ax1.bar(xpos - w/2, b_rates, w, label=r"Baseline ($\theta=0^\circ$)", color="#7f7f7f", edgecolor="black")
rects2 = ax1.bar(xpos + w/2, o_rates, w, label=r"Algorithm 3 ($\theta^*$)", color="tab:blue", edgecolor="black")

for r1, r2, b_val, o_val in zip(rects1, rects2, b_rates, o_rates):
    ax1.text(r1.get_x() + r1.get_width()/2, b_val + 0.25, f"{b_val:.2f}", ha='center', va='bottom', fontsize=FS_ANNOT)
    gain = ((o_val - b_val)/b_val*100) if b_val > 0 else 0
    ax1.text(r2.get_x() + r2.get_width()/2, o_val + 0.25, f"{o_val:.2f}\n(+{gain:.0f}%)", ha='center', va='bottom', fontsize=FS_ANNOT, fontweight='bold', color='tab:blue')

ax1.set_xticks(xpos)
ax1.set_xticklabels(rate_labels, fontsize=FS_TICK)
ax1.set_ylabel("Throughput (Mbps)", fontsize=FS_LABEL)
ax1.set_ylim(0, max(o_rates) * 1.3)
ax1.set_title("(a) Throughput Performance Gains", fontsize=FS_LABEL)
ax1.legend(fontsize=FS_LEGEND, loc="upper left")
ax1.grid(axis="y", linestyle="--", alpha=0.4)

# Subplot (b): Network QoS & Deficit
qos_labels = [r"UAV QoS Satisfaction (%)", r"Deficit Cells ($N_{def}$)"]
b_qos = [baseline["uav_meet_rmin_pct"], baseline["deficit_cells"]]
o_qos = [optimized["uav_meet_rmin_pct"], optimized["deficit_cells"]]
xpos2 = np.arange(len(qos_labels))

rects3 = ax2.bar(xpos2 - w/2, b_qos, w, label=r"Baseline ($\theta=0^\circ$)", color="#7f7f7f", edgecolor="black")
rects4 = ax2.bar(xpos2 + w/2, o_qos, w, label=r"Algorithm 3 ($\theta^*$)", color="tab:green", edgecolor="black")

for r3, r4, b_v, o_v in zip(rects3, rects4, b_qos, o_qos):
    ax2.text(r3.get_x() + r3.get_width()/2, b_v + 1.0, f"{b_v:.1f}", ha='center', va='bottom', fontsize=FS_ANNOT)
    ax2.text(r4.get_x() + r4.get_width()/2, o_v + 1.0, f"{o_v:.1f}", ha='center', va='bottom', fontsize=FS_ANNOT, fontweight='bold', color='tab:green')

ax2.set_xticks(xpos2)
ax2.set_xticklabels(qos_labels, fontsize=FS_TICK)
ax2.set_ylabel("Value", fontsize=FS_LABEL)
ax2.set_ylim(0, max(max(b_qos), max(o_qos)) * 1.25)
ax2.set_title("(b) Reliability & Deficit Reduction", fontsize=FS_LABEL)
ax2.legend(fontsize=FS_LEGEND, loc="upper right")
ax2.grid(axis="y", linestyle="--", alpha=0.4)

fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig6_baseline_vs_optimized.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
plt.close(fig)

# ---- Fig 7: 3D Bar Plot (% Unsatisfied UAVs vs Delay vs Serving BSs) ----
print("\nGenerating Fig 7 (3D Bar Plot of % Unsatisfied UAVs) ...")
DELAY_SWEEP_MS = list(range(25, 201, 25))  # Shared delay data: 25, ..., 200 ms
FIG7_MAX_DELAY_MS = 100  # Fig. 7 displays only the 25--100 ms range.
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

fig = plt.figure(figsize=(11.5, 7.5))
ax = fig.add_subplot(111, projection="3d")

fig7_delays = [delay for delay in DELAY_SWEEP_MS if delay <= FIG7_MAX_DELAY_MS]
n_delays = len(fig7_delays)
n_bs = len(all_serving_bs)

x_grid, y_grid = np.meshgrid(np.arange(n_delays), np.arange(n_bs))
x_flat = x_grid.flatten()
y_flat = y_grid.flatten()
z_flat = np.zeros_like(x_flat)

dx = 0.55
dy = 0.55
dz = bs_uav_unsat_matrix[:, :n_delays].flatten()

# Light, bright colors per site/BS
light_palette = ["#9ecae1", "#a1d99b", "#fdae6b", "#fcc5c0"] # Light Blue, Light Green, Light Orange, Light Pink
bar_colors = [light_palette[y % len(light_palette)] for y in y_flat]

ax.bar3d(x_flat - dx/2, y_flat - dy/2, z_flat, dx, dy, dz,
         color=bar_colors, alpha=0.92, edgecolor="#2b2b2b", linewidth=0.7)

# Use the actual deployment number for each serving BS, without a text
# prefix, so the y-axis remains compact and matches the map identifiers.
y_site_labels = [str(b // 3 + 1) for b in all_serving_bs]

ax.set_xticks(np.arange(n_delays))
ax.set_xticklabels(fig7_delays, rotation=0, fontsize=FS_TICK)
ax.set_xlim(-0.5, n_delays - 0.5)
ax.set_yticks(np.arange(n_bs))
ax.set_yticklabels(y_site_labels, fontsize=FS_TICK)
ax.tick_params(axis="z", labelsize=FS_TICK)
ax.set_zlim(0, 105)

# Increase the separation between each axis title and its tick labels.
ax.tick_params(axis="x", pad=8)
ax.tick_params(axis="y", pad=8)
ax.tick_params(axis="z", pad=8)
ax.set_xlabel("Delay deadline $D_{cell}$ (ms)", fontsize=FS_LABEL, labelpad=20)
ax.set_ylabel("Serving BS Site", fontsize=FS_LABEL, labelpad=22)
ax.set_zlabel("Unsatisfied UAVs (%)", fontsize=FS_LABEL, labelpad=16)
ax.view_init(elev=24, azim=-42)

fig.subplots_adjust(left=0.06, right=0.94, top=0.98, bottom=0.08)
fig.savefig(os.path.join(RESULTS_DIR, "fig7_uav_unsatisfied_vs_delay.eps"), format="eps", dpi=300, bbox_inches="tight", pad_inches=0.0)
fig.savefig(os.path.join(RESULTS_DIR, "fig7_uav_unsatisfied_vs_delay.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
plt.close(fig)

# ---- Fig 8: 4-Panel Comprehensive Pedagogical Demonstration ------------
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

user_labels_demo = [f"G{i}" for i in range(1, 7)] + [f"U{i}" for i in range(1, 6)]
demo_claims = np.array([24.0]*6 + [15.0]*5)
demo_weights = np.array([1.0]*6 + [1.0]*5)
demo_half = demo_claims / 2.0
F_demo = demo_claims.sum()  # 219 PRBs

def solve_algo2_demo(N_b, claims=demo_claims, weights=demo_weights):
    F_b = claims.sum()
    x = np.zeros(len(claims))
    if F_b <= N_b:
        uav_mask = np.array([False]*6 + [True]*5)
        for i in range(len(claims)):
            if uav_mask[i]:
                x[i] = claims[i]
        rem = N_b - claims[uav_mask].sum()
        cg = claims[~uav_mask]
        nu_star = rem / len(cg)
        x[~uav_mask] = np.maximum(cg, nu_star)
        return x, "water_filling", nu_star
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
        return np.minimum(claims / 2.0, lam * weights), "scarcity", lam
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
        return claims - np.minimum(claims / 2.0, mu / weights), "relative_abundance", mu

# Panel (a): Regime transition diagram vs PRB budget
budget_x = np.linspace(40, 320, 100)
ax_a = axes[0][0]
ax_a.axvspan(40, F_demo/2.0, color="tab:red", alpha=0.20, label=r"Scarcity ($N_b \leq F_b/2$)")
ax_a.axvspan(F_demo/2.0, F_demo, color="tab:orange", alpha=0.20, label=r"Relative Abundance ($F_b/2 < N_b < F_b$)")
ax_a.axvspan(F_demo, 320, color="tab:blue", alpha=0.20, label=r"Water-Filling ($N_b \geq F_b$)")
ax_a.axvline(F_demo/2.0, color="tab:red", linestyle="--", linewidth=1.5)
ax_a.text(F_demo/2.0 + 2, 0.75, r"$F_b/2=109.5$", fontsize=FS_ANNOT, color="darkred")
ax_a.axvline(F_demo, color="tab:blue", linestyle="--", linewidth=1.5)
ax_a.text(F_demo + 2, 0.75, r"$F_b=219.0$", fontsize=FS_ANNOT, color="darkblue")

gue_curve = [solve_algo2_demo(b)[0][0] for b in budget_x]
uav_curve = [solve_algo2_demo(b)[0][6] for b in budget_x]
ax_a.plot(budget_x, gue_curve, color="tab:blue", lw=2.2, label=r"GUE Allocation $n_g$ ($c_g=24$)")
ax_a.plot(budget_x, uav_curve, color="tab:purple", lw=2.2, linestyle="-.", label=r"UAV Allocation $n_u$ ($c_u=15$)")

ax_a.set_xlabel("Total Available PRB Budget $N_b$", fontsize=FS_LABEL)
ax_a.set_ylabel("Allocated PRBs $n_e$", fontsize=FS_LABEL)
ax_a.set_title(r"(a) Algorithm 2 Allocation Regimes vs PRB Supply $N_b$ ($F_b=219$)", fontsize=FS_LABEL)
ax_a.legend(fontsize=FS_LEGEND, loc="upper left")
ax_a.grid(alpha=0.3)

def draw_regime_panel(ax, N_b, panel_letter, regime_name, param_name):
    alloc, reg, param = solve_algo2_demo(N_b)
    xidx = np.arange(len(user_labels_demo))
    w = 0.22
    eq_split = [N_b / len(user_labels_demo)] * len(user_labels_demo)
    
    ax.bar(xidx - 1.5*w, demo_claims, w, label=r"Claim $c_e$", color="skyblue", edgecolor="black")
    ax.bar(xidx - 0.5*w, demo_half, w, label=r"Half-claim $c_e/2$", color="#dddddd", edgecolor="gray", hatch="//")
    ax.bar(xidx + 0.5*w, alloc, w, label=r"Allocated $n_e$", color="coral", edgecolor="black")
    ax.bar(xidx + 1.5*w, eq_split, w, label=r"Equal split $N_b/|U|$", color="gold", edgecolor="black")
    
    ax.set_xticks(xidx)
    ax.set_xticklabels(user_labels_demo, fontsize=FS_TICK)
    ax.set_ylabel("PRBs", fontsize=FS_LABEL)
    ax.set_title(f"({panel_letter}) {regime_name} ($N_b={N_b}$, $F_b={F_demo:.0f}$, {param_name}={param:.2f})", fontsize=FS_LABEL)
    ax.legend(fontsize=FS_LEGEND, loc="upper right", ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_ylim(0, max(max(alloc), max(eq_split), max(demo_claims)) * 1.25)

draw_regime_panel(axes[0][1], 300, "b", "Water-Filling / Abundance", r"$\nu^*$")
draw_regime_panel(axes[1][0], 90, "c", "Talmudic Scarcity ($N_b \leq F_b/2$)", r"$\lambda^*$")
draw_regime_panel(axes[1][1], 160, "d", "Talmudic Relative Abundance ($N_b > F_b/2$)", r"$\mu^*$")

fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig8_alloc_regimes.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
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
    ax.set_xlim(0, 50)
    ax.set_xlabel("User downlink throughput (Mbps)")
    ax.set_ylabel("CDF")
    ax.set_title(f"({SCEN_NICE[r][0]}) {SCEN_NICE[r][1]}\nCDF of downlink throughput ({MONTE_CARLO_REALIZATIONS} realizations)", fontsize=FS_TICK)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=FS_LEGEND)
    ax.set_xlim(0, 50)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, f"fig{SCEN_FIG_BASE[r]}_{SCEN_PREFIX[r]}_cdf.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)

# ---- Fig 10: Talmudic Scarcity Scenario PRB Allocation -----------------
gue_claims_10 = np.array([26.0, 24.0, 28.0, 25.0, 24.0, 27.0])
uav_claims_10 = np.array([15.0, 14.0, 16.0, 15.0, 15.0])
claims_10 = np.concatenate([gue_claims_10, uav_claims_10])
weights_10 = np.ones(len(claims_10))
half_claims_10 = claims_10 / 2.0
F_b_10 = claims_10.sum()
N_b_10 = 95.0

hi0 = float(np.max(claims_10 / (2.0 * weights_10)))
lo, hi = 0.0, hi0
for _ in range(80):
    mid = 0.5 * (lo + hi)
    if np.minimum(claims_10 / 2.0, mid * weights_10).sum() < N_b_10:
        lo = mid
    else:
        hi = mid
lam_star_10 = 0.5 * (lo + hi)
alloc_10 = np.minimum(claims_10 / 2.0, lam_star_10 * weights_10)
equal_split_10 = [N_b_10 / len(user_labels_demo)] * len(user_labels_demo)

xidx_demo = np.arange(len(user_labels_demo))
w_demo = 0.22

fig, ax = plt.subplots(figsize=(12, 5.5))
ax.bar(xidx_demo - 1.5*w_demo, claims_10, w_demo, label=r"Claimed PRBs $c_e$", color="skyblue", edgecolor="black")
ax.bar(xidx_demo - 0.5*w_demo, half_claims_10, w_demo, label=r"Half-claim $c_e/2$", color="#e0e0e0", edgecolor="gray", hatch="//")
ax.bar(xidx_demo + 0.5*w_demo, alloc_10, w_demo, label=r"Allocated PRBs $n_e$ (Scarcity)", color="coral", edgecolor="black")
ax.bar(xidx_demo + 1.5*w_demo, equal_split_10, w_demo, label=r"Equal split $N_b/|U|$", color="gold", edgecolor="black")
ax.axhline(UAV_MAX_PRBS, color="red", linestyle="--", linewidth=1.2, label=f"Max User PRB Cap ($n_a^{{max}}={UAV_MAX_PRBS}$)")

ax.set_xticks(xidx_demo)
ax.set_xticklabels(user_labels_demo, fontsize=FS_TICK)
ax.set_xlabel("Sample Users (6 Active GUEs + 5 Active UAVs)", fontsize=FS_LABEL)
ax.set_ylabel("PRBs", fontsize=FS_LABEL)
ax.set_ylim(0, max(claims_10) * 1.25)
ax.set_title(f"Talmudic Scarcity Scenario ($F_b={F_b_10:.0f} > N_b={N_b_10:.0f},\\; N_b \\leq F_b/2,\\; \\lambda^*={lam_star_10:.2f}$)", fontsize=FS_TITLE, pad=10)
ax.legend(fontsize=FS_LEGEND, loc="upper right", ncol=2)
ax.grid(axis="y", linestyle="--", alpha=0.5)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig10_scarcity_prb_allocation.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
fig.savefig(os.path.join(RESULTS_DIR, "fig10.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
plt.close(fig)

# ---- Fig 13: Talmudic Relative Abundance Scenario PRB Allocation -------
N_b_13 = 160.0
target_loss_13 = F_b_10 - N_b_13
hi0 = float(np.max(claims_10 / (2.0 * weights_10)))
lo, hi = 0.0, hi0
for _ in range(80):
    mid = 0.5 * (lo + hi)
    if np.minimum(claims_10 / 2.0, mid / weights_10).sum() < target_loss_13:
        lo = mid
    else:
        hi = mid
mu_star_13 = 0.5 * (lo + hi)
alloc_13 = claims_10 - np.minimum(claims_10 / 2.0, mu_star_13 / weights_10)
equal_split_13 = [N_b_13 / len(user_labels_demo)] * len(user_labels_demo)

fig, ax = plt.subplots(figsize=(12, 5.5))
ax.bar(xidx_demo - 1.5*w_demo, claims_10, w_demo, label=r"Claimed PRBs $c_e$", color="skyblue", edgecolor="black")
ax.bar(xidx_demo - 0.5*w_demo, half_claims_10, w_demo, label=r"Half-claim $c_e/2$", color="#e0e0e0", edgecolor="gray", hatch="//")
ax.bar(xidx_demo + 0.5*w_demo, alloc_13, w_demo, label=r"Allocated PRBs $n_e$ (Rel. Abundance)", color="coral", edgecolor="black")
ax.bar(xidx_demo + 1.5*w_demo, equal_split_13, w_demo, label=r"Equal split $N_b/|U|$", color="gold", edgecolor="black")
ax.axhline(UAV_MAX_PRBS, color="red", linestyle="--", linewidth=1.2, label=f"Max User PRB Cap ($n_a^{{max}}={UAV_MAX_PRBS}$)")

ax.set_xticks(xidx_demo)
ax.set_xticklabels(user_labels_demo, fontsize=FS_TICK)
ax.set_xlabel("Sample Users (6 Active GUEs + 5 Active UAVs)", fontsize=FS_LABEL)
ax.set_ylabel("PRBs", fontsize=FS_LABEL)
ax.set_ylim(0, max(claims_10) * 1.25)
ax.set_title(f"Talmudic Relative Abundance Scenario ($F_b={F_b_10:.0f} > N_b={N_b_13:.0f},\\; N_b > F_b/2,\\; \\mu^*={mu_star_13:.2f}$)", fontsize=FS_TITLE, pad=10)
ax.legend(fontsize=FS_LEGEND, loc="upper right", ncol=2)
ax.grid(axis="y", linestyle="--", alpha=0.5)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig13_relative_abundance_prb_allocation.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
fig.savefig(os.path.join(RESULTS_DIR, "fig13.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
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
    ax.set_xticklabels(DELAY_SWEEP_MS, rotation=45, fontsize=FS_TICK)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(-2, 102)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=FS_LEGEND, loc="best", frameon=True, framealpha=0.95, edgecolor="0.8")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, f"fig{SCEN_FIG_BASE[r] + 2}_{SCEN_PREFIX[r]}_uav_unsatisfied_vs_delay.png"), dpi=150, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)

# ======================================================================
# 4. Summary Output
# ======================================================================
summary = {
    "carrier_freq_ghz": CARRIER_FREQ,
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
