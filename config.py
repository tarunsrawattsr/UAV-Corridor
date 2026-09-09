"""Global simulation configuration for "Analysis of Cellular-Connected UAV Corridor".

All parameters follow the paper (and the reference system model in
S. Karimi-Bidhendi, G. Geraci, H. Jafarkhani, "Analysis of UAV Corridors in
Cellular Networks", ICC 2023), unless stated otherwise in README.md.
"""
import math
import numpy as np

pi, cos, sin = np.pi, np.cos, np.sin

rng = np.random.default_rng(seed=42)

# ----------------------------------------------------------------------
# Network deployment (paper Table: hexagonal grid, ISD=500 m, two tiers
# around the site at the origin, three sectors per site -> 57 BSs)
# ----------------------------------------------------------------------
ISD = 500.0

SITES = [(0.0, 0.0)]
for ring_r, angles in [
    (ISD, [0, 60, 120, 180, 240, 300]),                       # tier 1
    (2 * ISD, [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330]),  # tier 2
]:
    for a in angles:
        SITES.append((ring_r * cos(np.deg2rad(a)), ring_r * sin(np.deg2rad(a))))
SITES = sorted(set(SITES))          # 19 sites
assert len(SITES) == 19

SECTOR_AZIMUTHS = [0.0, 120.0, 240.0]          # degrees, fixed

# [x, y, phi]; three co-located sectors per site
bs_location = [
    [x, y, np.deg2rad(phi)]
    for (x, y) in SITES
    for phi in SECTOR_AZIMUTHS
]
bs_count = len(bs_location)                     # 57
assert bs_count == 57

# ----------------------------------------------------------------------
# UAV corridors (Two corridors: C1 vertical at 150m, C2 horizontal at 120m)
# For each corridor: [xmin, xmax, ymin, ymax] and the (fixed) altitude.
# ----------------------------------------------------------------------
UAV_corridors = [
    [-320, -280, -400, 400],
    [-320, 530, 500, 540],
]
UAV_corridor_heights = [150.0, 120.0]
uav_counts = [5, 10]                 # UAVs per corridor (5 for Corridor 1, 10 for Corridor 2)
uav_count = 5                        # Reference count

# ----------------------------------------------------------------------
# Ground users: 50 GUEs per site, scattered uniformly in a disk of radius
# ISD/2 = 250 m around each of the 19 site locations.
# ----------------------------------------------------------------------
QG = [-750.0, 750.0]                # paper region (kept for reference)
GUE_PER_SITE = 50
GUE_CLUSTER_RADIUS = ISD / 2.0      # 250 m
gue_count = len(SITES) * GUE_PER_SITE   # 19 * 50 = 950


def sample_gue_coords():
    """Uniformly scatter GUE_PER_SITE GUEs in a disk around each site."""
    points = []
    for x, y in SITES:
        for _ in range(GUE_PER_SITE):
            r = GUE_CLUSTER_RADIUS * math.sqrt(rng.uniform())
            a = rng.uniform(0.0, 2.0 * math.pi)
            points.append((x + r * math.cos(a), y + r * math.sin(a)))
    return points


# ----------------------------------------------------------------------
# UAV corridor positions: one fixed pool of UAV_POOL_MAX positions per
# corridor.
# ----------------------------------------------------------------------
UAV_POOL_MAX = 10


def sample_uav_coords():
    """Non-overlapping UAV positions per corridor.

    For vertical corridors (dy >= dx), slots along Y.
    For horizontal corridors (dx > dy), slots along X.
    """
    pool = []
    for cxmin, cxmax, cymin, cymax in UAV_corridors:
        dx = cxmax - cxmin
        dy = cymax - cymin
        if dy >= dx:
            slot = dy / UAV_POOL_MAX
            pts = []
            for k in range(UAV_POOL_MAX):
                yc = cymin + (k + 0.5) * slot
                pts.append((rng.uniform(cxmin, cxmax),
                            yc + rng.uniform(-0.25 * slot, 0.25 * slot)))
        else:
            slot = dx / UAV_POOL_MAX
            pts = []
            for k in range(UAV_POOL_MAX):
                xc = cxmin + (k + 0.5) * slot
                pts.append((xc + rng.uniform(-0.25 * slot, 0.25 * slot),
                            rng.uniform(cymin, cymax)))
        pool.append(pts)
    return pool


def uav_pool_indices(n):
    """Indices of n evenly spread slots out of the UAV_POOL_MAX pool."""
    n = min(n, UAV_POOL_MAX)
    return [int(round(v)) for v in np.linspace(0, UAV_POOL_MAX - 1, n)]

# ----------------------------------------------------------------------
# Channel (paper Table)
# ----------------------------------------------------------------------
A_MAX = 14.0            # dBi
TX_POWER_DBM = 43.0     # dBm
THETA_3DB = np.deg2rad(10.0)     # vertical half-power beamwidth
PHI_3DB = np.deg2rad(65.0)       # horizontal half-power beamwidth
BS_HEIGHT = 25.0
CARRIER_FREQ = 3.5      # GHz
# Standard 3GPP sidelobe cap of the antenna pattern (see [33] of the paper).
ANTENNA_PATTERN_CAP_DB = 30.0
# Path-loss intercepts: paper table is at 2 GHz; scale by 20 log10(f_c / 2 GHz)
# so free-space frequency dependence is included (carrier is folded into a_q).
_PL_FREQ_REF_GHZ = 2.0
_PL_FREQ_SCALE_DB = 20.0 * np.log10(CARRIER_FREQ / _PL_FREQ_REF_GHZ)  # ≈ 4.86 dB at 3.5 GHz
GUE_PATHLOSS_A = 38.42 + _PL_FREQ_SCALE_DB   # NLoS intercept at f_c
GUE_PATHLOSS_B = 30.0            # exponent 3.0
UAV_PATHLOSS_A = 34.02 + _PL_FREQ_SCALE_DB   # LoS intercept at f_c
UAV_PATHLOSS_B = 22.0            # exponent 2.2
GUE_SHADOW_STD = 6.0             # dB
UAV_SHADOW_STD = 4.0             # dB
NOISE_FIGURE = 9.0               # dB
# Thermal noise is evaluated over one PRB (SINR is per time-frequency PRB)
SUB_CARRIER_SPACING = 30e3       # 30 kHz
SUB_CARRIERS_PER_PRB = 12
PRB_BANDWIDTH = SUB_CARRIER_SPACING * SUB_CARRIERS_PER_PRB   # 360 kHz
PRB_COUNT = 275                  # N_b (100 MHz @ 30 kHz SCS)

def antenna_pattern_gain(angle_offset, half_beamwidth):
    """Eq. (2)/(3): -12*(offset/half_beamwidth)^2, with optional sidelobe cap."""
    g = 12.0 * (angle_offset / half_beamwidth) ** 2
    if ANTENNA_PATTERN_CAP_DB is not None:
        g = np.minimum(g, ANTENNA_PATTERN_CAP_DB)
    return -g


# Antenna tilt: positive = up-tilt, negative = down-tilt (reference paper)
TILT_MIN = np.deg2rad(-45.0)
TILT_MAX = np.deg2rad(45.0)
TILT_INIT = np.deg2rad(0.0)

# ----------------------------------------------------------------------
# Traffic model (M/G/1 cell-level queue, paper Sec. II.C)
# ----------------------------------------------------------------------
GUE_ARRIVAL_MIN = 2.0            # packets/s
GUE_ARRIVAL_MAX = 10.0
GUE_MEAN_PACKET_BITS = 0.1 * 1024 * 1024 * 8    # 0.1 MiB mean packet size
D_CELL = 0.05                    # 50 ms

# UAV corridor minimum downlink rate (Eq. 18) and max PRBs per UAV (Eq. 22)
UAV_CORRIDOR_MIN_RATES = [20e6, 35e6]     # Differentiated claims: C1=20 Mbps, C2=35 Mbps
UAV_MIN_DOWNLINK_RATE = 20e6              # Reference min rate
UAV_MAX_PRBS = 25                         # n_a^max

# ----------------------------------------------------------------------
# Optimization (Algorithms 1-3)
# ----------------------------------------------------------------------
LEARNING_RATE = 0.02             # eta_t (gradient step scale), Algo. 1
LEARNING_RATE_DECAY = 0.999      # kappa
GRADIENT_STEP_MAX = np.deg2rad(2.0)   # per-iteration tilt step cap (rad)
GRADIENT_MAX_ITER = 200
GRADIENT_TOL = 1e-4              # rad
BARRIER_STRENGTH = 10.0          # kappa in Eq. (23)
EPS1 = 1e-2                      # tilt convergence (rad) -> Algorithm 3
EPS2 = 0                         # association switches allowed
EPS3 = 1.0                       # PRB change tolerance
R_MAX = 25                       # outer iterations
MONTE_CARLO_REALIZATIONS = 1000  # for the throughput CDF
