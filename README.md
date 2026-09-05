# UAV-Corridor

Python simulation of the paper **"Analysis of Cellular-Connected UAV Corridor"**
(T. S. Rawat, P. K. Bishoyi, IIT Jodhpur, 2026). It reproduces the paper's
system model and runs the proposed **two-stage alternating optimization
(Algorithm 3)** over the vertical antenna tilt and per-cell PRB allocation
for a cellular network serving legacy ground users (GUEs) and UAV corridors.

## What was fixed

The repository's original code could not run the simulation and did not match
the paper's model. Key corrections:

| # | Issue in original code | Fix |
|---|------------------------|-----|
| 1 | Only 21 BSs deployed (`[0,0,x]` + 6 sites); paper says **19 sites × 3 sectors = 57 BSs**, two tiers around origin | Hexagonal 2-tier layout in `config.py`, 57 BSs (`bs_count = 57`) |
| 2 | `UAV_corridors` used `[xmin, xmax, ymin, ymax]` but `UAVcorridor` sampled `x ∈ [xmin,xmax]`, `y ∈ [ymin,ymax]` fine; however corridors 3/4 were ordered `[80,120]` & `[280,320]` whereas deployment map used `[80,120]`/`[120,80]` inconsistently | Corridor coords & heights follow the paper table (Q1/Q4 150 m, Q2/Q3 120 m); `UAV_corridor_heights` explicit |
| 3 | Corridor users placed at `corridor.height` via default `UAV(corridor=...)`; corridor `coord` was `[xmin,xmax,ymin,ymax]` (2D region at altitude `height`) | No change needed — `UAV` samples `x,y` uniformly in the corridor rect and height comes from the corridor |
| 4 | `BaseStation` unused params (freq=3.5 vs paper 2 GHz, Amax=8 dBi vs 14 dBi, theta=10° fixed) | `A_MAX=14`, `TX_POWER_DBM=43`, `CARRIER_FREQ=2`, `THETA_3DB=10°`, `PHI_3DB=65°`, `BS_HEIGHT=25` |
| 5 | Path-loss used `a,b,c` with `PL = a + b*log10(d) + c*log10(f)` and `c=20`; paper `PL = a_q + b_q*log10(d3D)` with `a={38.42 (GUE),34.02 (UAV)}`, `b={30,22}` | `func/model.py` uses paper Eq. (6) exactly |
| 6 | Shadowing `rng` re-seeded per call, small-scale fading used a custom tapped-delay model with hardcoded `k_factor` etc. Paper: GUE NLoS Rayleigh fading, UAV pure LoS | `refresh_channels()` draws log-normal shadow (6 dB GUE / 4 dB UAV) and `|h|² = Exp(1)` (GUE) / `1` (UAV) per (user, BS) link — Eq. (7) |
| 7 | Antenna gain Eq. (2)/(3) used `[elevation - theta]` but theta was a *metal tilt* 10° (beam points down); reference paper defines **positive = up-tilt**, `θ₃dB=10°, φ₃dB=65°`, `A = Amax + A^V + A^H` with no sidelobe cap | `theta` is the electrical tilt (rad); `vertical_gain(elev, theta) = -12*((elev-theta)/θ3dB)²`; optional 30 dB 3GPP cap via `ANTENNA_PATTERN_CAP_DB` |
| 8 | `SINR()` was computed per user with per-call RNG — extremely slow and non-reproducible; user association was by RSS but computed with a stale/uninitialized `user.SINR` (0) | Vectorized per-(user, BS) channel snapshot; association by largest average RSS Eq. (9); `sinr_matrix()` vectorized |
| 9 | `UAV` were assigned to a BS only if within `servingradius` (250 m) — most UAVs got **no BS** | Association by best average RSS (no arbitrary radius) |
| 10 | `set_claims()` GUE claim used `max(ceil(λ L / Λ_b N_b), random(12,30))` — not Eq. (15) | `c_g = (Λ_g/Λ_b) N_b^{GUE,min}` Eq. (15); `N_b^{GUE,min}` from Proposition 1/Eq. (14); UAV `n_a^min` from Eq. (27) |
| 11 | Noise evaluated over 100 MHz (`channel_bandwidth=100`) → SINR massively inflated; paper SINR is per PRB (`B_PRB=360 kHz`) | `SINR` uses `B_PRB = 360 kHz` per-PRB noise (Eq. 7) |
| 12 | `minimumservicerate()` (Eq. 12) used wrong second moment and `D_cell = 200 ns` (makes Eq. 14 infeasible) | Corrected `E[L²]`, `C²_L` (Eq. 9), `D_cell = 50 ms` (labeled assumption — see below) |
| 13 | `prballocation()` fed UAVs with `network.maximumprbnongue` as the claim, not `n_a^min`; Algorithm 3 repeated 500-iter gradient calls with prints (hours) and converged only on PRB change (assoc/tilt never changed) | UAV claims = `n_a^min` (Eq. 27); Algorithm 3 re-associates/refreshes claims every outer iteration, convergence on all three deltas |
| 14 | Gradient ascent used an *empty/disabled* derivative (old code commented out) and a wrong cell link (Optimized `sinr_for_users` used global best BS, not the cell's own users); no tilt bounds | Gradient Eq. (25) implemented with bounded step and projection onto `[θ_min, θ_max]` (paper: uplink positive); surrogate gradient on sidelobe plateau to avoid zero-gradient stalls |
| 15 | `empirical_cdf` and plotting ok; throughput CDF loop computed only `umac.basestations[0]` | CDF computed per realization over **all** user/BS allocations, separating feasible (`F_b ≤ N_b`) and deficit (`F_b > N_b`) regimes |
| 16 | `main.py` printed ~100k lines (claims per realization) and did no summary | Clean output; `results/summary.json` + 6 figures |
| 17 | GUE placement was inside `servingradius` of a BS (non-uniform, hyperconcentrated); paper distributes GUEs uniformly over `QG = [-750,750]²` | `GUE_PER_SITE = 50` GUEs scattered uniformly in a 250 m disk around each of the 19 sites (950 GUEs) — requested deployment change; uniform-over-`QG` kept as the `GroundUser` fallback |

## Model / paper assumptions

The paper's Results section is **empty**, so absolute numbers are not
reproducible from the paper text alone. Parameters that the paper does not
specify are set to representative values and are labeled in `config.py`:

- `D_CELL = 0.05 s` (mean cell-level sojourn-time requirement, Prop. 1).
  The original repository value of 200 ns is physically impossible with
  Eq. (14) (`N_GUE,min ≥ 275` for every cell).
- `BARRIER_STRENGTH = 10.0` (κ in Eq. 23). Only "κ > 0" is specified; κ=10
  reliably drives the UAV-corridor constraint to feasibility. κ=3 (repo
  default) converges but leaves UAV rates below `R_min^u`.
- `uav_count = 3` per corridor (original repo); the paper discretizes
  corridor points but does not give an exact count. UAVs are placed
  **non-overlapping**: each 800 m × 40 m corridor is split into `UAV_POOL_MAX = 10`
  equal 80 m slots along y, one UAV per slot (jittered within the middle 40 m,
  random across the 40 m width, ≥40 m separation); `uav_count = 3` uses slots
  0, 4, 9 so the 3-UAV network is a subset of the 10-UAV comparison network
  (see Fig 1 and Figs 11/14).
- `GUE_PER_SITE = 50` and `GUE_CLUSTER_RADIUS = ISD/2 = 250 m`, i.e.
  **950 GUEs** (50 per site, uniform disk around each of the 19 sites).
  This replaces the paper's uniform-over-`QG = [-750,750]²` deployment at
  the user's request; the uniform placement remains as the `GroundUser`
  fallback.
- `MONTE_CARLO_REALIZATIONS = 1000` for the throughput CDF.

## Running

```bash
pip install numpy matplotlib
python3 main.py
```

Output figures and machine-readable summary are written to `results/`.

## Results (one representative run)

| Metric (same channel realization) | θ = 0 baseline | Algorithm 3 |
|---|---|---|
| GUE mean throughput | 4.67 Mbps | **12.01 Mbps** |
| UAV mean throughput | 3.85 Mbps | **6.97 Mbps** |
| UAV **min** throughput | 0.61 Mbps | **1.14 Mbps** |
| UAVs meeting `R_min^u = 10 Mbps` | 0% | **50.0%** |
| Cells with `F_b > N_b` (deficit) | 38 | 7 |

(With the denser 950-GUE deployment the tilt-only Algorithm 3 can no longer
satisfy every corridor UAV — see Figs 11/14 for the regime-wise picture.)

Algorithm 3 converges in 6 outer iterations (tilt delta → 0°, association
switches → 0, PRB delta → 0). Per-user CDF (1000 channel realizations)
shows the feasible regime `F_b ≤ N_b` achieves ~13.1 Mbps (GUE) / 10.24 Mbps
(UAV) mean vs 5.9 / 6.8 Mbps in the deficit regime `F_b > N_b`, where the
weighted-Talmud rule activates. UAVs are placed **non-overlapping** inside each
corridor (800 m corridor split into 10 equal 80 m slots, one UAV per slot with
≥40 m separation, random across the 40 m width; the 3-UAV/corridor network uses
slots 0, 4, 9 so it is a subset of the 10-UAV/corridor pool) and shown in Fig 1
as gold triangles with IDs.

### Result figures (`results/`)

| File | Content |
|---|---|
| `fig1_system_model.png` | Simulated deployment (57 BSs, 950 GUEs = 50 per site in 250 m disks, 4 corridors, **non-overlapping UAVs** — one per 80 m slot, ≥40 m apart, gold ▲ with IDs; dashed square = paper region `Q_G`) |
| `fig2_convergence.png` | Algorithm 3 convergence (tilt / association / PRB) |
| `fig3_tilts.png` | Optimized vertical tilts per site |
| `fig4_throughput_cdf.png` | CDF per user type (GUE/UAV) × PRB regime (`F_b ≤ N_b`, `F_b > N_b`) |
| `fig5_prb_allocation.png` | Per-cell PRB allocation (claims vs allocated vs equal) |
| `fig6_baseline_vs_optimized.png` | θ = 0 baseline vs Algorithm 3 |
| `fig7_uav_unsatisfied_vs_delay.png` | % UAVs below `R_min^u` vs delay deadline — **updated** overall 3 vs 10 UAVs/corridor (no title, `θ*` only: blue 3 UAVs/corridor, green dash-dot ▲ 10 UAVs/corridor; x-label “Delay deadline (ms)”) |
| `fig7b_10uav_uav_unsatisfied_vs_delay.png` | Dedicated 10-UAV overall version of Fig 7 (same axes, 40 UAVs total; gray `θ=0`, blue `θ*`) — identical to Fig 15 |
| `fig8_alloc_regimes.png` | Algorithm 2 allocation regimes at `θ*` (water-filling vs weighted-Talmud scarcity/relative-abundance) |
| `fig9_scarcity_cdf.png` | Scenario (A) `F_b > N_b`, `N_b ≤ F_b/2` (Talmud scarcity) — CDF of GUE/UAV throughput; blue/red = 3 UAVs/corridor, green/olive dash-dot = 10 UAVs/corridor |
| `fig10_scarcity_prb_allocation.png` | Scenario (A) — per-cell claim / half-claim / allocated PRBs (rep. cell, `λ*`) |
| `fig11_scarcity_uav_unsatisfied_vs_delay.png` | Scenario (A) — % UAVs below `R_min^u` vs delay deadline (template as given image: title “Talmudic scarcity ($F_b > N_b, N_b \leq F_b/2$)”, x-label “Delay deadline $D_{cell}$ (ms) — max delay a UAV can afford”, y-label “UAVs below $R_{min}^u$ (%)”; blue `o-` Proposed Algorithm ($\theta^*$) 3 UAVs/corridor, green `^-.` Proposed Algorithm ($\theta^*$, 10 UAVs/corridor); no $\theta=0$) |
| `fig12_relative_abundance_cdf.png` | Scenario (B) `F_b > N_b`, `N_b > F_b/2` (Talmud relative-abundance) — CDF of GUE/UAV throughput; blue/red = 3 UAVs/corridor, green/olive dash-dot = 10 UAVs/corridor |
| `fig13_relative_abundance_prb_allocation.png` | Scenario (B) — per-cell claim / half-claim / allocated PRBs (rep. cell, `μ*`) |
| `fig14_relative_abundance_uav_unsatisfied_vs_delay.png` | Scenario (B) — % UAVs below `R_min^u` vs delay deadline (template as given image, title “Talmudic relative abundance ($F_b > N_b, N_b > F_b/2$)”; same axes/style as Fig 11: blue `o-` Proposed Algorithm ($\theta^*$) 3 UAVs/corridor, green `^-.` Proposed Algorithm ($\theta^*$, 10 UAVs/corridor); no $\theta=0$) |
| `fig15_10uav_uav_unsatisfied_vs_delay.png` | Overall 10-UAV counterpart of Fig 7 (same axes, 40 UAVs total; gray `θ=0`, blue `θ*`) — alias of Fig 7b |

### Requested deficit scenarios (Figs 9–14, one figure set per scenario)

| Scenario | Reference | Criterion | Rep. cell | Mean GUE rate | Mean UAV rate | UAV claims satisfied | Full claim | UAVs meeting `R_min^u` |
|---|---|---|---|---|---|---|---|---|
| (A) Talmud scarcity | θ = 0 (baseline) | `F_b > N_b`, `N_b ≤ F_b/2` (Eq. 33) | BS 38, F_b = 1535, 20 GUEs + 2 UAVs | 2.42 Mbps | 1.88 Mbps | 10.8% | 0% | 0% |
| (B) Talmud relative-abundance | θ* (optimized) | `F_b > N_b`, `N_b > F_b/2` (Eq. 34) | BS 0, F_b = 409, 0 GUEs + 6 UAVs | 5.93 Mbps | 7.42 Mbps | 82.2% | 0% | 0% |

Each regime is demonstrated at the reference state where its cells
actually serve the corridor UAVs (see the paragraph below).

Each scenario gets its own CDF (figs 9/12), PRB-allocation (figs 10/13) and
UAV-unsatisfaction-vs-delay (figs 11/14, same style as Fig 7) figure.
Figs 9/12 additionally overlay the same per-scenario CDFs computed on the
**10 UAVs/corridor** comparison network (same reference state, same 1000
realizations, same non-overlapping slotted positions): in scenario (A) the
extra UAV load pushes the UAV mean from 1.88 to 1.22 Mbps (claims satisfied
10.8% → 5.6%), in scenario (B) from 7.42 to 6.19 Mbps (82.2% → 67.6%); the GUE
CDFs are nearly unchanged since the GUE deployment is identical.
Scenario (A) can satisfy only ~10.8% of UAV claims — the scarcity phase
`x_e = min(c_e/2, λω_e)` (Eq. 33) caps every user at half its claim; the
representative cell has `F_b = 1535`. Scenario (B) satisfies ~82.2% of UAV
claims via `x_e = c_e − min(c_e/2, μ/ω_e)` (Eq. 34) at `F_b = 409`, yet in
**both** cases 0% of UAVs reach `R_min^u` because the Talmud rule spreads the
deficit proportionally instead of protecting the corridor constraint.

*Reference states.* With 50 GUEs clustered around each site, the two Talmud
deficit regimes of the corridor cells live at *different* deployment states:
at θ = 0 all corridor cells are pushed into scarcity, at θ* the corridor
UAVs are served by relative-abundance cells (partly UAV-only cells). Each
regime is therefore demonstrated at the reference where its cells carry the
corridor UAVs — **scarcity at θ = 0**, **relative-abundance at θ*** (both at
`D_cell`); this also defines the fixed UAV sets of Figs 11/14 (deficit-
majority vote over 100 channel realizations: scarcity = 12 of 12 UAVs,
relative-abundance = 12 of 12; each corridor's UAVs are non-overlapping with
≥40 m along-corridor separation). The 10-UAV/corridor comparison uses the same
slotted pool (scarcity = 40 of 40 UAVs; relative-abundance = 0 of 40 — at
θ* no 10-UAV cell falls in relative-abundance, so its Fig 11 curve is drawn
and Fig 14 shows "no UAV in this regime").

Fig 11/14 now use the **template of the given image** (title “Talmudic
scarcity/relative abundance ($F_b > N_b, N_b \leq/ > F_b/2$)”, x-label
“Delay deadline $D_{cell}$ (ms) — max delay a UAV can afford”, y-label
“UAVs below $R_{min}^u$ (%)”, grid light, legend `Proposed Algorithm
($\theta^*$)` blue `o-` vs `Proposed Algorithm ($\theta^*$, 10 UAVs/corridor)`
green `^-.`; no $\theta=0$ baseline) but count only the UAVs of the given
regime (fixed at its reference), so the scenario membership stays fixed across
the delay sweep. Each figure also carries the **comparison network with 10 UAVs
per corridor** (40 UAVs total instead of 12, same 950-GUE deployment),
optimized and swept in exactly the same way (scarcity set: 40 of 40 UAVs;
relative-abundance set: 0 of 40 UAVs — 10-UAV green curve shows
“no UAV in this regime” for Fig 14). Algorithm 3 lifts the 3-UAV/corridor UAVs
from ~27–33% (Fig 11) / ~27–33% (Fig 14, same 12 UAVs) unsatisfied, but the
10-UAV/corridor network stays at ~96–100% (scarcity) across the whole delay
sweep and has no relative-abundance UAVs — the corridor-load limit of the
tilt-only scheme.

### Allocation regimes (Fig 8)

Algorithm 2 operates in three regimes, and all three occur in the optimized
network at `θ*` (sum(n_e)/sum(c_e) = % of total claimed PRBs granted):

| Regime | Criterion | Cells | Mean `F_b` | sum(n)/sum(c) | UAVs meeting `R_min^u` |
|---|---|---|---|---|---|
| Water-filling | `F_b ≤ N_b` (Eqs. 30–31) | 50 | 132 | 193% (surplus) | 100% |
| Weighted-Talmud, scarcity | `F_b > N_b`, `N_b ≤ F_b/2` (Eq. 33) | 2 | 958 | 28% | 0% |
| Weighted-Talmud, relative-abundance | `F_b > N_b`, `N_b > F_b/2` (Eq. 34) | 5 | 340 | 80% | 0% |

Fig 8 shows (a) the cell distribution across regimes, and per-cell claim /
half-claim / allocated PRBs for one representative cell of each regime,
with the bisection parameters `ν*`, `λ*`, `μ*` (Eqs. 31, 33, 34).

### Delay-deadline sweep (Fig 7 — updated, plus Fig 15)

The delay requirement `D_cell` enters the model through the GUE PRB
reservation `N_b^GUE,min` (Eq. 14 → Eq. 15), which raises the demand `F_b`
and pushes more cells into the deficit regime where UAV claims are
under-served. **Fig 7** sweeps `D_cell` (keeping the optimized tilts `θ*`)
and reports the % of UAVs whose achieved rate is below `R_min^u = 10 Mbps`.
**Updated per request:** Fig 7 has **no title**, **no `θ=0` curve**, x-label
is simply “Delay deadline (ms)”, and shows only `θ*`: blue 3 UAVs/corridor
vs green dash-dot ▲ 10 UAVs/corridor (same overlay style as Figs 11/14).
A stricter (smaller) deadline increases UAV unsatisfaction (3-UAV
Algorithm 3 27.7% → 32.7% → 27.5% across 5–200 ms; 10-UAV Algorithm 3
≈96–100% unsatisfied overall — the same green curve shown alone in the
**new Fig 15 / Fig 7b**: dedicated 10-UAV overall sweep, `θ=0` vs `θ*`, 40
UAVs total, with title and both curves).
