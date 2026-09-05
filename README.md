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
| 17 | GUE placement was inside `servingradius` of a BS (non-uniform, hyperconcentrated); paper distributes GUEs uniformly over `QG = [-750,750]²` | Uniform placement over `QG` |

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
  corridor points but does not give an exact count.
- `gue_count = 500` (paper only gives the uniform density over `QG`).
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
| GUE mean throughput | 4.47 Mbps | **8.88 Mbps** |
| UAV mean throughput | 3.67 Mbps | **10.18 Mbps** |
| UAV **min** throughput | 1.01 Mbps | **10.00 Mbps** |
| UAVs meeting `R_min^u = 10 Mbps` | 0% | **100%** |
| Cells with `F_b > N_b` (deficit) | 25 | 12 |

Algorithm 3 converges in 6 outer iterations (tilt delta → 0°, association
switches → 0, PRB delta → 0). Per-user CDF (1000 channel realizations)
shows the feasible regime `F_b ≤ N_b` achieves ~10.3 Mbps mean vs ~5.2 Mbps
in the deficit regime `F_b > N_b`, where the weighted-Talmud rule activates.

### Result figures (`results/`)

| File | Content |
|---|---|
| `fig1_system_model.png` | Simulated deployment (57 BSs, corridors, users) |
| `fig2_convergence.png` | Algorithm 3 convergence (tilt / association / PRB) |
| `fig3_tilts.png` | Optimized vertical tilts per site |
| `fig4_throughput_cdf.png` | CDF per user type (GUE/UAV) × PRB regime (`F_b ≤ N_b`, `F_b > N_b`) |
| `fig5_prb_allocation.png` | Per-cell PRB allocation (claims vs allocated vs equal) |
| `fig6_baseline_vs_optimized.png` | θ = 0 baseline vs Algorithm 3 |
| `fig7_uav_unsatisfied_vs_delay.png` | % UAVs below `R_min^u` vs cell delay deadline `D_cell` |
| `fig8_alloc_regimes.png` | Algorithm 2 allocation regimes at `θ*` (water-filling vs weighted-Talmud scarcity/relative-abundance) |
| `fig9_scarcity_cdf.png` | Scenario (A) `F_b > N_b`, `N_b ≤ F_b/2` (Talmud scarcity) — CDF of GUE/UAV throughput |
| `fig10_scarcity_prb_allocation.png` | Scenario (A) — per-cell claim / half-claim / allocated PRBs (rep. cell, `λ*`) |
| `fig11_scarcity_uav_unsatisfied_vs_delay.png` | Scenario (A) — % UAVs below `R_min^u` vs delay deadline (Fig-7 style, scarcity-regime UAVs; gray θ=0, blue θ* 3 UAVs/corridor, green θ* 10 UAVs/corridor) |
| `fig12_relative_abundance_cdf.png` | Scenario (B) `F_b > N_b`, `N_b > F_b/2` (Talmud relative-abundance) — CDF of GUE/UAV throughput |
| `fig13_relative_abundance_prb_allocation.png` | Scenario (B) — per-cell claim / half-claim / allocated PRBs (rep. cell, `μ*`) |
| `fig14_relative_abundance_uav_unsatisfied_vs_delay.png` | Scenario (B) — % UAVs below `R_min^u` vs delay deadline (Fig-7 style, rel.-abundance UAVs; gray θ=0, blue θ* 3 UAVs/corridor, green θ* 10 UAVs/corridor) |

### Requested deficit scenarios (Figs 9–14, one figure set per scenario)

| Scenario | Criterion | Mean GUE rate | Mean UAV rate | UAV claims satisfied | Full claim | UAVs meeting `R_min^u` |
|---|---|---|---|---|---|---|
| (A) Talmud scarcity | `F_b > N_b`, `N_b ≤ F_b/2` (Eq. 33) | 3.48 Mbps | 4.88 Mbps | 41.5% | 0% | 0% |
| (B) Talmud relative-abundance | `F_b > N_b`, `N_b > F_b/2` (Eq. 34) | 5.26 Mbps | 7.09 Mbps | 82.0% | 0% | 0% |

Each scenario gets its own CDF (figs 9/12), PRB-allocation (figs 10/13) and
UAV-unsatisfaction-vs-delay (figs 11/14, same style as Fig 7) figure.
Scenario (A) can satisfy only ~41.5% of UAV claims — the scarcity phase
`x_e = min(c_e/2, λω_e)` (Eq. 33) caps every user at half its claim; the
representative cell has `F_b = 2407`, `λ* = 128.5`. Scenario (B) satisfies
~82% of UAV claims via `x_e = c_e − min(c_e/2, μ/ω_e)` (Eq. 34) at
`F_b = 292`, `μ* = 5.829`, yet in **both** cases 0% of UAVs reach `R_min^u`
because the Talmud rule spreads the deficit proportionally instead of
protecting the corridor constraint.

Fig 11/14 use the same axes as Fig 7 (% UAVs below `R_min^u` vs `D_cell`,
θ=0 baseline vs Algorithm 3) but count only the UAVs whose serving cells
belong to the given regime (scarcity / relative-abundance) at the reference
point `θ*, D_cell`, so the scenario membership stays fixed across the delay
sweep.

Each of Figs 11/14 also carries a third curve: **Algorithm 3 on a comparison
network with 10 UAVs per corridor** (40 UAVs total instead of 12), optimized
and swept in exactly the same way. The 10-UAV/corridor network is pushed
well into the deficit regime (only 10 of 40 UAVs land in relative-abundance
cells, 30 in scarcity cells), and the tilt-only Algorithm 3 can no longer
raise UAV rates enough — unsatisfaction stays at ~100% in the scarcity
regime and ~72–80% in the relative-abundance regime across the whole delay
sweep, versus ~62% and ~36–47% for 3 UAVs/corridor. This shows the
corridor-load limit of the proposed scheme.

### Allocation regimes (Fig 8)

Algorithm 2 operates in three regimes, and all three occur in the optimized
network at `θ*` (sum(n_e)/sum(c_e) = % of total claimed PRBs granted):

| Regime | Criterion | Cells | Mean `F_b` | sum(n)/sum(c) | UAVs meeting `R_min^u` |
|---|---|---|---|---|---|
| Water-filling | `F_b ≤ N_b` (Eqs. 30–31) | 22 | 163 | 157% (surplus) | 100% |
| Weighted-Talmud, scarcity | `F_b > N_b`, `N_b ≤ F_b/2` (Eq. 33) | 2 | 1416 | 19% | 0% |
| Weighted-Talmud, relative-abundance | `F_b > N_b`, `N_b > F_b/2` (Eq. 34) | 10 | 346 | 79% | 0% |

Fig 8 shows (a) the cell distribution across regimes, and per-cell claim /
half-claim / allocated PRBs for one representative cell of each regime,
with the bisection parameters `ν*`, `λ*`, `μ*` (Eqs. 31, 33, 34).

### Delay-deadline sweep (Fig 7)

The delay requirement `D_cell` enters the model through the GUE PRB
reservation `N_b^GUE,min` (Eq. 14 → Eq. 15), which raises the demand `F_b`
and pushes more cells into the deficit regime where UAV claims are
under-served. Fig 7 sweeps `D_cell` (keeping the optimized tilts `θ*`)
and reports the % of UAVs whose achieved rate is below `R_min^u = 10 Mbps`
for the θ = 0 baseline and Algorithm 3. A stricter (smaller) deadline
increases UAV unsatisfaction.
