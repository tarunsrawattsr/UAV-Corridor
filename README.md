# UAV-Corridor

Python simulation of the paper **"Analysis of Cellular-Connected UAV Corridor"**
(T. S. Rawat, P. K. Bishoyi, IIT Jodhpur, 2026). It reproduces the paper's
system model and runs the proposed **two-stage alternating optimization
(Algorithm 3)** over the vertical antenna tilt and per-cell PRB allocation
for a cellular network serving legacy ground users (GUEs) and UAV corridors.

## System Configuration & Updates

| Parameter | Value / Description |
|---|---|
| **Cellular Deployment** | 19 Sites × 3 Sectors = **57 Base Stations** in a 2-tier hexagonal grid (ISD = 500 m, $h_B = 25$ m, $P_t = 43$ dBm, $f_c = 3.5$ GHz) |
| **Corridor 1** | Coordinates: `[[-320, -280], [-400, 400]]` (vertical), Altitude: **150 m**, **5 UAVs**, **50 GUEs** per serving BS |
| **Corridor 2** | Coordinates: `[[-320, 530], [500, 540]]` (horizontal), Altitude: **120 m**, **10 UAVs**, **25 GUEs** per serving BS |
| **UAV Claims** | Minimum downlink rate $R_{\min}^u = \mathbf{25\text{ Mbps}}$, Max PRBs per UAV $n_a^{\max} = \mathbf{25\text{ PRBs}}$ |
| **PRB Numerology** | 30 kHz SCS, 12 subcarriers/PRB ($B_{\text{PRB}} = 360\text{ kHz}$), $N_{\text{PRB}} = 275\text{ PRBs}$ (100 MHz @ 30 kHz SCS) |
| **Stage 1 (Algorithm 1)** | Projected gradient ascent on antenna vertical tilts $\theta_i \in [-45^\circ, +45^\circ]$ |
| **Stage 2 (Algorithm 2)** | Talmudic Bankruptcy PRB allocation (Water-filling feasible vs. Talmudic Scarcity / Relative Abundance) |
| **Stage 3 (Algorithm 3)** | Two-stage alternating optimization over tilts, user associations, and PRB allocations |

---

## Result Figures (`results/`)

| File | Content |
|---|---|
| `fig1_system_model.png` | **Network Topology**: All 19 sites are shown and annotated with only their numeric site identifiers. The legend is positioned at the top right. Corridor 1 / Corridor 2 are filled with the fig4 water-filling UAV colors (dark orchid / dark orange, $\alpha=0.4$). |
| `fig2_convergence.png` | **Algorithm 3 Convergence**: Evolution of tilt change ($\Delta \theta$), user association switches, and PRB changes across outer iterations. |
| `fig3_tilts.png` | **Optimized Antennas Tilts ($\theta^*$)**: Color-coded site map of vertical tilt angles (corridor sectors uptilted up to $+12^\circ$, outer sectors downtilted down to $-16^\circ$). |
| `fig4_throughput_cdf.png` | **Multi-BS Serving Corridors Throughput CDF**: Monte-Carlo CDF (1,000 realizations) considering all serving BSs pooled ($N_b = \sum N_b, F_b = \sum c_i$) for Corridor 1 and Corridor 2 separately; x-axis capped at 100 Mbps. |
| `fig4_water_filling_all_cells_cdf.png` | **Water-filling CDF, all cells**: Per-cell water-filling over the full 57-cell network (ground-serving and corridor-serving GUEs, plus corridor UAVs). |
| `fig4_water_filling_site6_claims_cdf.png` | **Water-filling CDF from fig5 claims**: Empirical CDF of the 6 GUEs + 4 UAVs on serving Site 6 using the same hardcoded claims and water-filling allocation as `fig5_waterfall_prb_allocation`. |
| `fig4_gue_unsatisfied_vs_corridor1_height.png` | **Aggregated GUE claim-stress height sweep**: One bar for each Corridor 1 height (25, 50, 100, and 150 m), with the complete deployment and Algorithm 3 simulation rerun separately at each height. Unsatisfied GUEs and total GUEs are pooled across all Corridor-1 serving BSs before calculating the percentage. The experiment uses 10 GUEs per BS and multiplies their claims by 5. |
| `fig4_water_filling_reduced_gue_claims_cdf.png` | **Optimized serving-corridor CDF**: Four-curve CDF selected by a bounded balanced-throughput search while keeping 275 PRBs per serving BS. The selected configuration uses 8 GUEs per serving BS, 7 UAVs per corridor, 11-PRB C1 GUE claims, 20-PRB C2 GUE claims, a 25-PRB C1 UAV cap, and a 20-PRB C2 UAV cap. Feasible surplus PRBs are shared across all user types in descending claim order, proportionally to claims, without exceeding the configured UAV maximum PRB caps. GUE curves are solid and UAV curves are dashed. |
| `fig4_water_filling_reduced_gue_claims_cdf_average.png` | **Equal-weight corridor-average CDF**: One average GUE CDF and one average UAV CDF across Corridors 1 and 2, comparing Algorithm 3 optimized tilts with a fixed -12-degree, full-base-station-power reference. |
| `fig5_prb_allocation.png` | **Per-cell PRB Allocation**: Claims vs. allocated vs. equal split on a representative cell. |
| `fig5_water_filling_prb_allocation.png` | **Reduced optimized water-filling PRB allocation**: One Corridor-2 serving BS with 12 associated GUEs and 4 associated UAVs, varied claims totaling 262 PRBs, and compact grouped bars using the best configuration and channel context from the reduced Fig. 4 optimization. |
| `fig6_baseline_vs_optimized.png` | **Macro KPIs**: Baseline ($\theta = 0^\circ$) vs. Proposed Algorithm ($\theta^*$). |
| `fig7_uav_unsatisfied_vs_delay.png` | **3D Bar Plot**: % Unsatisfied UAVs across delay deadlines ($D_{\text{cell}} \in [25, 100]\text{ ms}$) on the X-axis, serving sites on the Y-axis, and % unsatisfied on the Z-axis. The system-model figure annotates every deployment site with its numeric identifier. |
| `fig8_alloc_regimes.png` | **Talmudic Allocation Regimes**: Distribution and breakdown of cells across Absolute Abundance, Talmudic Scarcity, and Talmudic Relative Abundance. |
| `fig9` to `fig14` | **Scenario Demonstrations**: Detailed Throughput CDFs, PRB slices, and % unsatisfied sweeps for Talmudic Scarcity and Relative Abundance regimes. |
| `fig15_10uav_uav_unsatisfied_vs_delay.png` | **High-Density UAV Analysis**: Dedicated evaluation for congested corridor scenarios. |

---

## How to Run

```bash
python3 -m venv /home/user/venv
/home/user/venv/bin/pip install numpy matplotlib
/home/user/venv/bin/python main.py

# Generate the Corridor-1 GUE claim-stress height sweep
/home/user/venv/bin/python analysis/fig4_gue_unsatisfied_height.py

# Search bounded reduced-CDF configurations
/home/user/venv/bin/python analysis/optimize_fig4_water_filling_config.py

# Generate the optimized reduced-GUE water-filling CDF
/home/user/venv/bin/python analysis/fig4_water_filling_reduced_gue_claims_cdf.py

# Generate equal-weight corridor-average GUE/UAV CDFs
/home/user/venv/bin/python analysis/fig4_water_filling_reduced_gue_claims_cdf_average.py

# Generate the single-BS Fig. 5 water-filling allocation
/home/user/venv/bin/python analysis/fig5_water_filling_prb_allocation.py
```

All figures and `summary.json` are generated in the `results/` directory. The
height-sweep script writes the PNG/EPS figure and a JSON report containing the
experiment assumptions and values.
