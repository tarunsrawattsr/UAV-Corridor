# Paper-ready figure descriptions

The descriptions below are written as four-sentence captions/discussion paragraphs. The PNG aliases (`fig4a_water_filling_cdf`, `fig4b_scarcity_relative_cdf`, `fig5_prb`, `fig5_prb_allocation`, and `fig5_waterfall_prb_allocation`) duplicate the primary figures and do not require separate paper captions.

## Figure 1 — System model and UAV corridors

Figure 1 illustrates the two-tier cellular deployment containing 19 sites and 57 sectors/base stations. The vertical Corridor 1 and horizontal Corridor 2 are located at 150 m and 120 m altitude, respectively, and are distinguished by dark-orchid and dark-orange shading. All deployment sites are identified by their numeric site identifiers, while colored markers indicate corridor-serving sites. This topology defines the spatial association, interference, and resource-allocation environment used in the subsequent experiments.

## Figure 2 — Convergence of Algorithm 3

Figure 2 presents the convergence behavior of the proposed alternating optimization procedure over the outer iterations. The three panels report the maximum antenna-tilt change, the number of user-association switches, and the maximum PRB-allocation change. Each quantity decreases as the tilt and allocation subproblems are alternated, with the solution stabilizing within five outer iterations. The simultaneous stabilization of these indicators confirms convergence of the joint association, antenna-tilt, and PRB-allocation updates.

## Figure 3 — Optimized vertical antenna tilts

Figure 3 shows the optimized vertical antenna tilts across the 57 base stations and their distribution by service role. Corridor-serving sectors are selectively uptilted to improve aerial coverage, whereas several ground-serving sectors are downtilted to limit interference and preserve terrestrial coverage. The optimized tilts span approximately -16 degrees to +12 degrees. The role-dependent distribution demonstrates that Algorithm 3 produces a spatially differentiated antenna configuration rather than applying a common tilt to all base stations.

## Figure 4 — Pooled throughput CDF across allocation regimes

Figure 4 compares the empirical downlink-throughput CDFs for water-filling, Talmudic relative abundance, and Talmudic scarcity across both UAV corridors. The curves are obtained from 1,000 Monte Carlo channel realizations while pooling the users associated with the serving base stations of each corridor. The throughput axis is limited to 50 Mbps to expose the distribution of the majority of users. The comparison illustrates the throughput penalty introduced as the available PRB budget moves from feasible water-filling to scarcity and relative-abundance regimes.

## Figure 5 — Water-filling PRB allocation example

Figure 5 depicts a representative single-serving-base-station water-filling allocation for one Corridor-2 cell. The example contains 12 GUEs and 4 UAVs with deliberately varied claims totaling 262 PRBs within the physical 275-PRB budget. The grouped bars compare each user's claimed PRBs, integer allocated PRBs, and the corresponding equal-split allocation. The result shows how feasible surplus is redistributed across users while respecting the configured UAV allocation limits.

## Figure 6 — Baseline versus optimized performance

Figure 6 compares the zero-tilt baseline with the optimized configuration produced by Algorithm 3. The optimized mean GUE throughput increases from 4.96 Mbps to 11.61 Mbps, while the mean UAV throughput increases from 2.00 Mbps to 10.60 Mbps. The minimum UAV throughput also improves from 0.16 Mbps to 2.23 Mbps. In parallel, UAV satisfaction increases from 0% to 20% and the number of deficit cells decreases from 39 to 5, demonstrating the joint benefit of tilt and PRB optimization.

## Figure 7 — Unsatisfied UAVs versus delay deadline

Figure 7 gives a three-dimensional view of the percentage of unsatisfied UAVs as a function of the cell delay deadline and serving site. Only the 25--100 ms delay range is displayed, and the serving sites are identified using their original deployment numbers. The bar heights expose the dependence of UAV satisfaction on both the latency requirement and the serving-site geometry. This representation helps identify sites and deadlines that remain resource-limited after optimization.

## Figure 8 — Talmudic allocation regimes

Figure 8 summarizes the three PRB-allocation regimes governed by the relationship between the total claim $F_b$ and the available budget $N_b$. Panel (a) shows the transition from scarcity to relative abundance and then to water-filling as the PRB budget increases, with the thresholds at $F_b/2$ and $F_b$. Panels (b)--(d) provide representative user-level allocations for water-filling, Talmudic scarcity, and Talmudic relative abundance. The figure connects the analytical regime definitions with their corresponding per-user allocation patterns.

## Figure 9 — Talmudic scarcity throughput CDF

Figure 9 presents the throughput CDF for the Corridor-1 Talmudic-scarcity scenario. GUE and UAV distributions are shown separately over 1,000 Monte Carlo realizations under a budget satisfying the scarcity condition. The figure highlights the unequal impact of a constrained PRB supply on terrestrial and aerial users. It serves as the throughput-distribution reference for the scarcity allocation example in Figure 10.

## Figure 10 — Talmudic scarcity PRB allocation

Figure 10 illustrates user-level PRB allocation in the Talmudic-scarcity regime using a representative six-GUE and five-UAV claim vector. The total claim is $F_b=229$ PRBs, whereas only $N_b=95$ PRBs are available, satisfying $N_b\leq F_b/2$. The bars compare the original claims, half-claims, scarcity allocations, and an equal-split reference, together with the configured maximum-user cap. The plot shows how the bankruptcy rule shares a severely insufficient budget while preserving the regime-specific allocation structure.

## Figure 11 — Scarcity UAV satisfaction versus delay

Figure 11 reports the percentage of UAVs below the target rate as the cell delay deadline is varied in the Talmudic-scarcity scenario. The curve aggregates the serving sites associated with Corridor 1 and evaluates the proposed optimized configuration at each deadline. Increasing the allowable deadline changes the effective resource demand and therefore the fraction of unsatisfied UAVs. The result quantifies the latency--reliability trade-off under a budget that is insufficient even for half of the aggregate claims.

## Figure 12 — Relative-abundance throughput CDF

Figure 12 shows the GUE and UAV throughput CDFs for the Talmudic relative-abundance scenario. Here the total claim exceeds the available budget, but the budget remains larger than half of the aggregate claim, so the allocation follows the relative-abundance rule rather than the scarcity rule. The CDFs are obtained from Monte Carlo channel realizations for the Corridor-2 serving population. This figure demonstrates the intermediate performance regime between severe scarcity and fully feasible water-filling.

## Figure 13 — Talmudic relative-abundance PRB allocation

Figure 13 presents the user-level allocation for the relative-abundance example using the same claim vector as Figure 10. The available budget is increased to $N_b=160$ PRBs while the aggregate claim remains $F_b=229$ PRBs, placing the cell in the interval $F_b/2<N_b<F_b$. Allocated PRBs are compared with claims, half-claims, and equal splitting to expose the effect of the relative-abundance loss-sharing parameter. The resulting bars illustrate how users retain more than the scarcity allocation while still receiving less than their full claims.

## Figure 14 — Relative-abundance UAV satisfaction versus delay

Figure 14 evaluates the percentage of unsatisfied UAVs versus delay deadline under the Talmudic relative-abundance condition. The curves summarize the Corridor-2 serving population and use the optimized antenna and association state. Compared with the scarcity case, the larger effective budget changes the delay sensitivity and improves the available allocation for aerial users. The plot therefore complements Figure 12 by linking the throughput distribution to delay-dependent UAV reliability.

## Figure 15 — High-density UAV evaluation

Figure 15 provides an additional high-density corridor evaluation with ten UAVs. It plots the fraction of UAVs that remain below the target throughput as the delay deadline changes. The experiment stresses the serving cells with a larger aerial population than the standard corridor configuration. The resulting trend provides a robustness check for the proposed allocation and optimization framework under congested UAV demand.

# Additional generated analysis figures

## Optimized reduced-CDF analysis — `fig4_water_filling_reduced_gue_claims_cdf`

This figure reports four pooled throughput CDFs selected by a bounded search that maximizes the geometric mean of the four mean-throughput curves. The search retains eight GUEs and seven UAVs per corridor while keeping 275 PRBs at every serving base station. Corridor-1 and Corridor-2 GUE claims are 11 and 20 PRBs, with UAV caps of 25 and 20 PRBs, respectively. Solid curves represent GUEs and dashed curves represent UAVs, allowing the effect of the optimized claim and cap configuration to be compared across user types.

## Scarcity/relative-abundance CDF analysis — `fig4_scarcity_relative_abundance_cdf`

This figure isolates the deficit regimes and pools the scarcity and relative-abundance realizations for each corridor. Corridor 1 is rendered in dark orchid and Corridor 2 in dark orange, with solid GUE curves and dashed UAV curves. The simplified legend identifies only the corridor and user type, making the comparison consistent with the optimized reduced-CDF presentation. The result emphasizes how user-class throughput distributions change when the serving-cell budget cannot satisfy all claims.

## All-cell water-filling CDF — `fig4_water_filling_all_cells_cdf`

This figure evaluates water-filling independently at each of the 57 base stations rather than pooling only the corridor-serving cells. It separates all GUEs, corridor-serving GUEs, ground-serving GUEs, and the UAV populations in the two corridors. The resulting CDFs show how aerial and terrestrial users experience different distributions when resource allocation is performed locally at each cell. The plot provides a network-wide reference for the corridor-focused CDF analyses.

## Corridor-1 height sweep — `fig4_gue_unsatisfied_vs_corridor1_height`

This height-sweep experiment measures the percentage of unsatisfied GUEs as Corridor 1 is placed at 25, 50, 100, and 150 m. The complete deployment and Algorithm 3 simulation are rerun independently at each height, using ten GUEs per serving base station with fivefold claim stress. The aggregated unsatisfied percentages are 2.37%, 11.23%, 31.83%, and 42.47%, respectively. The increasing trend demonstrates the sensitivity of terrestrial service reliability to the three-dimensional placement of the UAV corridor and its associated demand.

## Fig. 5 claim-context CDF — `fig4_water_filling_site6_claims_cdf`

This auxiliary CDF uses the six-GUE and four-UAV claim context associated with the earlier per-cell allocation example. It applies the same water-filling allocation and channel context to translate allocated PRBs into empirical user-throughput distributions. The plot provides a direct bridge between the claim-based allocation bars and their throughput consequences. It is an auxiliary comparison and is distinct from the expanded 12-GUE/4-UAV Figure 5 example.

## Legacy per-cell allocation output — `fig5_prb_allocation`

This auxiliary plot compares claims, allocations, and equal splitting for a representative six-GUE and four-UAV cell. It is useful for illustrating the basic per-cell PRB accounting before the expanded optimized Figure 5 example is considered. The grouped bars make the difference between requested resources and the selected allocation rule explicit. For the paper, the expanded 12-GUE/4-UAV water-filling plot is the preferred Figure 5 representation.
