# Paper-ready figure descriptions

These paragraphs emphasize the result expressed by each figure rather than only listing its plotted elements. The PNG aliases (`fig4a_water_filling_cdf`, `fig4b_scarcity_relative_cdf`, `fig5_prb`, `fig5_prb_allocation`, and `fig5_waterfall_prb_allocation`) duplicate the primary figures and do not require separate paper text.

## Figure 1 — System model and UAV corridors

Figure 1 expresses the spatial deployment problem addressed by the proposed method: aerial corridors coexist with a conventional multi-site cellular network. The two corridor geometries create distinct three-dimensional propagation and interference conditions that must be handled by association, antenna tilting, and PRB allocation. The serving-site markers identify where corridor traffic enters the network, while the complete site numbering exposes the surrounding interference topology. Thus, the figure establishes the physical context in which all subsequent performance comparisons are made.

## Figure 2 — Convergence of Algorithm 3

Figure 2 expresses whether the alternating optimization reaches a stable joint configuration rather than oscillating between antenna, association, and allocation decisions. The simultaneous decay of tilt changes, association switches, and PRB changes shows that each optimization stage becomes consistent with the others. The updates stabilize within five outer iterations, indicating that the proposed procedure reaches a fixed point for the evaluated deployment. This convergence behavior supports using the final state for the throughput and reliability comparisons that follow.

## Figure 3 — Optimized vertical antenna tilts

Figure 3 expresses the spatial adaptation of the antenna pattern to the mixed ground-user and UAV traffic demands. Positive tilts are concentrated at corridor-serving sectors to improve aerial links, whereas negative tilts at other sectors help reduce unnecessary aerial interference and protect terrestrial users. The optimized range of approximately -16 to +12 degrees confirms that the solution uses moderate, role-dependent adjustments rather than extreme mechanical steering. The separation between corridor-serving and ground-serving tilt distributions is evidence that a single network-wide tilt would not capture the heterogeneous service requirements.

## Figure 4 — Pooled throughput CDF across allocation regimes

Figure 4 expresses the throughput cost of insufficient PRB supply by comparing water-filling with relative-abundance and scarcity allocations. The separation among the three CDF families shows how the same channel population experiences different service distributions solely because the claim-to-budget relationship changes. Water-filling provides the feasible-budget reference, while the two Talmudic regimes quantify degradation when claims cannot be fully met. The comparison is made across both corridors and 1,000 realizations, so the observed separation reflects both corridor geometry and the allocation regime rather than one channel snapshot.

## Figure 5 — Water-filling PRB allocation example

Figure 5 expresses how the feasible allocator distributes the three-PRB surplus beyond the 262-PRB claim total. The extra integer PRBs are directed to eligible high-claim users while the UAV allocations remain within their configured cap. Comparing the allocated bars with the equal-split bars shows that proportional, claim-aware allocation avoids treating users with very different demands as identical. The result demonstrates that the allocator preserves the 275-PRB physical limit while using available surplus to reduce claim deficits.

## Figure 6 — Baseline versus optimized performance

Figure 6 expresses the end-to-end effect of jointly optimizing antenna tilts, associations, and PRB allocations rather than changing a single component in isolation. Mean GUE throughput rises from 4.96 to 11.61 Mbps and mean UAV throughput rises from 2.00 to 10.60 Mbps. The minimum UAV throughput improves from 0.16 to 2.23 Mbps, while UAV satisfaction increases from 0% to 20%. The simultaneous reduction in deficit cells from 39 to 5 shows that the gain is not limited to average throughput but also improves network-wide service feasibility.

## Figure 7 — Unsatisfied UAVs versus delay deadline

Figure 7 expresses the joint dependence of UAV reliability on latency tolerance and serving-site location. The site-dependent bar heights show that identical delay deadlines do not produce identical satisfaction levels because the serving cells experience different geometry, interference, and claim loads. Restricting the displayed range to 25--100 ms focuses attention on the operational latency region. The result identifies where delay relaxation is sufficient and where additional spatial or resource adaptation is still required.

## Figure 8 — Talmudic allocation regimes

Figure 8 expresses the structural change in the allocation rule as the available budget crosses the two claim thresholds, $F_b/2$ and $F_b$. The transition diagram shows why scarcity, relative abundance, and water-filling cannot be represented by one continuous equal-sharing rule. The representative panels then translate those analytical thresholds into different per-user allocations. Together, the panels explain the mechanism behind the throughput differences observed in the CDF experiments.

## Figure 9 — Talmudic scarcity throughput CDF

Figure 9 expresses the throughput distribution produced when Corridor 1 operates in the most restrictive Talmudic regime. Because the budget is no larger than half of the aggregate claim, both GUE and UAV users receive allocations below their requested resources. The separation between the GUE and UAV CDFs exposes how heterogeneous channel efficiency and claim requirements shape the scarcity penalty. This result provides the distribution-level explanation for the per-user scarcity allocation shown in Figure 10.

## Figure 10 — Talmudic scarcity PRB allocation

Figure 10 expresses the consequence of the inequality $N_b\leq F_b/2$ at the individual-user level. With $F_b=229$ PRBs and only $N_b=95$ PRBs available, the allocated bars are necessarily below the claims and follow the weighted bankruptcy rule rather than full-claim water-filling. The comparison with half-claims shows how the scarcity parameter limits each user's share, while equal splitting provides a demand-oblivious reference. The figure therefore makes the resource shortfall and its claim-aware redistribution directly measurable.

## Figure 11 — Scarcity UAV satisfaction versus delay

Figure 11 expresses how a scarcity-limited Corridor-1 population converts delay tolerance into UAV service reliability. Increasing the cell deadline changes the effective GUE demand and consequently changes the PRBs available to the UAVs. The resulting curve quantifies the remaining fraction of UAVs below the target rate across the delay range, rather than reporting only one operating point. It shows whether latency relaxation alone can compensate for a budget that is insufficient for even half of the aggregate claims.

## Figure 12 — Relative-abundance throughput CDF

Figure 12 expresses the intermediate service regime in which the cell has more than half of the aggregate claim but still cannot satisfy the full claim, $F_b/2<N_b<F_b$. Relative to scarcity, the CDFs reveal the throughput benefit of sharing a smaller residual loss across users instead of applying the half-claim scarcity rule. The GUE and UAV curves show how the improvement depends on user type and channel efficiency. This establishes the throughput behavior expected before the system reaches the fully feasible water-filling regime.

## Figure 13 — Talmudic relative-abundance PRB allocation

Figure 13 expresses the effect of increasing the budget from the scarcity example to $N_b=160$ PRBs while keeping $F_b=229$ PRBs. Users receive more than in the scarcity allocation, but the bars remain below their full claims because the cell is still in the relative-abundance interval. The distance between allocated PRBs and half-claims illustrates the regime transition, while the equal-split bars show why claim-aware sharing is needed. The figure provides the allocation-level explanation for the relative-abundance throughput distribution in Figure 12.

## Figure 14 — Relative-abundance UAV satisfaction versus delay

Figure 14 expresses the delay sensitivity of UAV reliability when the serving cells operate in relative abundance rather than severe scarcity. The larger effective budget changes how much of the delay-dependent demand can be absorbed before UAVs fall below the target rate. Comparing this curve with Figure 11 isolates the reliability benefit of moving from $N_b\leq F_b/2$ to $F_b/2<N_b<F_b$. The result links the allocation-regime transition to an operational latency-reliability trade-off.

## Figure 15 — High-density UAV evaluation

Figure 15 expresses the robustness of the resource-allocation procedure when the aerial population is increased to ten UAVs. The larger population increases the aggregate aerial claim and exposes capacity limitations that may not appear in the standard corridor case. The delay sweep shows how much latency tolerance is required to maintain the target UAV service level under this added load. This stress test indicates whether the proposed method remains informative beyond the nominal corridor population.

# Additional generated analysis figures

## Optimized reduced-CDF analysis — `fig4_water_filling_reduced_gue_claims_cdf`

This figure expresses the configuration selected by the bounded search that maximizes the geometric mean of the four mean-throughput curves. Keeping eight GUEs and seven UAVs per corridor makes the comparison balanced across corridors while preserving the 275-PRB per-cell constraint. The selected claim and cap values—11/20 PRBs for Corridor-1/2 GUEs and 25/20 PRBs for Corridor-1/2 UAVs—show how the search trades user classes against one another. The solid-versus-dashed separation reveals the resulting difference between terrestrial and aerial throughput distributions.

## Scarcity/relative-abundance CDF analysis — `fig4_scarcity_relative_abundance_cdf`

This figure expresses the user-throughput penalty when the serving-cell claims cannot be fully satisfied, while removing regime and rate annotations that obscure the corridor comparison. The dark-orchid and dark-orange curve families directly identify Corridor 1 and Corridor 2, and line style separates GUEs from UAVs. The simplified legend makes differences in CDF position attributable to corridor and user type rather than to lengthy regime labels. The result is a clean comparison of how deficit allocation reshapes the four user-class distributions.

## All-cell water-filling CDF — `fig4_water_filling_all_cells_cdf`

This figure expresses the difference between corridor-focused performance and network-wide per-cell allocation. Separating all GUEs, corridor-serving GUEs, ground-serving GUEs, and the two UAV populations reveals whether aerial service changes the overall terrestrial throughput distribution. Because each of the 57 cells is allocated independently, the CDFs capture the heterogeneity hidden by a pooled corridor statistic. The comparison identifies which part of the network-wide distribution is attributable specifically to corridor-serving cells.

## Corridor-1 height sweep — `fig4_gue_unsatisfied_vs_corridor1_height`

This figure expresses the sensitivity of terrestrial claim satisfaction to the vertical placement of Corridor 1. Under fivefold GUE claim stress, the pooled unsatisfied-GUE percentage increases from 2.37% at 25 m to 42.47% at 150 m, with intermediate values of 11.23% and 31.83% at 50 m and 100 m. The monotonic increase indicates that the corridor height changes the serving-link and interference balance enough to alter GUE resource feasibility. Thus, height is not merely a geometric parameter; it directly affects the ground-user reliability outcome.

## Fig. 5 claim-context CDF — `fig4_water_filling_site6_claims_cdf`

This auxiliary CDF expresses the throughput consequence of the earlier six-GUE/four-UAV claim allocation example. Reusing its water-filling allocation converts the PRB differences in the corresponding bar plot into user-throughput differences. The result shows how claim satisfaction and channel efficiency jointly determine the observed CDF rather than treating allocated PRBs as throughput by themselves. It is an auxiliary bridge to the expanded 12-GUE/4-UAV Figure 5 configuration.

## Legacy per-cell allocation output — `fig5_prb_allocation`

This auxiliary plot expresses the basic contrast between demand-oblivious equal splitting and claim-aware per-cell allocation. Its smaller six-GUE/four-UAV example makes the accounting rule easy to inspect before considering the expanded optimized Figure 5 case. The differences between claim, allocation, and equal-split bars identify which users gain or lose when the available budget is distributed according to demand. The expanded 12-GUE/4-UAV water-filling output is the preferred paper figure for the final allocation result.
