from typing import TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from classes.bs import BaseStation
    from classes.network import Model
    from func.model import UMacro

# def prballocation(bs:"BaseStation", 
#                   model:"UMacro", 
#                   network:"Model") -> None:
    
#     users = bs.userassociated

#     # Calculate total prb demanded
#     demand = 0
#     for user in users:
#         if user.__class__.__name__ != "GroundUser":
#             demand += user.claim

#     totaldemand = demand + network.minimumprbgue(bs=bs)
#     offeredprb = model.prbcount
#     gueprbavail = offeredprb - demand

#     # Case 1 : If offeredprb >= Total demand
#     if offeredprb >= totaldemand:
#         c = []
#         for user in users:
#             if user.__class__.__name__ == "GroundUser":
#                 c.append(user.claim)
#         c.sort()

#         vk = []
#         for k in range(bs.guecount):
#             temp_sum = 0
#             for j in range(k+1, len(c)):
#                 temp_sum += c[j]
#             vk.append((gueprbavail - temp_sum)/k)

#         optimalk = 0
#         for k in range(bs.guecount):
#             if c[k] <= vk[k]:
#                 optimalk = k

#         optimalv, temp_sum = 0, 0
#         for j in range(optimalk+1, bs.guecount):
#             temp_sum += (c[j])
#         optimalv = (gueprbavail - temp_sum) / optimalk

#         for user in users:
#             if user.__class__.__name__ == "GroundUser":
#                 user.prb = max(user.claim, optimalv)

#     elif offeredprb <= (totaldemand/2):
#         # Case 2: If offeredprb <= half of totaldemand
#         weights = []
#         claim = []
#         for user in users:
#             weights.append(user.priority)
#             claim.append(user.claim)
#         min_lambda, max_lambda, optimal_lambda = 0, 0, 0
#         for e in range(bs.usercount):
#             max_lambda = max(claim[e] / (2 * weights[e]), max_lambda)

#         while (min_lambda < max_lambda):
#             mid_lambda = min_lambda + (max_lambda - min_lambda)/2
#             halfclaim = 0
#             for e in range(bs.usercount):
#                 halfclaim += min(claim[e]/2, mid_lambda * weights[e])

#             if halfclaim < offeredprb:
#                 min_lambda = mid_lambda
#             elif halfclaim > offeredprb:
#                 max_lambda = mid_lambda
#             else:
#                 optimal_lambda = mid_lambda
#                 break

#         for e in range(len(users)):
#             value1 = claim[e]/2
#             value2 = optimal_lambda * weights[e]
#             users[e].prb = min(value1,value2)

#     else:
#         # Case 3: If offeredprb > half of totaldemand
#         weights = []
#         claim = []
#         for user in users:
#             weights.append(user.priority)
#             claim.append(user.claim)
#         min_mu, max_mu, optimal_mu = 0, 0, 0
#         for e in range(bs.usercount):
#             max_mu = max(claim[e]/(2*weights[e]), max_mu)

#         while (min_mu < max_mu) :
#             mid_mu = min_mu + (max_mu - min_mu) / 2
#             halfclaim = 0
#             for e in range(bs.usercount):
#                 halfclaim += min(claim[e]/2, mid_mu/weights[e])

#             if halfclaim < (totaldemand - offeredprb):
#                 min_mu = mid_mu
#             elif halfclaim > (totaldemand - offeredprb):
#                 max_mu = mid_mu
#             else:
#                 optimal_mu = mid_mu
#                 break

#         for e in range(bs.usercount):
#             users[e].prb = claim[e] - min(claim[e]/2, optimal_mu/weights[e])

def water_filling_level(gue_claims, N_b_tilde):
    """Algorithm 2, Regime 1 water-filling — returns (nu*, K*).

    Solves Eqs. (31)/(30): nu* such that sum_g max(c_g, nu*) = N_b_tilde,
    with K* = max{K : c_(K) <= nu_K} as in Algorithm 2 (c_(K) = K-th
    smallest GUE claim).
    """
    c_sorted = sorted(float(c) for c in gue_claims)
    G_b = len(c_sorted)
    if G_b == 0 or N_b_tilde <= 0:
        return 0.0, 0

    K_star, nu_star = 0, 0.0
    for k in range(1, G_b + 1):
        sum_tail = sum(c_sorted[k:])            # sum_{j=K+1}^{G_b} c_(j)
        nu_k = (N_b_tilde - sum_tail) / k
        if c_sorted[k - 1] <= nu_k:
            K_star = k
            nu_star = nu_k
    if K_star == 0:
        # Degenerate case: no claim below any water level
        nu_star = N_b_tilde / G_b if G_b else 0.0
        K_star = G_b
    return nu_star, K_star


def prballocation(
    bs: "BaseStation", model: "UMacro", network: "Model"
) -> None:
    users = bs.userassociated  # Set U_b
    if not users:
        return

    N_b = model.prbcount

    # --- Step 1: Collect claims c_e and weights w_e for ALL users ---
    # c_g from Eq. (15); c_a = n_a^min from Eq. (27) (Algorithm 2)
    claims, weights = [], []
    for user in users:
        c_e = float(user.claim)
        claims.append(max(c_e, 0.0))
        weights.append(user.priority)

    F_b = sum(claims)  # Total demand F_b
    x = [0.0] * len(users)

    # --- REGIME 1: Water-filling Allocation (F_b <= N_b) ---
    if F_b <= N_b:
        uav_indices = [
            i
            for i, u in enumerate(users)
            if u.__class__.__name__ != "GroundUser"
        ]
        gue_indices = [
            i
            for i, u in enumerate(users)
            if u.__class__.__name__ == "GroundUser"
        ]

        # UAVs get exact minimum required PRBs (x_a <- n_a^min)
        for i in uav_indices:
            x[i] = claims[i]

        sum_n_a_min = sum(claims[i] for i in uav_indices)
        N_b_tilde = N_b - sum_n_a_min  # Remaining PRBs for GUEs

        if gue_indices:
            gue_claims = [claims[i] for i in gue_indices]
            nu_star, _ = water_filling_level(gue_claims, N_b_tilde)
            # Assign x_g <- max(c_g, nu*)  (Eq. 30)
            for orig_idx, c_g in zip(gue_indices, gue_claims):
                x[orig_idx] = max(c_g, nu_star)

    # --- REGIME 2: Weighted Talmud Allocation (F_b > N_b) ---
    else:
        E_b = N_b
        max_bound = max(
            (c / (2.0 * w) for c, w in zip(claims, weights) if w > 0),
            default=1.0,
        )

        # Sub-case 2a: Scarcity Phase (E_b <= F_b / 2)
        if E_b <= (F_b / 2.0):
            low, high = 0.0, max_bound
            for _ in range(60):  # Robust bisection
                mid = (low + high) / 2.0
                halfclaim = sum(
                    min(c / 2.0, mid * w) for c, w in zip(claims, weights)
                )
                if halfclaim < E_b:
                    low = mid
                else:
                    high = mid

            optimal_lambda = (low + high) / 2.0
            for i in range(len(users)):
                x[i] = min(claims[i] / 2.0, optimal_lambda * weights[i])

        # Sub-case 2b: Relative-Abundance Phase (E_b > F_b / 2)
        else:
            low, high = 0.0, max_bound
            target = F_b - E_b
            for _ in range(60):  # Robust bisection
                mid = (low + high) / 2.0
                halfclaim = sum(
                    min(c / 2.0, mid / w) if w > 0 else c / 2.0
                    for c, w in zip(claims, weights)
                )
                if halfclaim < target:
                    low = mid
                else:
                    high = mid

            optimal_mu = (low + high) / 2.0
            for i in range(len(users)):
                w = weights[i]
                term = (
                    min(claims[i] / 2.0, optimal_mu / w)
                    if w > 0
                    else claims[i] / 2.0
                )
                x[i] = claims[i] - term

    # --- Step 3: Floor allocation n_e <- floor(x_e) ---
    for i, user in enumerate(users):
        user.prb = int(np.floor(x[i]))