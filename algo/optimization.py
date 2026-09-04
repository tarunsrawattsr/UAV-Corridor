import copy
import numpy as np
from algo.gradient_ascent import gradientascent
from algo.prb_allocation import prballocation
from typing import TYPE_CHECKING, Dict, Set, Tuple

if TYPE_CHECKING:
    from classes.bs import BaseStation
    from classes.network import Model
    from func.model import UMacro


def two_stage_alternating_optimization(
    umac: "UMacro",
    network: "Model",
    eps1: float = 1e-2,  # Tilt convergence threshold (degrees)
    eps2: int = 0,  # User re-association tolerance (count)
    eps3: float = 1.0,  # PRB allocation change threshold
    R_max: int = 50,  # Maximum outer iterations
) -> Tuple[Dict[int, float], Dict[str, int]]:
    """Implements Algorithm 3: Two-Stage Alternating Optimization Framework."""
    basestations = umac.basestations

    # Step 1: Precompute corridor spectral efficiency target tau_u
    for corridor in umac.corridors:
        for uav in corridor.users:
            for bs in basestations:
                network.minimumspectralcorridor(bs, uav)

    # State tracking setup
    r = 0
    converge = False

    # Initialize tracking maps for convergence evaluation
    old_theta: Dict[int, float] = {bs.ID: bs.theta for bs in basestations}
    old_associations: Dict[int, Set[str]] = {
        bs.ID: {u.ID if u.__class__.__name__ == "GroundUser" else u.ID for u in bs.userassociated} for bs in basestations
    }
    old_prb_allocations: Dict[str, int] = {}

    for bs in basestations:
        for u in bs.userassociated:
            if u.__class__.__name__ == "GroundUser":
                old_prb_allocations[u.ID] = getattr(u, "prb", 0)
            else:
                old_prb_allocations[u.ID] = getattr(u, "prb", 0)

    while not converge and r < R_max:
        # -------------------------------------------------------------
        # Stage 1: Run Algorithm 1 (Vertical Tilt Optimization)
        # -------------------------------------------------------------
        for bs in basestations:
            gradientascent(bs=bs, model=umac, network=network)

        # -------------------------------------------------------------
        # Association Refresh & UAV Claim Update
        # -------------------------------------------------------------
        # Update user-to-cell associations under new tilt profiles
        # for bs in basestations:
        #     bs.userassociated.clear()

        # # Re-associate GUEs and UAVs to closest/highest-SINR base station
        # for user in umac.all_users:
        #     best_bs = umac.find_best_association(user)
        #     if best_bs is not None:
        #         best_bs.userassociated.append(user)
        #         user.associated_with = best_bs

        # Update c_a^{(r+1)} <- n_a^{min}(\theta^{(r+1)}) for all UAVs
        for bs in basestations:
            for user in bs.userassociated:
                if user.__class__.__name__ != "GroundUser":
                    user.claim = network.maximumprbnongue

        # -------------------------------------------------------------
        # Stage 2: Run Algorithm 2 in Parallel (PRB Allocation)
        # -------------------------------------------------------------
        for bs in basestations:
            prballocation(bs=bs, model=umac, network=network)

        # -------------------------------------------------------------
        # Convergence Evaluation
        # -------------------------------------------------------------
        # Extract new states
        new_theta = {bs.ID: bs.theta for bs in basestations}
        new_associations = {
            bs.ID: {u.ID if u.__class__.__name__ == "GroundUser" else u.ID for u in bs.userassociated} for bs in basestations
        }
        new_prb_allocations = {
            (u.ID if u.__class__.__name__ == "GroundUser" else u.ID): getattr(u, "prb", 0)
            for bs in basestations
            for u in bs.userassociated
        }

        # Delta 1: Maximum tilt change across all base stations
        max_delta_theta = max(
            abs(new_theta[b_id] - old_theta[b_id]) for b_id in new_theta
        )

        # Delta 2: Number of user association switches across all cells
        assoc_diff = sum(
            len(new_associations[b_id] ^ old_associations[b_id])
            for b_id in new_associations
        )

        # Delta 3: Maximum change in allocated PRBs across all users
        all_user_ids = set(new_prb_allocations.keys()).union(
            old_prb_allocations.keys()
        )
        max_delta_prb = max(
            abs(
                new_prb_allocations.get(u_id, 0)
                - old_prb_allocations.get(u_id, 0)
            )
            for u_id in all_user_ids
        )

        print(
            f"Outer Iter {r}: Delta Theta = {max_delta_theta:.4f}°, "
            f"Assoc Diff = {assoc_diff}, Delta PRB = {max_delta_prb}"
        )

        # Convergence Check: Check all three epsilon thresholds
        if (
            max_delta_theta <= eps1
            and assoc_diff <= eps2
            and max_delta_prb <= eps3
        ):
            converge = True
            print(f"Algorithm 3 Converged at iteration {r}.")

        # State update for next iteration
        old_theta = copy.deepcopy(new_theta)
        old_associations = copy.deepcopy(new_associations)
        old_prb_allocations = copy.deepcopy(new_prb_allocations)
        r += 1

    # Return optimal tilt vector theta* and PRB allocation mapping n_e*
    optimal_theta = {bs.ID: bs.theta for bs in basestations}
    optimal_prbs = {
        (u.ID if u.__class__.__name__ == "GroundUser" else u.ID): getattr(u, "prb", 0)
        for bs in basestations
        for u in bs.userassociated
    }

    return optimal_theta, optimal_prbs


# import copy
# from typing import TYPE_CHECKING, Dict, Set, Tuple
# import numpy as np
# from algo.gradient_ascent import gradientascent
# from algo.prb_allocation import prballocation

# if TYPE_CHECKING:
#     from classes.bs import BaseStation
#     from classes.network import Model
#     from func.model import UMacro


# def _get_user_id(u) -> str:
#     """Helper to uniformly get user ID based on class type."""
#     return str(u.ID if u.__class__.__name__ == "GroundUser" else u.ID)


# def two_stage_alternating_optimization(
#     umac: "UMacro",
#     network: "Model",
#     eps1: float = 1e-2,  # Tilt convergence threshold (degrees)
#     eps2: int = 0,  # User re-association tolerance (always 0 when static)
#     eps3: float = 1.0,  # PRB allocation change threshold
#     R_max: int = 50,  # Maximum outer iterations
# ) -> Tuple[Dict[int, float], Dict[str, int]]:
#     """Implements Algorithm 3 with fixed user-cell associations."""
#     basestations = umac.basestations

#     # Step 1: Precompute corridor spectral efficiency target tau_u
#     for corridor in umac.corridors:
#         for uav in corridor.users:
#             for bs in basestations:
#                 network.minimumspectralcorridor(bs, uav)

#     r = 0
#     converge = False

#     # Initialize tracking maps for convergence evaluation
#     old_theta: Dict[int, float] = {bs.ID: bs.theta for bs in basestations}
#     old_associations: Dict[int, Set[str]] = {
#         bs.ID: {_get_user_id(u) for u in bs.userassociated}
#         for bs in basestations
#     }
#     old_prb_allocations: Dict[str, int] = {
#         _get_user_id(u): getattr(u, "prb", 0)
#         for bs in basestations
#         for u in bs.userassociated
#     }

#     while not converge and r < R_max:
#         # -------------------------------------------------------------
#         # Stage 1: Run Algorithm 1 (Vertical Tilt Optimization)
#         # -------------------------------------------------------------
#         for bs in basestations:
#             gradientascent(bs=bs, model=umac, network=network)

#         # -------------------------------------------------------------
#         # UAV Claim Update (No Re-Association)
#         # -------------------------------------------------------------
#         # Update c_a^{(r+1)} <- n_a^{min}(\theta^{(r+1)}) for all UAVs
#         for bs in basestations:
#             for user in bs.userassociated:
#                 if user.__class__.__name__ != "GroundUser":
#                     user.claim = network.maximumprbnongue(bs, user)

#         # -------------------------------------------------------------
#         # Stage 2: Run Algorithm 2 in Parallel (PRB Allocation)
#         # -------------------------------------------------------------
#         for bs in basestations:
#             prballocation(bs=bs, model=umac, network=network)

#         # -------------------------------------------------------------
#         # Convergence Evaluation
#         # -------------------------------------------------------------
#         new_theta = {bs.ID: bs.theta for bs in basestations}
#         new_prb_allocations = {
#             _get_user_id(u): getattr(u, "prb", 0)
#             for bs in basestations
#             for u in bs.userassociated
#         }

#         # Delta 1: Maximum tilt change across all base stations
#         max_delta_theta = max(
#             abs(new_theta[b_id] - old_theta[b_id]) for b_id in new_theta
#         )

#         # Delta 2: Fixed associations guarantee 0 switches
#         assoc_diff = 0

#         # Delta 3: Maximum change in allocated PRBs across all users
#         all_user_ids = set(new_prb_allocations.keys()).union(
#             old_prb_allocations.keys()
#         )
#         max_delta_prb = (
#             max(
#                 abs(
#                     new_prb_allocations.get(u_id, 0)
#                     - old_prb_allocations.get(u_id, 0)
#                 )
#                 for u_id in all_user_ids
#             )
#             if all_user_ids
#             else 0.0
#         )

#         print(
#             f"Outer Iter {r}: Delta Theta = {max_delta_theta:.4f}°, "
#             f"Assoc Diff = {assoc_diff}, Delta PRB = {max_delta_prb}"
#         )

#         # Convergence Check
#         if (
#             max_delta_theta <= eps1
#             and assoc_diff <= eps2
#             and max_delta_prb <= eps3
#         ):
#             converge = True
#             print(f"Algorithm 3 Converged at iteration {r}.")

#         # State update for next iteration
#         old_theta = copy.deepcopy(new_theta)
#         old_prb_allocations = copy.deepcopy(new_prb_allocations)
#         r += 1

#     optimal_theta = {bs.ID: bs.theta for bs in basestations}
#     optimal_prbs = {
#         _get_user_id(u): getattr(u, "prb", 0)
#         for bs in basestations
#         for u in bs.userassociated
#     }

#     return optimal_theta, optimal_prbs