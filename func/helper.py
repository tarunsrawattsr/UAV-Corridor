from config import *
from typing import TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from classes.bs import BaseStation
    from classes.network import Model
    from func.model import UMacro
    from classes.user import UAVcorridor, Region, UAV, GroundUser

# def regionselector(basestation:"BaseStation", corridor:"UAVcorridor") -> None:
#     cxmin, cxmax, cymin, cymax = corridor.coord
#     bx, by = basestation.location
#     for x in range(cxmin, cxmax+1):
#         for y in range(cymin, cymax+1):
#             if (bx - x) ** 2 + (by - y) ** 2 <= basestation.servingradius:
#                 region = Region(coord=[x,y],corridor=corridor)
#                 combined_users.append(region)
#                 basestation.adduser(region)

def set_claims(umac:"UMacro", model:"Model"):
    for bs in umac.basestations:
        for user in bs.userassociated:
            if user.__class__.__name__ == "GroundUser":
                customer_traffic_load = model.cutomertrafficload(customer=user,bs=bs)
                bs_traffic_load = model.aggregatetrafficload(bs=bs)
                claim = ( customer_traffic_load / bs_traffic_load ) * umac.prbcount
                user.claim = max(np.ceil(claim), np.random.randint(12,30))
                print("User claim is -> ",user.claim)
            else :
                min_value = model.minimumprbnongue(user=user)
                max_value = model.maximumprbnongue
                if min_value >= max_value:
                    max_value = min_value + 1
                number = np.floor(np.random.uniform(min_value,max_value))
                user.claim = float(f"{number: .7g}")
                print("UAV claim is -> ", user.claim)

def calculate_throughput(required_prbs, spectral_efficiency,
                         offered_prbs, prb_bandwidth):
    """
    required_prbs: array containing f_u for each user
    spectral_efficiency: array containing eta_u
    offered_prbs: N_b
    prb_bandwidth: B_PRB in Hz

    Returns actual throughput for each user in bit/s.
    """

    required_prbs = np.asarray(required_prbs, dtype=float)
    spectral_efficiency = np.asarray(spectral_efficiency, dtype=float)

    total_required = np.sum(required_prbs)

    # Case 1: f_b <= N_b
    if total_required <= offered_prbs:
        allocated_prbs = required_prbs.copy()

    # Case 2: f_b > N_b
    else:
        allocated_prbs = (
            required_prbs / total_required
        ) * offered_prbs

    throughput = (
        allocated_prbs
        * prb_bandwidth
        * spectral_efficiency
    )

    return throughput