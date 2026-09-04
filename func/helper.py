"""Helper functions: claims (Eqs. 14-15, 27), throughput evaluation, CDFs."""
import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from classes.bs import BaseStation
    from classes.network import Model
    from func.model import UMacro


def set_claims(umac: "UMacro", model: "Model") -> None:
    """Compute per-user PRB claims:
       - GUEs: c_g = (Lambda_g / Lambda_b) * N_b^GUE,min          Eq. (15)
       - UAVs: c_a = n_a^min(gamma_a) = ceil(Rmin^u/(B_PRB*eta_a)) Eq. (27)
    Requires user.SINR to be up to date (call umac.compute_all_sinr first).
    """
    for bs in umac.basestations:
        gues = [u for u in bs.userassociated if u.usertype == "GroundUser"]
        n_gue_min = model.minimumprbgue(bs)                     # Eq. (14)
        load_b = model.aggregatetrafficload(bs)                 # Lambda_b
        for u in bs.userassociated:
            if u.usertype == "GroundUser":
                if load_b > 0:
                    u.claim = (u.arrivalrate * u.packetsize) / load_b * n_gue_min
                else:
                    u.claim = 0.0
            else:
                u.claim = float(model.minimumprbnongue(u))      # Eq. (27)


def calculate_throughput(allocated_prbs, spectral_efficiency, prb_bandwidth):
    """Throughput in bit/s per user: n_e * B_PRB * eta_e  (Eq. 17)."""
    allocated_prbs = np.asarray(allocated_prbs, dtype=float)
    spectral_efficiency = np.asarray(spectral_efficiency, dtype=float)
    return allocated_prbs * prb_bandwidth * spectral_efficiency


def empirical_cdf(data):
    """Sorted sample and its empirical CDF."""
    data = np.sort(np.asarray(data, dtype=float).ravel())
    cdf = np.arange(1, len(data) + 1) / len(data)
    return data, cdf


def users_of_type(bs: "BaseStation", type_name: str):
    return [u for u in bs.userassociated if u.usertype == type_name]
