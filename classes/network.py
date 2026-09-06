"""Model: cell-level M/G/1 queueing + claims / minimum-PRB rules (Sec. II.C).

Implements Proposition 1  (Eq. 12) and the claim / minimum-PRB definitions
of the paper:  Eq. (14), Eq. (15), Eq. (22), Eq. (27), Eq. (28).
"""
from typing import TYPE_CHECKING, List
import numpy as np
from config import (
    PRB_BANDWIDTH, UAV_MIN_DOWNLINK_RATE, UAV_MAX_PRBS,
)

if TYPE_CHECKING:
    from classes.bs import BaseStation
    from classes.user import GroundUser, UAV, UAVcorridor
    from func.model import UMacro


class Model:

    def __init__(self, model: "UMacro"):
        self._model = model
        self._min_downlink_throughput = UAV_MIN_DOWNLINK_RATE
        self._maxprbnongue = UAV_MAX_PRBS

    # ------------------------------------------------------------------
    @property
    def model(self) -> "UMacro":
        return self._model

    @property
    def minimum_downlink_throughput(self) -> float:
        return self._min_downlink_throughput

    @property
    def maximumprbnongue(self) -> float:
        """n_a^max: maximum PRBs a BS can allocate to a UAV (Eq. 22)."""
        return self._maxprbnongue

    # ------------------------------------------------------------------
    # Cell-level traffic statistics, Eq. (8)-(9)
    # ------------------------------------------------------------------
    def _gues(self, bs: "BaseStation") -> List["GroundUser"]:
        return [u for u in bs.userassociated if u.usertype == "GroundUser"]

    def aggregatearrivalrate(self, bs: "BaseStation") -> float:
        """lambda_tot^b (packets/s), Eq. (8)."""
        return float(sum(u.arrivalrate for u in self._gues(bs)))

    def aggregatetrafficload(self, bs: "BaseStation") -> float:
        """Lambda^b (bps), Eq. (9)."""
        return float(sum(u.arrivalrate * u.packetsize for u in self._gues(bs)))

    def meanpacketsize(self, bs: "BaseStation") -> float:
        """Lbar^b (bits), Eq. (9)."""
        tot = self.aggregatearrivalrate(bs)
        if tot <= 0:
            return 0.0
        return float(sum(u.arrivalrate * u.packetsize for u in self._gues(bs)) / tot)

    def secondmoment(self, bs: "BaseStation") -> float:
        """E[L^2_b], Eq. (9) (exponential packet sizes -> E[L_g^2] = 2 Lbar_g^2)."""
        tot = self.aggregatearrivalrate(bs)
        if tot <= 0:
            return 0.0
        return float(sum(u.arrivalrate * 2 * u.packetsize ** 2 for u in self._gues(bs)) / tot)

    def squaredcoeff(self, bs: "BaseStation") -> float:
        """C^2_{L_b} = E[L^2_b]/Lbar^2_b - 1, Eq. (9)."""
        lbar = self.meanpacketsize(bs)
        if lbar <= 0:
            return 0.0
        return max(self.secondmoment(bs) / lbar ** 2 - 1.0, 0.0)

    # ------------------------------------------------------------------
    # Service rate & queueing (Proposition 1)
    # ------------------------------------------------------------------
    def service_rate_from_prb(self, bs: "BaseStation", prbs: float) -> float:
        """r_b = N_b^GUE * B_PRB * sum_g log2(1+gamma_g)  (Sec. II.C)."""
        return prbs * PRB_BANDWIDTH * self.totalspectralefficiency(bs)

    def minimumservicerate(self, bs: "BaseStation") -> float:
        """r*_b, Eq. (12) — minimum service rate for stability and delay."""
        load = self.aggregatetrafficload(bs)
        lbar = self.meanpacketsize(bs)
        if bs.guecount == 0 or load <= 0:
            return 0.0
        D = bs.delay                                  # D_cell
        c2 = self.squaredcoeff(bs)
        num = (D * load + lbar
               + np.sqrt((D * load - lbar) ** 2
                         + 2 * D * load * lbar * (1 + c2)))
        return float(num / (2 * D))

    def servicerate(self, bs: "BaseStation") -> float:
        return self.service_rate_from_prb(bs, self.minimumprbgue(bs))

    # ------------------------------------------------------------------
    # Spectral efficiency helpers (cached SINR from UMacro)
    # ------------------------------------------------------------------
    def _sinr_linear(self, user) -> float:
        return 10 ** (user.SINR / 10.0)

    def spectralefficiency(self, basestation: "BaseStation", user) -> float:
        """eta_e = log2(1 + gamma_e)."""
        return float(np.log2(1.0 + self._sinr_linear(user)))

    def totalspectralefficiency(self, bs: "BaseStation") -> float:
        return float(sum(self.spectralefficiency(bs, u) for u in self._gues(bs)))

    def meanspectralefficiency(self, bs: "BaseStation") -> float:
        """eta_bar^b_g: average GUE spectral efficiency in the cell."""
        gues = self._gues(bs)
        if not gues:
            return 0.0
        return float(np.mean([self.spectralefficiency(bs, u) for u in gues]))

    # ------------------------------------------------------------------
    # Minimum PRB requirements (Eqs. 14, 22, 27)
    # ------------------------------------------------------------------
    def minimumprbgue(self, bs: "BaseStation") -> int:
        """N_b^{GUE,min}, Eq. (14)."""
        if bs.guecount == 0:
            return 0
        rstar = self.minimumservicerate(bs)
        etabar = self.meanspectralefficiency(bs)
        if rstar <= 0 or etabar <= 0:
            return 0
        return int(np.ceil(rstar / (PRB_BANDWIDTH * etabar)))

    def minimumprbnongue(self, user) -> int:
        """n_a^min, Eq. (27): PRBs to meet R_min^u at SINR gamma_a, bounded by n_a^max."""
        if user.usertype == "GroundUser":
            return 0
        r_min = getattr(getattr(user, "corridor", None), "minimumdownlinkthroughput", self.minimum_downlink_throughput)
        gamma_lin = self._sinr_linear(user)
        eta = np.log2(1.0 + gamma_lin)
        if eta <= 0:
            c = int(np.ceil(r_min / PRB_BANDWIDTH))
        else:
            c = int(np.ceil(r_min / (PRB_BANDWIDTH * eta)))
        return min(c, self._maxprbnongue)

    def minimumspectralcorridor(self, basestation: "BaseStation",
                                user: "UAV") -> float:
        """tau_a, Eq. (22)."""
        return (self.minimum_downlink_throughput
                / (basestation.max_prb_uav * PRB_BANDWIDTH))

    def prbdemand(self, bs: "BaseStation") -> float:
        """F_b, Eq. (28): total minimum PRB demand of the cell."""
        demand = self.minimumprbgue(bs)
        for u in bs.userassociated:
            if u.usertype != "GroundUser":
                demand += self.minimumprbnongue(u)
        return demand

    # ------------------------------------------------------------------
    # Queueing delay (Eq. 10) — used for verification only
    # ------------------------------------------------------------------
    def queuedelay(self, bs: "BaseStation") -> float:
        """Pollaczek-Khinchine queueing delay (second fraction of Eq. 10)."""
        arrival = self.aggregatearrivalrate(bs)
        rb = self.servicerate(bs)
        if rb <= 0:
            return float("inf")
        es = self.secondmoment(bs) / rb ** 2        # E[S_b^2]
        denom = 2 * (1 - arrival * (self.meanpacketsize(bs) / rb))
        if denom <= 0:
            return float("inf")
        return float(arrival * es / denom)

    def meansystemdelay(self, bs: "BaseStation") -> float:
        return float(self.meanpacketsize(bs) / max(self.servicerate(bs), 1e-12)
                     + self.queuedelay(bs))
