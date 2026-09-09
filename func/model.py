"""Urban-macro (UMa) propagation + SINR model, Eq. (6)-(7) of the paper.

The channel follows the paper's Table:
  - path loss   PL = a_q + b_q * log10(d3D)   (Eq. 6; carrier folded into a_q)
  - GUEs: NLoS  (a at f_c, b=30)   -- Rayleigh small-scale fading
  - UAVs: pure LoS (a at f_c, b=22) -- |h|^2 = 1
  - f_c = 3.5 GHz (a_q scaled from the 2 GHz paper table by 20 log10(f_c/2))
  - log-normal shadow fading (6 dB GUE / 4 dB UAV)
  - directional 3-sector antenna: Amax=14 dBi, theta3dB=10 deg, phi3dB=65 deg
  - positive vertical tilt = up-tilt (reference paper convention)
"""
import numpy as np
from typing import TYPE_CHECKING
from config import (
    A_MAX, TX_POWER_DBM, THETA_3DB, PHI_3DB, BS_HEIGHT,
    GUE_PATHLOSS_A, GUE_PATHLOSS_B, UAV_PATHLOSS_A, UAV_PATHLOSS_B,
    GUE_SHADOW_STD, UAV_SHADOW_STD, NOISE_FIGURE,
    SUB_CARRIER_SPACING, SUB_CARRIERS_PER_PRB, PRB_BANDWIDTH, PRB_COUNT,
    antenna_pattern_gain, TILT_MIN, TILT_MAX, TILT_INIT,
)

if TYPE_CHECKING:
    from classes.bs import BaseStation


class UMacro:

    rng = np.random.default_rng(seed=42)

    def __init__(self):
        self._subcarriercount = PRB_COUNT * SUB_CARRIERS_PER_PRB
        self._subcarrierperprb = SUB_CARRIERS_PER_PRB
        self._prbcount = PRB_COUNT
        self._subcarrierspacing = SUB_CARRIER_SPACING
        self._prb_bandwidth = PRB_BANDWIDTH
        self._bslist: "list[BaseStation]" = []
        self._corridors: "list" = []
        self._users: "list" = []          # all GUEs + UAVs
        self._tilt_min = TILT_MIN
        self._tilt_max = TILT_MAX
        # deterministic receive power constants
        self._noise_w = 10 ** ((-174 + 10 * np.log10(PRB_BANDWIDTH) + NOISE_FIGURE - 30) / 10)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------
    @property
    def basestations(self) -> "list[BaseStation]":
        return self._bslist

    @property
    def corridors(self) -> list:
        return self._corridors

    @property
    def users(self) -> list:
        return self._users

    @property
    def prb_bandwidth(self) -> float:
        return self._prb_bandwidth

    @property
    def prbcount(self) -> float:
        return self._prbcount

    @property
    def noise_power_w(self) -> float:
        return self._noise_w

    @prbcount.setter
    def prbcount(self, new_value: int) -> None:
        self._prbcount = new_value
        self._subcarriercount = new_value * self._subcarrierperprb

    def addcorridor(self, corridor) -> None:
        self._corridors.append(corridor)

    def addstation(self, basestation) -> None:
        self._bslist.append(basestation)

    def set_users(self, users: list) -> None:
        for bs in self.basestations:
            bs._usersassociated = []
        self._users = list(users)

    # ------------------------------------------------------------------
    # Geometry (cached per user-BS pair)
    # ------------------------------------------------------------------
    def _register_geometry(self, user) -> None:
        if user._geom is not None:
            return
        bs = self.basestations
        B = len(bs)
        x, y = user.coord
        h = user.height
        bx = np.array([b.location[0] for b in bs])
        by = np.array([b.location[1] for b in bs])
        phi = np.array([b.phi for b in bs])
        d2 = np.hypot(bx - x, by - y)
        d3 = np.sqrt(d2 ** 2 + (h - BS_HEIGHT) ** 2)
        elev = np.arctan2(h - BS_HEIGHT, d2)                       # Eq. (4)
        az = (np.arctan2(y - by, x - bx) - phi + np.pi) % (2 * np.pi) - np.pi  # Eq. (5)
        ah = antenna_pattern_gain(az, PHI_3DB)
        if user.usertype == "GroundUser":
            a, b = GUE_PATHLOSS_A, GUE_PATHLOSS_B
        else:
            a, b = UAV_PATHLOSS_A, UAV_PATHLOSS_B
        pl = a + b * np.log10(np.maximum(d3, 10.0))                # Eq. (6)
        user._geom = {
            "elev": elev, "az": az, "ah": ah, "d2": d2, "d3": d3,
            "pl": pl, "bx": bx, "by": by, "phi": phi,
        }

    def _geom_matrix(self):
        for u in self.users:
            self._register_geometry(u)
        elev = np.stack([u._geom["elev"] for u in self.users])
        ah = np.stack([u._geom["ah"] for u in self.users])
        pl = np.stack([u._geom["pl"] for u in self.users])
        return elev, ah, pl

    def refresh_channels(self) -> None:
        """Draw shadow fading and small-scale fading for every (user, BS) link.

        GUEs: shadow N(0, sigma_G), |h|^2 ~ Exp(1) (Rayleigh).
        UAVs: shadow N(0, sigma_U), |h|^2 = 1 (pure LoS).
        """
        for u in self.users:
            self._register_geometry(u)
            B = len(self.basestations)
            if u.usertype == "GroundUser":
                shadow = self.rng.normal(0.0, GUE_SHADOW_STD, B)
                fade = self.rng.exponential(1.0, B)
            else:
                shadow = self.rng.normal(0.0, UAV_SHADOW_STD, B)
                fade = np.ones(B)
            u._channel = {"shadow": shadow, "fade": fade}

    # ------------------------------------------------------------------
    # Antenna / RSS / SINR  (vectorised over users x BSs)
    # ------------------------------------------------------------------
    def antenna_gain_matrix(self, theta=None) -> np.ndarray:
        """(U x B) total antenna gain in dB, Eq. (1)."""
        elev, ah, _ = self._geom_matrix()
        if theta is None:
            theta = np.array([b.theta for b in self.basestations])
        av = antenna_pattern_gain(elev - theta[None, :], THETA_3DB)   # Eq. (2)
        return A_MAX + av + ah

    def average_rss_matrix(self, theta=None) -> np.ndarray:
        """(U x B) average received signal strength in dBm (no fading)."""
        _, _, pl = self._geom_matrix()
        return TX_POWER_DBM + self.antenna_gain_matrix(theta) - pl

    def serving_index(self, theta=None) -> np.ndarray:
        """Index of the BS providing the largest average RSS (paper Sec. II.B)."""
        return np.argmax(self.average_rss_matrix(theta), axis=1)

    def sinr_matrix(self, theta=None) -> np.ndarray:
        """(U,) SINR in dB for all users, Eq. (7), using cached channels."""
        elev, _, pl = self._geom_matrix()
        if theta is None:
            theta = np.array([b.theta for b in self.basestations])
        av = antenna_pattern_gain(elev - theta[None, :], THETA_3DB)
        gain_db = A_MAX + av + np.stack([u._geom["ah"] for u in self.users])
        sh = np.stack([u._channel["shadow"] for u in self.users])
        fd = np.stack([u._channel["fade"] for u in self.users])
        lin = 10 ** ((TX_POWER_DBM - 30 + gain_db + sh - pl) / 10) * fd   # watts
        k = self.serving_index(theta)
        sig = lin[np.arange(len(self.users)), k]
        total = lin.sum(axis=1)
        sinr_lin = sig / (total - sig + self._noise_w)
        return 10 * np.log10(np.maximum(sinr_lin, 1e-12))

    def spectral_efficiency_matrix(self, theta=None) -> np.ndarray:
        """(U,) spectral efficiency  log2(1 + gamma) in bps/Hz."""
        sinr = 10 ** (self.sinr_matrix(theta) / 10)
        return np.log2(1.0 + sinr)

    def sinr_for_users(self, users: list, theta=None) -> np.ndarray:
        """(n,) SINR in dB for a subset of users (interference from all BSs)."""
        B = len(self.basestations)
        if theta is None:
            theta = np.array([b.theta for b in self.basestations])
        for u in users:
            self._register_geometry(u)
            if u._channel is None:
                self.refresh_channels()
        elev = np.stack([u._geom["elev"] for u in users])
        ah = np.stack([u._geom["ah"] for u in users])
        pl = np.stack([u._geom["pl"] for u in users])
        av = antenna_pattern_gain(elev - theta[None, :], THETA_3DB)
        gain = A_MAX + av + ah
        sh = np.stack([u._channel["shadow"] for u in users])
        fd = np.stack([u._channel["fade"] for u in users])
        lin = 10 ** ((TX_POWER_DBM - 30 + gain + sh - pl) / 10) * fd
        k = np.argmax(TX_POWER_DBM + gain - pl, axis=1)
        sig = lin[np.arange(len(users)), k]
        total = lin.sum(axis=1)
        return 10 * np.log10(np.maximum(sig / (total - sig + self._noise_w), 1e-12))

    def user_elevations(self, users: list, bs) -> np.ndarray:
        """Elevation angle (rad) of each user w.r.t. the given BS."""
        idx = self.basestations.index(bs)
        return np.array([u._geom["elev"][idx] for u in users])

    def sinr_for_serving(self, users: list, bs, theta=None) -> np.ndarray:
        """(n,) SINR in dB assuming bs serves every user (Algorithm 1).

        Used for the per-cell gradient, where the cell partition U_b is
        fixed during the inner loop: the signal comes from bs and all other
        BSs are treated as interferers.
        """
        idx = self.basestations.index(bs)
        if theta is None:
            theta = np.array([b.theta for b in self.basestations])
        for u in users:
            self._register_geometry(u)
            if u._channel is None:
                self.refresh_channels()
        elev = np.stack([u._geom["elev"] for u in users])
        ah = np.stack([u._geom["ah"] for u in users])
        pl = np.stack([u._geom["pl"] for u in users])
        av = antenna_pattern_gain(elev - theta[None, :], THETA_3DB)
        gain = A_MAX + av + ah
        sh = np.stack([u._channel["shadow"] for u in users])
        fd = np.stack([u._channel["fade"] for u in users])
        lin = 10 ** ((TX_POWER_DBM - 30 + gain + sh - pl) / 10) * fd
        sig = lin[:, idx]
        total = lin.sum(axis=1)
        return 10 * np.log10(np.maximum(sig / (total - sig + self._noise_w), 1e-12))

    # ------------------------------------------------------------------
    # Association (best average RSS)
    # ------------------------------------------------------------------
    def associate_random(self) -> list:
        """Random initial partition (reference Algorithm 1).

        The reference paper initializes each user with a random base station;
        the subsequent RSS-based re-association + tilt updates then steer the
        partition toward the corridor-aware configuration, avoiding the
        symmetric zero-tilt local optimum.
        """
        idx = self.rng.integers(0, len(self.basestations), size=len(self.users))
        for u, j in zip(self.users, idx):
            u.associated_with = self.basestations[int(j)]
        return list(idx)

    def associate_all(self, theta=None) -> list:
        """Assign every user to the BS of largest average RSS (Eq. 9).

        The associated_with setter transparently moves users between cells,
        so membership stays consistent without clearing lists (clearing
        first would drop users whose association is unchanged).
        """
        k = self.serving_index(theta)
        for u, idx in zip(self.users, k):
            u.associated_with = self.basestations[int(idx)]
        return list(k)

    def compute_all_sinr(self, theta=None) -> np.ndarray:
        """Update user.SINR from the current channel snapshot and tilts."""
        sinr = self.sinr_matrix(theta)
        for u, s in zip(self.users, sinr):
            u.SINR = s
        return sinr

    # ------------------------------------------------------------------
    # Legacy single-link API (kept for compatibility)
    # ------------------------------------------------------------------
    def euclidean_distance(self, basestation, user) -> float:
        ux, uy = user.coord
        bx, by = basestation.location[:2]
        return float(np.sqrt((ux - bx) ** 2 + (uy - by) ** 2
                             + (user.height - basestation.height) ** 2))

    def pathloss(self, distance: float, freq: float, bs, user) -> float:
        d3 = max(distance, 10.0)
        if user.usertype == "GroundUser":
            a, b = GUE_PATHLOSS_A, GUE_PATHLOSS_B
        else:
            a, b = UAV_PATHLOSS_A, UAV_PATHLOSS_B
        return float(a + b * np.log10(d3))

    def shadowfading(self, user) -> float:
        return float(self.rng.normal(0.0, UAV_SHADOW_STD if user.usertype != "GroundUser"
                                     else GUE_SHADOW_STD))

    def smallscalefading(self, user) -> float:
        if user.usertype == "GroundUser":
            return float(self.rng.exponential(1.0))
        return 1.0

    def largescalegain(self, antenna_gain: float, shadowfading: float,
                       pathloss: float) -> float:
        return 10 ** ((antenna_gain + shadowfading - pathloss) / 10)

    def thermalnoise(self, bandwidth: float) -> float:
        """bandwidth in MHz -> thermal noise power in W."""
        noise_dbm = -174 + 10 * np.log10(bandwidth * 1e6) + NOISE_FIGURE
        return 10 ** ((noise_dbm - 30) / 10)

    def SINR(self, servingbs, user) -> float:
        """SINR (dB) for a single user w.r.t. its serving BS, Eq. (7)."""
        self._register_geometry(user)
        if user._channel is None:
            self.refresh_channels()
        B = len(self.basestations)
        theta = np.array([b.theta for b in self.basestations])
        idx = self.basestations.index(servingbs)
        lin = 10 ** ((TX_POWER_DBM - 30
                      + self.antenna_gain_matrix(theta)[self.users.index(user)]
                      + user._channel["shadow"] - user._geom["pl"]) / 10) \
            * user._channel["fade"]
        sig = lin[idx]
        total = lin.sum()
        sinr = 10 * np.log10(max(sig / (total - sig + self._noise_w), 1e-12))
        user.SINR = float(sinr)
        return float(sinr)
