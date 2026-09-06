"""UMacro network model and channel/geometry helpers."""

import numpy as np

from classes.bs import BaseStation
from classes.user import GroundUser, UAV
from config import (
    A_MAX,
    BANDWIDTH_HZ,
    BS_HEIGHT_M,
    CARRIER_FREQ_HZ,
    GUE_HEIGHT_M,
    GUE_PATHLOSS_A,
    GUE_PATHLOSS_B,
    GUE_SHADOW_STD,
    NOISE_PSD_DBM_HZ,
    PRB_COUNT,
    RHO_0_DB,
    SPEED_OF_LIGHT,
    THETA_3DB,
    TX_POWER_DBM,
    UAV_PATHLOSS_A,
    UAV_PATHLOSS_B,
    UAV_SHADOW_STD,
    rng,
)
from func.helper import (
    antenna_pattern_gain,
    azimuth_pattern_gain,
    pathloss_db,
    spherical_elevation_rad,
)


class UMacro:
    """UMacro hexagonal deployment network simulator."""

    def __init__(self, seed: int = 42):
        self._bslist = []
        self._corridorlist = []
        self._users = []
        self.rng = np.random.default_rng(seed)
        self.prbcount = PRB_COUNT
        self.systembandwidth = BANDWIDTH_HZ
        self.bs_height = BS_HEIGHT_M
        self.carrier_freq = CARRIER_FREQ_HZ
        self.speed_of_light = SPEED_OF_LIGHT
        self.rho0_db = RHO_0_DB
        self.noise_psd_dbm = NOISE_PSD_DBM_HZ
        self._noise_w = 10 ** ((self.noise_psd_dbm - 30) / 10) * (self.systembandwidth / self.prbcount)

    # ------------------------------------------------------------------
    # Infrastructure management
    # ------------------------------------------------------------------
    @property
    def basestations(self) -> list:
        return self._bslist

    @property
    def corridors(self) -> list:
        return self._corridorlist

    @property
    def users(self) -> list:
        return self._users

    def addstation(self, basestation) -> None:
        basestation._model = self
        self._bslist.append(basestation)

    def addcorridor(self, corridor) -> None:
        self._corridorlist.append(corridor)

    def add_corridor(self, corridor) -> None:
        self._corridorlist.append(corridor)

    def set_users(self, users: list) -> None:
        for bs in self.basestations:
            bs._usersassociated = []
        self._users = list(users)

    # ------------------------------------------------------------------
    # Geometry and channel calculations
    # ------------------------------------------------------------------
    def _register_geometry(self, user) -> None:
        """Precomputes 2D distance, 3D distance, elevation angle, horizontal
        antenna gain, and pathloss from every BS to this user."""
        if hasattr(user, "_geom") and user._geom is not None:
            return
        ux, uy = user.coord[:2]
        uh = user.coord[2] if len(user.coord) > 2 else GUE_HEIGHT_M
        is_uav = user.usertype != "GroundUser"

        bpos = np.array([b.location[:2] for b in self.basestations])
        bphi = np.array([b.phi for b in self.basestations])

        dx = ux - bpos[:, 0]
        dy = uy - bpos[:, 1]
        d2d = np.sqrt(dx * dx + dy * dy)
        d2d = np.maximum(d2d, 1.0)
        dh = uh - self.bs_height
        d3d = np.sqrt(d2d * d2d + dh * dh)

        elev = np.arctan2(dh, d2d)
        phi_user = np.arctan2(dy, dx)
        phi_diff = phi_user - bphi
        ah = azimuth_pattern_gain(phi_diff)

        a_pl = UAV_PATHLOSS_A if is_uav else GUE_PATHLOSS_A
        b_pl = UAV_PATHLOSS_B if is_uav else GUE_PATHLOSS_B
        pl = pathloss_db(d3d, a_pl, b_pl, self.carrier_freq)

        user._geom = {
            "d2d": d2d,
            "d3d": d3d,
            "elev": elev,
            "ah": ah,
            "pl": pl,
            "is_uav": is_uav,
        }

    def refresh_channels(self) -> None:
        """Draws fresh shadowing and small-scale fading for all users."""
        B = len(self.basestations)
        for u in self._users:
            self._register_geometry(u)
            if u.usertype == "GroundUser":
                sh = self.rng.normal(0.0, GUE_SHADOW_STD, B)
                fade = self.rng.exponential(1.0, B)
            else:
                sh = self.rng.normal(0.0, UAV_SHADOW_STD, B)
                fade = np.ones(B)
            u._channel = {"shadow": sh, "fade": fade}

    # ------------------------------------------------------------------
    # RSS and Association
    # ------------------------------------------------------------------
    def rss_for_user(self, user, theta=None) -> np.ndarray:
        """(B,) received power in linear Watts from each BS to `user`."""
        self._register_geometry(user)
        if user._channel is None:
            self.refresh_channels()
        if theta is None:
            theta = np.array([b.theta for b in self.basestations])

        elev = user._geom["elev"]
        ah = user._geom["ah"]
        pl = user._geom["pl"]
        av = antenna_pattern_gain(elev - theta, THETA_3DB)
        gain = A_MAX + av + ah
        sh = user._channel["shadow"]
        rx_dbm = TX_POWER_DBM + gain + sh - pl
        fade = user._channel["fade"]
        return 10 ** ((rx_dbm - 30) / 10) * fade

    def associate_all(self, theta=None) -> list:
        """Associates each user to the BS with max RSS (Algorithm 3 line 3).
        Clears existing associations and returns the list of serving BS indices."""
        for bs in self.basestations:
            bs._usersassociated = []

        if theta is None:
            theta = np.array([b.theta for b in self.basestations])

        serving = []
        for u in self._users:
            rss = self.rss_for_user(u, theta=theta)
            best_idx = int(np.argmax(rss))
            bs = self.basestations[best_idx]
            u.associated_with = bs
            bs.userassociated.append(u)
            serving.append(best_idx)
        return serving

    # ------------------------------------------------------------------
    # SINR
    # ------------------------------------------------------------------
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
