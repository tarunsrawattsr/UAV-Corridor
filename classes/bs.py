import numpy as np
from typing import TYPE_CHECKING
from config import (
    A_MAX, TX_POWER_DBM, THETA_3DB, PHI_3DB, BS_HEIGHT,
    CARRIER_FREQ, PRB_BANDWIDTH, D_CELL, antenna_pattern_gain,
)

class BaseStation:

    """Defines a 3-sector base station (BS).

    Attributes follow the paper's Table (system model & simulation setup):
    Amax = 14 dBi, rho = 43 dBm, theta3dB = 10 deg, phi3dB = 65 deg,
    h_b = 25 m, fc = 3.5 GHz.  Vertical tilt :math:`\\theta_b` is expressed
    such that *positive = up-tilt*, *negative = down-tilt* (the convention
    of the reference paper [1]), and the antenna gain follows Eqs. (1)-(3).
    """

    default_theta = 0.0                          # rad, positive = up-tilt
    default_phi = 0.0                            # rad, fixed azimuth
    default_freq = CARRIER_FREQ                  # GHz
    default_vertical_halfbeamwidth = THETA_3DB
    default_horizontal_halfbeamwidth = PHI_3DB
    default_height = BS_HEIGHT
    default_max_gain = A_MAX
    default_servingradius = 4000.0               # nominal bound; association
                                                 # is by best average RSS
    default_channel_bandwidth = PRB_BANDWIDTH / 1e6   # MHz (one PRB)
    default_cell_delay = D_CELL

    if TYPE_CHECKING:
        from classes.user import UAV, GroundUser

    def __init__(self,
                location: list[float],
                id: int,
                phi: float,
                theta: float = None,
                rho: float = None,
                freq: float = None,
                vertical_halfbeamwidth: float = None,
                horizontal_halfbeamwidth: float = None,
                height: int = None,
                max_gain: float = None,
                servingradius: float = None,
                channel_bandwidth: float = None,
                cell_delay: float = None,
                users_associated: list["UAV", "GroundUser"] = None):
        self._location = [float(v) for v in location]
        self._id = id
        self._theta = theta if theta is not None else self.default_theta
        self._phi = phi if phi is not None else self.default_phi
        self._rho = rho if rho is not None else TX_POWER_DBM
        self._freq = freq if freq is not None else self.default_freq
        self._vertical_halfbeamwidth = (vertical_halfbeamwidth
                                        if vertical_halfbeamwidth is not None
                                        else self.default_vertical_halfbeamwidth)
        self._horizontal_halfbeamwidth = (horizontal_halfbeamwidth
                                          if horizontal_halfbeamwidth is not None
                                          else self.default_horizontal_halfbeamwidth)
        self._height = height if height is not None else self.default_height
        self._max_gain = max_gain if max_gain is not None else self.default_max_gain
        self._servingradius = (servingradius
                               if servingradius is not None
                               else self.default_servingradius)
        self._channel_bandwidth = (channel_bandwidth
                                   if channel_bandwidth is not None
                                   else self.default_channel_bandwidth)
        self._users_associated = users_associated if users_associated is not None else []
        self._delay = cell_delay if cell_delay is not None else self.default_cell_delay
        self._max_prb_uav = 10       # n_a^max, used in Eq. (22)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def ID(self) -> int:
        return self._id

    @property
    def theta(self) -> float:
        return self._theta

    @property
    def phi(self) -> float:
        return self._phi

    @property
    def max_prb_uav(self) -> float:
        return self._max_prb_uav

    @property
    def attenuation(self) -> float:
        return self._attenuation

    @property
    def transmissionpower(self) -> float:
        return self._rho

    @property
    def frequency(self) -> float:
        return self._freq

    @property
    def channel_bandwidth(self) -> float:
        return self._channel_bandwidth

    @property
    def location(self) -> list[float]:
        return self._location

    @property
    def servingradius(self) -> float:
        return self._servingradius

    @property
    def delay(self) -> float:
        return self._delay

    @property
    def vertical_beamwidth(self) -> float:
        return self._vertical_halfbeamwidth

    @property
    def horizontal_beamwidth(self) -> float:
        return self._horizontal_halfbeamwidth

    @property
    def height(self) -> float:
        return self._height

    @property
    def max_gain(self) -> float:
        return self._max_gain

    @property
    def userassociated(self) -> list:
        return self._users_associated

    @property
    def guelist(self) -> list:
        return [u for u in self.userassociated if u.usertype == "GroundUser"]

    @property
    def guecount(self) -> float:
        return len(self.guelist)

    @property
    def usercount(self) -> int:
        return len(self.userassociated)

    # ------------------------------------------------------------------
    # Setters
    # ------------------------------------------------------------------
    @delay.setter
    def delay(self, new_delay: float) -> None:
        if new_delay > 0:
            self._delay = new_delay
        else:
            raise ValueError("Invalid delay value. Delay must be positive!")

    @theta.setter
    def theta(self, new_value: float) -> None:
        self._theta = float(new_value)

    @phi.setter
    def phi(self, new_value: float) -> None:
        self._phi = float(new_value)

    # ------------------------------------------------------------------
    # User management
    # ------------------------------------------------------------------
    def adduser(self, new_user) -> None:
        if new_user not in self._users_associated:
            self._users_associated.append(new_user)

    def removeuser(self, user) -> None:
        if user in self._users_associated:
            self._users_associated.remove(user)

    def clear_users(self) -> None:
        self._users_associated = []

    # ------------------------------------------------------------------
    # Antenna gains (Eqs. (1)-(5) of the paper)
    # ------------------------------------------------------------------
    def elevation_angle(self, bs_coord, user_coord, height_bs, height_user) -> float:
        """theta_{b,q} = atan2(h_q - h_b, ||q - p_b||)  (Eq. 4)."""
        ux, uy = user_coord
        bx, by = bs_coord
        num = height_user - height_bs
        denom = np.hypot(ux - bx, uy - by)
        return np.arctan2(num, denom)

    def vertical_gain(self, elevation_angle: float, vertical_tilt: float) -> float:
        """A^V_{b,q} = -12/theta3dB^2 * [theta_{b,q} - theta_b]^2  (Eq. 2)."""
        diff = elevation_angle - vertical_tilt
        return antenna_pattern_gain(diff, self.vertical_beamwidth)

    def azimuth_angle(self, bs_coord, user_coord, azimuth_tilt: float) -> float:
        """psi_{b,q} - psi_b, wrapped to [-pi, pi] (Eq. 5)."""
        qx, qy = user_coord
        bx, by = bs_coord
        angle = np.arctan2(qy - by, qx - bx) - azimuth_tilt
        return (angle + np.pi) % (2 * np.pi) - np.pi

    def horizontal_gain(self, azimuth_angle: float) -> float:
        """A^H_{b,q} = -12/phi3dB^2 * [psi_{b,q} - psi_b]^2  (Eq. 3)."""
        diff = (azimuth_angle + np.pi) % (2 * np.pi) - np.pi
        return antenna_pattern_gain(diff, self.horizontal_beamwidth)

    def antenna_gain(self, vertical_gain: float, horizontal_gain: float) -> float:
        """A_{b,q} = Amax + A^V + A^H  (Eq. 1), sidelobe capped at 30 dB."""
        return self.max_gain + vertical_gain + horizontal_gain
