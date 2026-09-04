import numpy as np
from typing import TYPE_CHECKING

class BaseStation:

    """ 
        Defines a class of Type <BaseStation>

        Parameters -> 
        __________
         > theta : 10 radian
         > phi : [0, 120, 240] converted to radian
         > freq : 3.5GHz
         > transmission power : (38,46)dB
         > Vertical Halfbeamwidth : The vertical beamwidths
            of the directional antennas are denoted by θ3dB
         > Horizontal Halfbeamwidth : The horizontal beamwidths
            of the directional antennas are denoted by ϕ3dB
    """

    default_theta = np.deg2rad(10) # Variable
    default_phi = 0 # Variable
    default_freq = 3.5 # fixed
    default_vertical_halfbeamwidth = np.deg2rad(10) # fixed
    default_horizontal_halfbeamwidth = np.deg2rad(65) # fixed
    default_height = 25 # fixed
    default_max_gain = 8 # fixed
    default_servingradius = 250 # fixed
    default_channel_bandwidth = 100 # fixed
    default_cell_delay = 200e-9 # 200ns

    if TYPE_CHECKING:
        from classes.user import UAV, GroundUser

    def __init__(self,
                location:list[float],
                id:int,
                phi:float,
                theta:float=None,
                rho:float = None, 
                freq:float = None, 
                vertical_halfbeamwidth:float = None, 
                horizontal_halfbeamwidth:float = None, 
                height:int = None, 
                max_gain:float = None,
                servingradius:float = None,
                channel_bandwidth:float = None,
                cell_delay:float = None,
                users_associated:list["UAV","GroundUser"] = None):
        self._location = location
        self._id = id
        self._theta = theta if theta is not None else self.default_theta
        self._phi = phi if phi is not None else self.default_phi
        self._rho = rho if rho is not None else np.random.uniform(38,46)
        self._freq = freq if freq is not None else self.default_freq
        self._vertical_halfbeamwidth = vertical_halfbeamwidth if vertical_halfbeamwidth is not None else self.default_vertical_halfbeamwidth
        self._horizontal_halfbeamwidth = horizontal_halfbeamwidth if horizontal_halfbeamwidth is not None else self.default_horizontal_halfbeamwidth
        self._height = height if height is not None else self.default_height
        self._max_gain = max_gain if max_gain is not None else self.default_max_gain
        self._servingradius = servingradius if servingradius is not None else self.default_servingradius
        self._channel_bandwidth = channel_bandwidth if channel_bandwidth is not None else self.default_channel_bandwidth
        self._users_associated = users_associated if users_associated is not None else []
        self._delay = cell_delay if cell_delay is not None else self.default_cell_delay
        self._attenuation = 30.0
        self._max_prb_uav = 10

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
        ans = []
        for user in self.userassociated:
            if user.__class__.__name__ == "GroundUser":
                ans.append(user)
        return ans

    @property
    def guecount(self) -> float:
        return len(self.guelist)

    @property
    def usercount(self) -> int:
        return len(self.userassociated)

    @delay.setter
    def delay(self, new_delay:float) -> None:
        if new_delay > 0:
            self._delay = new_delay
        else:
            raise ValueError('Invalid delay value found. Delay must be a positive value!')

    @theta.setter
    def theta(self, new_value:float) -> None:
        self._theta = new_value

    @phi.setter
    def phi(self, new_value:float) -> None:
        self._phi = new_value

    def adduser(self, new_user):
        if new_user not in self._users_associated:
            self._users_associated.append(new_user)

    def removeuser(self, user) -> None:
        if user in self._users_associated:
            self._users_associated.remove(user)

    def elevation_angle(self, bs_coord, user_coord, height_bs, height_user) -> float:
        ux, uy = user_coord
        bx, by = bs_coord
        num = height_user - height_bs
        denom = np.sqrt((ux - bx) ** 2 + (uy - by) ** 2)
        angle = np.atan2(num,denom)
        return angle

    def vertical_gain(self, elevation_angle:float, vertical_tilt:float) -> float:
        diff = elevation_angle - vertical_tilt
        gain = 12 * (diff/self.vertical_beamwidth) ** 2
        gain = -min(gain, self.attenuation)
        return gain

    def azimuth_angle(self, bs_coord:float, user_coord:float, azimuth_tilt:float) -> float:
        qx, qy = user_coord
        bx, by = bs_coord
        angle = np.atan2(qy-by, qx-bx)
        #angle_diff = angle - azimuth_tilt
        #return (angle_diff + np.pi) % (2 * np.pi) - np.pi
        return (angle - azimuth_tilt)

    def horizontal_gain(self, azimuth_angle:float) -> float:
        diff = (azimuth_angle + np.pi) % (2 * np.pi) - np.pi
        gain = 12 * (diff/self.horizontal_beamwidth) ** 2
        gain = -min(gain, self.attenuation)
        return gain

    def antenna_gain(self, vertical_gain:float, horizontal_gain:float) -> float:
        gain = self.max_gain + (-min(-(vertical_gain + horizontal_gain), self.attenuation))
        return gain