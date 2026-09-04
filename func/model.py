import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from classes.bs import BaseStation, UAV, UAVcorridor

class UMacro:

    PATHLOSS = {
        "GroundUser":[39.08, 13.5, 20],
        "BelowBP":[28, 22, 20],
        "AboveBP":[40, 28, 20]
    }

    SHADOW_FADING = {
        "GroundUser": 6.0,
        "UAV": 4.0,
        "Region": 4.0
    }

    DELAY = {
        "LoS": 10 ** (-6.955 - (0.0963 * np.log10(3.5))),
        "NLoS": 10 ** (-6.28 - (0.204 * np.log10(3.5)))
    }

    CLUSTER = {
        "LoS": 12,
        "NLoS": 20
    }

    speed_of_light = 3.0e8
    r_tau = 2.3
    per_cluster_shadowing = 3.0
    k_factor = None
    rng = np.random.default_rng(seed=42)
    
    def __init__(self):
        self._subcarriercount = 3300  # 3300 active subcarriers
        self._subcarrierperprb = 12 # 12 subcarriers per prb
        self._prbcount = self._subcarriercount // self._subcarrierperprb # 275 prb
        self._subcarrierspacing = 30e3 # 30kHz subcarrier spacing
        self._prb_bandwidth = self._subcarrierperprb * self._subcarrierspacing # 360 kHz
        self._bslist:list["BaseStation"] = []
        self._corridors:list["UAVcorridor"] = []

    @property
    def basestations(self) -> list["BaseStation"]:
        return self._bslist

    @property
    def prb_bandwidth(self) -> float:
        return self._prb_bandwidth

    @property
    def corridors(self) -> list["UAVcorridor"]:
        return self._corridors

    @property
    def prbcount(self) -> float:
        return self._prbcount

    @property
    def subcarrierinprb(self) -> float:
        return self._subcarrierperprb

    @property
    def totalsubcarriers(self) -> float:
        return self._subcarriercount

    @prbcount.setter
    def prbcount(self, new_value:int) -> None:
        self._prbcount = new_value

    def addcorridor(self, corridor:"UAVcorridor") -> None:
        self._corridors.append(corridor)

    def addstation(self, basestation:"BaseStation") -> None:
        self.basestations.append(basestation)

    def euclidean_distance(self, basestation:"BaseStation", user) -> float:
        ux, uy  = user.coord
        bx, by = basestation.location[:2]
        huser, hbs = user.height, basestation.height

        distance = np.sqrt((ux - bx) ** 2 + (uy - by) ** 2 + (huser - hbs) ** 2)
        return distance

    def pathloss(self, distance:float, freq:float, bs:"BaseStation", user) -> float:
        los, nlos = 0, 0
        freq_hz = freq * 1e9
        bs_heighteff = bs.height - 1.0
        user_heighteff = user.height - 1.0

        breakingpoint = (4 * bs_heighteff * user_heighteff * freq_hz) / self.speed_of_light

        if distance < 10.0:
            raise ValueError("Path-loss model is not defined for distance < 10 m.")

        if 10 <=distance <= breakingpoint:
            af, bf, cf = self.PATHLOSS["BelowBP"]
            los = af + bf*np.log10(distance) + cf*np.log10(freq)
        else:
            af, bf, cf = self.PATHLOSS["AboveBP"]
            los = bf + af*np.log10(distance) + cf*np.log10(freq) - 9*np.log10((breakingpoint ** 2) + ((bs.height - user.height) ** 2))
        if user.__class__.__name__ == "GroundUser":
            af, bf, cf = self.PATHLOSS["GroundUser"]
            nlos = bf + af*np.log10(distance) + cf*np.log10(freq) - 0.6*(user.height - 1.5)
            nlos = max(los, nlos)
            return nlos
        return los

    def shadowfading(self, user) -> float:
        fading = 0
        if user.__class__.__name__ == "GroundUser":
            fading = self.rng.normal(0, self.SHADOW_FADING["GroundUser"])
        elif user.__class__.__name__ == "UAV":
            fading = self.rng.normal(0,self.SHADOW_FADING["UAV"])
        else:
            fading = self.rng.normal(0, self.SHADOW_FADING["Region"])
        return fading

    def smallscalefading(self, user) -> float:
        # rng = np.random.default_rng()
        rng = self.rng
        rms_delay_spread = self.DELAY["NLoS"] if user.__class__.__name__ == "GroundUser" else self.DELAY["LoS"]

        # sigma_tau = rms_delay_spread * 1e-9
        sigma_tau = rms_delay_spread

        X = 0
        if user.__class__.__name__ == "GroundUser":
            X = rng.uniform(size=self.CLUSTER["NLoS"])
        else:
            X = rng.uniform(size=self.CLUSTER["LoS"])
        tau_prime = -self.r_tau * sigma_tau * np.log(X)
        tau = np.sort(tau_prime - np.min(tau_prime))

        Z = 0
        if user.__class__.__name__ == "GroundUser":            
            Z = rng.normal(0.0, self.per_cluster_shadowing, size=self.CLUSTER["NLoS"])
        else:
            Z = rng.normal(0.0, self.per_cluster_shadowing, size=self.CLUSTER["LoS"])
        P_prime = np.exp(-tau * (self.r_tau - 1) / (self.r_tau * sigma_tau)) * 10 ** (-Z / 10)
        if self.k_factor is not None:
            K = 10 ** (self.k_factor / 10)
            P_prime[0] /= (K + 1)
        P = P_prime / np.sum(P_prime)

        g = 0
        if user.__class__.__name__ == "GroundUser":
            g = (rng.normal(size=self.CLUSTER["NLoS"]) + 1j * rng.normal(size=self.CLUSTER["NLoS"])) / np.sqrt(2)
        else:
            g = (rng.normal(size=self.CLUSTER["LoS"]) + 1j * rng.normal(size=self.CLUSTER["LoS"])) / np.sqrt(2)
        h_clusters = np.sqrt(P) * g
        if self.k_factor is not None:
            K = 10 ** (self.k_factor / 10)
            h_clusters[0] += np.sqrt(K / (K + 1))

        k = np.arange(self._subcarriercount) - self._subcarriercount // 2
        f = k * self._subcarrierspacing
        H = np.zeros(self._subcarriercount, dtype=complex)
        if user.__class__.__name__ == "GroundUser":
            for n in range(self.CLUSTER["NLoS"]):
                H += h_clusters[n] * np.exp(-1j * 2 * np.pi * f * tau[n])
        else:
            for n in range(self.CLUSTER["LoS"]):
                H += h_clusters[n] * np.exp(-1j * 2 * np.pi * f * tau[n])

        H /= np.sqrt(np.mean(np.abs(H) ** 2))
        # return np.mean(np.abs(H)**2)
        # return np.abs(H[0]) ** 2
        return np.abs(H[self._subcarriercount // 2]) ** 2    # latest-1
        # return np.mean(np.abs(H)**2)            # latest-2

    def largescalegain(self, antenna_gain:float, shadowfading: float, pathloss:float) -> float:
        gain = 10 ** ((antenna_gain + shadowfading - pathloss)/10)
        return gain

    def thermalnoise(self, bandwidth:float) -> float:
        temp_noise:float = -174 + 10 * np.log10(bandwidth * 1e6) + 9
        noise = 10 ** ((temp_noise - 30)/10)
        return noise

    def SINR(self, servingbs:"BaseStation", user) -> float:
        """ Calculate SINR for a user from basestation """
        sinr:float = 0
        totalsum:float = 0
        elevation = servingbs.elevation_angle(bs_coord=servingbs.location,user_coord=user.coord,height_bs=servingbs.height,height_user=user.height)
        verticalgain = servingbs.vertical_gain(elevation_angle=elevation,vertical_tilt=servingbs.theta)
        azimuth = servingbs.azimuth_angle(bs_coord=servingbs.location,user_coord=user.coord,azimuth_tilt=servingbs.phi)
        horizontalgain = servingbs.horizontal_gain(azimuth_angle=azimuth)
        antennagain = servingbs.antenna_gain(vertical_gain=verticalgain, horizontal_gain=horizontalgain)
        distance = self.euclidean_distance(servingbs, user)
        shadow_fading = self.shadowfading(user=user)
        loss = self.pathloss(distance=distance, freq=servingbs.frequency, bs=servingbs, user=user)
        small_fading = self.smallscalefading(user=user)
        large_scale_gain = self.largescalegain(antenna_gain=antennagain, shadowfading=shadow_fading, pathloss=loss)
        numerator = 10 ** ((servingbs.transmissionpower - 30) / 10) * large_scale_gain * small_fading
        for other_bs in self.basestations:
            if other_bs.ID != servingbs.ID:
                other_elevation = other_bs.elevation_angle(bs_coord=other_bs.location,user_coord=user.coord,height_bs=other_bs.height,height_user=user.height)
                other_vertical_gain = other_bs.vertical_gain(elevation_angle=other_elevation,vertical_tilt=other_bs.theta)
                other_azimuth = other_bs.azimuth_angle(bs_coord=other_bs.location,user_coord=user.coord,azimuth_tilt=other_bs.phi)
                other_horizontal_gain = other_bs.horizontal_gain(azimuth_angle=other_azimuth)
                other_antenna_gain = other_bs.antenna_gain(vertical_gain=other_vertical_gain, horizontal_gain=other_horizontal_gain)
                other_distance = self.euclidean_distance(basestation=other_bs,user=user)    
                other_shadow_fading = self.shadowfading(user=user)
                other_loss = self.pathloss(distance=other_distance, freq=servingbs.frequency, bs=other_bs, user=user)
                other_small_fading = self.smallscalefading(user=user)
                other_large_gain = self.largescalegain(antenna_gain=other_antenna_gain, shadowfading=other_shadow_fading, pathloss= other_loss)
                totalsum += 10 ** ((other_bs.transmissionpower - 30) / 10) * other_large_gain * other_small_fading
        noise = self.thermalnoise(bandwidth=servingbs.channel_bandwidth)
        denominator = totalsum + noise
        # print("Tx power dBm:", servingbs.transmissionpower)
        # print("Antenna gain dB:", antennagain)
        # print("Shadow fading dB:", shadow_fading)
        # print("Path loss dB:", loss)
        # print("Large-scale gain:", large_scale_gain)
        # print("Small-scale gain:", small_fading)
        # print("Numerator:", numerator)
        # print("Interference:", totalsum)
        # print("Noise:", self.thermalnoise(servingbs.channel_bandwidth))
        # print("SINR dB:", sinr)
        sinr = 10 * np.log10(numerator/denominator)
        user.SINR = sinr
        return sinr