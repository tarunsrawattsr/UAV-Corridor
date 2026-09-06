import random
import numpy as np
from typing import TYPE_CHECKING
from config import (
    rng, QG, GUE_ARRIVAL_MIN, GUE_ARRIVAL_MAX, GUE_MEAN_PACKET_BITS,
    UAV_corridor_heights, UAV_MIN_DOWNLINK_RATE,
)

if TYPE_CHECKING:
    from classes.bs import BaseStation


class GroundUser:
    """A ground user (GUE) at h = 1.5 m.

    The main deployment now passes an explicit `coord` (50 GUEs scattered
    in a 250 m disk around each site); the coord=None branch below is kept
    only as the paper-reference uniform-over-QG fallback.

    Traffic follows the M/G/1 cell-level model of the paper: Poisson packet
    arrivals with rate lambda_g and exponentially distributed packet sizes.
    """

    default_height = 1.5
    default_arrivalrate = (GUE_ARRIVAL_MIN + GUE_ARRIVAL_MAX) / 2.0

    def __init__(self,
                 id: int,
                 associated_with: "BaseStation" = None,
                 height: float = None,
                 coord: list[float] = None,
                 arrivalrate: float = None,
                 packetsize: float = None):
        self._height = height if height is not None else self.default_height
        self._id = id
        self._associated_with = None
        if coord is None:
            # Uniform over QG (paper Table)
            self._coord = [rng.uniform(QG[0], QG[1]), rng.uniform(QG[0], QG[1])]
        else:
            self._coord = [float(coord[0]), float(coord[1])]
        # Traffic parameters
        self._throughput_req = float(np.clip(
            rng.lognormal(mean=1.5, sigma=0.75) * 1e6, 10e6, 100e6))
        self._arrivalrate = (arrivalrate if arrivalrate is not None
                             else rng.uniform(GUE_ARRIVAL_MIN, GUE_ARRIVAL_MAX))
        self._packetsize = (packetsize if packetsize is not None
                            else float(rng.exponential(GUE_MEAN_PACKET_BITS)))
        self._sinr = 0.0
        self._claim = 0.0
        self._prb = 0.0
        self._priority = int(rng.integers(1, 5))
        # channel/geometry caches (filled by UMacro)
        self._geom = None
        self._channel = None
        if associated_with is not None:
            self.associated_with = associated_with

    # ------------------------------------------------------------------
    @property
    def ID(self) -> int:
        return self._id

    @property
    def throughput(self) -> int:
        return self._throughput_req

    @property
    def usertype(self) -> str:
        return self.__class__.__name__

    @property
    def height(self) -> float:
        return self._height

    @property
    def associated_with(self) -> "BaseStation":
        return self._associated_with

    @property
    def claim(self) -> float:
        return self._claim

    @property
    def prb(self) -> float:
        return self._prb

    @property
    def priority(self) -> int:
        return self._priority

    @property
    def coord(self) -> list[float]:
        return self._coord

    @property
    def packetsize(self) -> float:
        return self._packetsize

    @property
    def arrivalrate(self) -> float:
        return self._arrivalrate

    @property
    def SINR(self) -> float:
        return self._sinr

    @property
    def properties(self) -> list:
        return [self.usertype, self.height, self.associated_with, self.coord,
                self.claim, self.prb, self.SINR]

    # ------------------------------------------------------------------
    @packetsize.setter
    def packetsize(self, new_size: float) -> None:
        if new_size > 0:
            self._packetsize = float(new_size)
        else:
            raise ValueError("Invalid packet size. Must be > 0!")

    @arrivalrate.setter
    def arrivalrate(self, new_rate: float) -> None:
        if new_rate > 0:
            self._arrivalrate = float(new_rate)
        else:
            raise ValueError("Invalid arrival rate. Must be > 0!")

    @claim.setter
    def claim(self, new_claim: float) -> None:
        self._claim = float(new_claim)

    @SINR.setter
    def SINR(self, new_sinr: float) -> None:
        self._sinr = float(new_sinr)

    @prb.setter
    def prb(self, new_value: float) -> None:
        self._prb = float(new_value)      # 0 is allowed (deficit regime)

    @priority.setter
    def priority(self, new_prioity: int):
        if new_prioity > 0:
            self._priority = int(new_prioity)
        else:
            raise ValueError("Invalid user priority. Must be > 0")

    @associated_with.setter
    def associated_with(self, new_bs: "BaseStation") -> None:
        old_bs = self._associated_with
        if old_bs is new_bs:
            return
        if old_bs is not None:
            old_bs.removeuser(self)
        self._associated_with = new_bs
        if new_bs is not None:
            new_bs.adduser(self)


class UAVcorridor:
    """One of the N_U vertical aerial corridors Q_u (paper Table)."""

    def __init__(self, height: float, coord: list[float], corridorID: int, minthroughput: float = None):
        self._height = float(height)
        self._coord = [float(v) for v in coord]
        self._corridorID = corridorID
        self._users: "list[UAV]" = []
        self._minthroughput = float(minthroughput) if minthroughput is not None else UAV_MIN_DOWNLINK_RATE

    @property
    def height(self) -> float:
        return self._height

    @property
    def corridorID(self) -> int:
        return self._corridorID

    @property
    def users(self) -> list["UAV"]:
        return self._users

    @property
    def coord(self) -> list[float]:
        return self._coord

    @property
    def usercount(self) -> int:
        return len(self.users)

    @property
    def minimumdownlinkthroughput(self) -> float:
        return self._minthroughput

    @property
    def properties(self) -> list:
        return [self.height, self.corridorID, self.coord, self.usercount, self.users]

    def adduser(self, newuser) -> None:
        if newuser not in self._users:
            self._users.append(newuser)


class UAV:
    """A UAV corridor point a in A, placed uniformly inside its corridor Q_u."""

    def __init__(self,
                 corridor: UAVcorridor,
                 coord: list[float] = None,
                 id: int = None):
        self._corridor = corridor
        if coord is None:
            cxmin, cxmax, cymin, cymax = self._corridor.coord
            self._coord = [rng.uniform(cxmin, cxmax), rng.uniform(cymin, cymax)]
        else:
            x, y = coord
            cxmin, cxmax, cymin, cymax = self._corridor.coord
            if not (cxmin <= x <= cxmax and cymin <= y <= cymax):
                raise ValueError("UAV must be inside its designated corridor!")
            self._coord = [float(x), float(y)]
        self._corridor.adduser(self)
        self._id = id
        self._claim = 0.0
        self._prb = 0.0
        self._packetsize = float(rng.exponential(0.01 * 1024 * 1024 * 8))
        self._associated_with = None
        self._priority = int(rng.integers(1, 5))
        self._sinr = 0.0
        self._geom = None
        self._channel = None

    # ------------------------------------------------------------------
    @property
    def ID(self) -> int:
        return self._id

    @property
    def usertype(self) -> str:
        return self.__class__.__name__

    @property
    def corridor(self) -> UAVcorridor:
        return self._corridor

    @property
    def corridorID(self) -> float:
        return self.corridor.corridorID

    @property
    def height(self) -> float:
        return self.corridor.height

    @property
    def SINR(self) -> float:
        return self._sinr

    @property
    def packetsize(self) -> float:
        return self._packetsize

    @property
    def associated_with(self) -> "BaseStation":
        return self._associated_with

    @property
    def claim(self) -> float:
        return self._claim

    @property
    def prb(self) -> float:
        return self._prb

    @property
    def coord(self) -> list[float]:
        return self._coord

    @property
    def priority(self) -> int:
        return self._priority

    @property
    def properties(self) -> list:
        return [self.usertype, self.corridorID, self.height, self.coord]

    # ------------------------------------------------------------------
    @claim.setter
    def claim(self, new_claim: float) -> None:
        self._claim = float(new_claim)

    @packetsize.setter
    def packetsize(self, new_packet_size: float) -> None:
        if new_packet_size > 0:
            self._packetsize = float(new_packet_size)
        else:
            raise ValueError("Invalid packet size found!")

    @associated_with.setter
    def associated_with(self, new_bs: "BaseStation") -> None:
        old_bs = self._associated_with
        if old_bs is new_bs:
            return
        if old_bs is not None:
            old_bs.removeuser(self)
        self._associated_with = new_bs
        if new_bs is not None:
            new_bs.adduser(self)

    @prb.setter
    def prb(self, new_value: float) -> None:
        self._prb = float(new_value)

    @priority.setter
    def priority(self, new_prioity: int) -> None:
        if new_prioity > 0:
            self._priority = int(new_prioity)
        else:
            raise ValueError("Invalid user priority. Must be > 0")

    @SINR.setter
    def SINR(self, new_value: float) -> None:
        self._sinr = float(new_value)
