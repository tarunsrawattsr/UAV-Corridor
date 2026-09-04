import random
import numpy as np
from classes.bs import BaseStation

class GroundUser:

    default_height:float = 1.5
    default_arrivalrate:float = 4

    def __init__(self, 
                associated_with:BaseStation, 
                id:int, 
                height:float=None,
                coord:list[float] = None,
                arrivalrate:float = None,
                packetsize:float = None):

        self._height = height if height is not None else self.default_height
        self._id = id
        self._associated_with = associated_with
        if coord is None:
            angle = np.random.uniform(0, 2*np.pi)
            min_radius, max_radius = 10, self._associated_with.servingradius
            distance = np.sqrt(random.random() * (max_radius**2 - min_radius**2) + min_radius**2)
            cx, cy = self._associated_with.location
            x, y = cx + distance * np.cos(angle), cy + distance * np.sin(angle)
            self._coord = [x, y]
        else:
            bx, by = self._associated_with.location
            x, y = coord
            distance = (x - bx) ** 2 + (y - by) ** 2
            if distance <=self._associated_with.servingradius ** 2:
                self._coord = coord
            else:
                raise ValueError('GUE must be within serving radius of its associated BS')
        self._associated_with.adduser(self)
        self._throughput_req = np.random.lognormal(mean=1.5, sigma=0.75) * 1e6
        self._throughput_req = np.clip(self._throughput_req, 10 * 1e6, 100 * 1e6)
        self._arrivalrate = arrivalrate if arrivalrate is not None else np.random.uniform(2.0, 10.0)
        self._packetsize = packetsize if packetsize is not None else np.random.exponential(0.5 * 1024 * 1024 * 8)
        self._sinr = 0
        self._claim = 0
        self._prb = 0
        self._priority = np.random.randint(1,5)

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
    def associated_with(self) -> BaseStation:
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
    def properties(self) -> list:
        return [self.usertype, self.height, self.associated_with, self.coord, self.claim, self.prb, self.SINR]

    @property
    def packetsize(self) -> float:
        return self._packetsize

    @property
    def arrivalrate(self) -> float:
        return self._arrivalrate

    @property
    def SINR(self) -> float:
        return self._sinr

    @packetsize.setter
    def packetsize(self, new_size:float) -> None:
        if new_size > 0:
            self._packetsize = new_size
        else:
            raise ValueError('Invalid packet size. Packet size must be greater than zero!')

    @arrivalrate.setter
    def arrivalrate(self, new_rate:float) -> None:
        if new_rate > 0:
            self._arrivalrate = new_rate
        else:
            raise ValueError('Invalid arrival rate. Arrival rate must be a positive value!')

    @claim.setter
    def claim(self, new_claim:float) -> None:
        self._claim = new_claim

    @SINR.setter
    def SINR(self, new_sinr:float) -> None:
        self._sinr = new_sinr

    @prb.setter
    def prb(self, new_value:float) -> None:
        if new_value > 0: 
            self._prb = new_value 
        else:
            raise ValueError('Invalid prb value assigned to user')

    @priority.setter
    def priority(self, new_prioity:int):
        if new_prioity > 0:
            self._priority = new_prioity
        else:
            raise ValueError('Invalid user priority assigned. Priority must be greater than zero')

class UAVcorridor:

    def __init__(self, 
                height:float, 
                coord:list[float], 
                corridorID:int):
        
        self._height = height
        self._coord = coord
        self._corridorID = corridorID
        self._users:"UAV" = []
        self._minthroughput = 10e6  # Minimum required downlink throughput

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

    def adduser(self, newuser):
        self._users.append(newuser)


class UAV:

    def __init__(self, 
                corridor:UAVcorridor, 
                coord:list[float]=None,
                id:int=None):
        
        self._corridor = corridor
        if coord is None:
            cxmin, cxmax, cymin, cymax = self._corridor.coord
            x, y = random.uniform(cxmin,cxmax) , random.uniform(cymin,cymax)
            self._coord = [x, y]
        else:
            x, y = coord
            cxmin, cxmax, cymin, cymax = self._corridor.coord
            if cxmin <= x <= cxmax and cymin <= y <= cymax:
                self._coord = coord
            else:
                raise ValueError('UAV must be inside its designated cooridor only!')
        self._corridor.adduser(self)
        self._id = id
        self._claim = 0
        self._prb = 0
        self._packetsize = np.random.exponential(0.01 * 1024 * 1024 * 8)
        self._associated_with = None
        self._priority = np.random.randint(1,5)
        self._sinr = 0

    @property
    def ID(self) -> int:
        return self._id

    @property
    def usertype(self) -> str:
        return self.__class__.__name__

    @property
    def corridor(self) -> float:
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
    def associated_with(self) -> BaseStation:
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

    @claim.setter
    def claim(self, new_claim:float) -> None:
        self._claim = new_claim

    @packetsize.setter
    def packetsize(self, new_packet_size:float) -> None:
        if new_packet_size > 0 :
            self._packetsize = new_packet_size
        else :
            raise ValueError('Invalid packet size found!')

    @associated_with.setter
    def associated_with(self, new_bs:"BaseStation") -> None:
        if new_bs is None:
            raise ValueError("Base station cannot be None.")

        old_bs = self._associated_with
        if old_bs is new_bs:
            return
        if old_bs is not None:
            old_bs.removeuser(self)
        self._associated_with = new_bs
        new_bs.adduser(self)
        
    @prb.setter
    def prb(self, new_value:float) -> None:
        if new_value > 0: 
            self._prb = new_value 
        else:
            raise ValueError('Invalid prb value assigned to user')

    @priority.setter
    def priority(self, new_prioity:int) -> None:
        if new_prioity > 0:
            self._priority = new_prioity
        else:
            raise ValueError('Invalid user priority assigned. Priority must be greater than zero')

    @SINR.setter
    def SINR(self, new_value:float) -> None:
        self._sinr = new_value

# class Region(UAVcorridor):

#     def __init__(self,
#                 coord:list[float],
#                 corridor:"UAVcorridor"):
#         self._coord = coord
#         self._corridor = corridor
#         self._height = corridor.height
#         self._claim = 0
#         self._prb = 0
#         self._packetsize = 0
#         self._priority = np.random.randint(1,5)

#     @property
#     def usertype(self) -> str:
#         return self.__class__.__name__

#     @property
#     def height(self) -> float:
#         return self._height

#     @property
#     def corridor(self) -> UAVcorridor:
#         return self._corridor
    
#     @property
#     def coord(self) -> list[float]:
#         return self._coord

#     @property
#     def claim(self) -> float:
#         return self._claim

#     @property
#     def prb(self) -> float:
#         return self._prb

#     @property
#     def priority(self) -> int:
#         return self._priority

#     @property
#     def packetsize(self) -> float:
#         return self._packetsize

#     @coord.setter
#     def coord(self, new_coord) -> None:
#         self._coord = new_coord if new_coord is not None else None

#     @claim.setter
#     def claim(self, new_claim:float) -> None:
#         self._claim = new_claim

#     @prb.setter
#     def prb(self, new_value:float) -> None:
#         if new_value > 0: 
#             self._prb = new_value 
#         else:
#             raise ValueError('Invalid prb value assigned to user')

#     @priority.setter
#     def priority(self, new_prioity:int):
#         if new_prioity > 0:
#             self._priority = new_prioity
#         else:
#             raise ValueError('Invalid user priority assigned. Priority must be greater than zero')