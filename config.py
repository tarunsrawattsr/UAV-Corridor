import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from classes.bs import BaseStation

pi, cos, sin = np.pi, np.cos, np.sin

ISD = 500

rng = np.random.default_rng(seed=42)

# Base Stations
bs_location = [
    [0, 0, 0],
    [0, 0, 2*pi/3],
    [0, 0, 4*pi/3],
    [500*cos(0), 500*sin(0), 0],
    [500*cos(0), 500*sin(0), 2*pi/3],
    [500*cos(0), 500*sin(0), 4*pi/3],
    [500*cos(pi/3), 500*sin(pi/3), 0],
    [500*cos(pi/3), 500*sin(pi/3), 2*pi/3],
    [500*cos(pi/3), 500*sin(pi/3), 4*pi/3],
    [500*cos(2*pi/3), 500*sin(2*pi/3), 0],
    [500*cos(2*pi/3), 500*sin(2*pi/3), 2*pi/3],
    [500*cos(2*pi/3), 500*sin(2*pi/3), 4*pi/3],
    [500*cos(pi), 500*sin(pi), 0],
    [500*cos(pi), 500*sin(pi), 2*pi/3],
    [500*cos(pi), 500*sin(pi), 4*pi/3],
    [500*cos(4*pi/3), 500*sin(4*pi/3), 0],
    [500*cos(4*pi/3), 500*sin(4*pi/3), 2*pi/3],
    [500*cos(4*pi/3), 500*sin(4*pi/3), 4*pi/3],
    [500*cos(5*pi/3), 500*sin(5*pi/3), 0],
    [500*cos(5*pi/3), 500*sin(5*pi/3), 2*pi/3],
    [500*cos(5*pi/3), 500*sin(5*pi/3), 4*pi/3],
]

bs_count = len(bs_location)
#bslist:list["BaseStation"] = []

# UAV
UAV_corridors = [
    [-320, -280, -400, 400],
    [-120 ,-80 ,-400 ,400],
    [80 ,120 ,-400 ,400],
    [280 ,320 ,-400 ,400]
]
uav_count = 3
#uavlist = []

# Ground User
gue_count = 10
#guelist = []

# Combined user list
# combined_users = []

# corridor constant (k) used in equation 23 controls the strength of barrier
corridor_constant = 10

# Barrier strength(k)
barrier_strength = 1
minimum_downlink_throughput = 10

# Lerning rate
learningrate = 0.01
threshold = 1