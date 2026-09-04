from config import *
from func.helper import *
import matplotlib.pyplot as plt
from classes.bs import BaseStation
from classes.user import GroundUser, UAVcorridor, UAV
from classes.network import Model
from func.model import UMacro
from algo.gradient_ascent import gradientascent
from algo.prb_allocation import prballocation
from algo.optimization import two_stage_alternating_optimization
import matplotlib.pyplot as plt
import matplotlib.patches as patches

""" Instantiate Urban Macro Model """
umac = UMacro()
model = Model(model=umac)

""" Adding Base Stations to simulation """
for i in range(len(bs_location)):
    umac.addstation(BaseStation(location=bs_location[i][:2],id=i,phi=bs_location[i][2]))


""" Uniformly distribute ground users around base stations """
gue_id_index = 1
for basestation in umac.basestations:
    for i in range(gue_count):
        guser = GroundUser(associated_with=basestation, id=gue_id_index)
        gue_id_index += 1


""" Adding corridors to simulation """
for i in range(len(UAV_corridors)):
    umac.addcorridor(UAVcorridor(height=120, coord=UAV_corridors[i], corridorID=i))


uav_id_index = 1
""" Uniformly distribute UAV inside corridors """
for corridor in umac.corridors:
    for i in range(uav_count):
        UAV(corridor=corridor, id=uav_id_index)
        uav_id_index += 1


""" Assign base station to UAV"""
for corridor in umac.corridors:
    for uav in corridor.users:
        ux, uy = uav.coord
        uz = uav.corridor.height

        closest_bs:"BaseStation" = None
        min_dist = float("inf")

        for bs in umac.basestations:
            bx, by = bs.location
            bz = bs.height

            distance = np.sqrt(
                (bx - ux) ** 2 +
                (by - uy) ** 2 +
                (bz - uz) ** 2
            )

            if distance <= bs.servingradius:
                uav.associated_with = bs
                bs.adduser(uav)

        # for bs in umac.basestations:
        #     bx, by = bs.location
        #     bz = bs.height

        #     distance = (bx - ux) ** 2 + (by - uy) ** 2 + (bz - uz) ** 2
        #     if distance <= (bs.servingradius ** 2) and distance < min_dist:
        #         min_dist = distance
        #         closest_bs = bs

        # if closest_bs is not None:
        #     uav.associated_with = closest_bs
        #     bs.adduser(uav)
        #     # print("UAV added to basestation",bs.ID)

""" Each user gets claim """
claims = set_claims(umac=umac, model=model)

# gradientascent(bs=umac.basestations[0],model=umac,network=model)
# prballocation(bs=umac.basestations[0],model=umac,network=model)

# """ Calculate SINR for every user """
# for bs in umac.basestations:
#     for user in bs.userassociated:
#         umac.SINR(servingbs=bs, user=user)

# for bs in umac.basestations:
#     for user in bs.userassociated:
#         if user.__class__.__name__ == "UAV":
#             print("UAV")

# """ Add regions under UAVcorridor that lie inside serving radius of base station as its user """
# for basestation in bslist:
#     for corridor in corridors:
#         regionselector(basestation=basestation, corridor=corridor)

#print([user.__class__.__name__ for user in bslist[2].userassociated])

# """ Checking gradient ascent and prballocation algorithm """
# for bs in umac.basestations:
#     gradientascent(model=umac, bs=umac, network=model)
#     prballocation(bs=umac.basestations[20], model=umac, network=model)

""" Write Algorithm 3 """
two_stage_alternating_optimization(
    umac=umac,
    network=model,
)

# CDF curve

def empirical_cdf(data):
    data = np.sort(np.asarray(data))
    cdf = np.arange(1, len(data) + 1) / len(data)
    return data, cdf

# total_claim_fig2 = 0
# for user in umac.basestations[0].userassociated:
#     total_claim_fig2 += user.claim

#     # Case1 : Fb < Nb
#     # new_prb = total_claim_fig2 + 100
#     # set_claims(umac=umac, model=model)
#     spect = [model.spectralefficiency(basestation=umac.basestations[0], user=user) for user in umac.basestations[0].userassociated]
#     req = [user.claim for user in umac.basestations[0].userassociated]
#     throughput_up = calculate_throughput(prb_bandwidth=umac.prb_bandwidth, offered_prbs=umac.prbcount, spectral_efficiency=spect, required_prbs=req)

#     # Case2 : Fb > Nb
#     # new_prb = total_claim_fig2 - 100
#     # set_claims(umac=umac, model=model)
#     spect = [model.spectralefficiency(basestation=umac.basestations[0], user=user) for user in umac.basestations[0].userassociated]
#     req = [user.claim for user in umac.basestations[0].userassociated]
#     throughput_down = calculate_throughput(prb_bandwidth=umac.prb_bandwidth, offered_prbs=umac.prbcount, spectral_efficiency=spect, required_prbs=req)

# x1, y1 = empirical_cdf(throughput_up)
# x2, y2 = empirical_cdf(throughput_down)

# plt.figure(figsize=(8, 5))
# plt.plot(x1 / 1e6, y1, label=r"$f_b \leq N_b$")
# plt.plot(x2 / 1e6, y2, label=r"$f_b > N_b$")

# plt.xlabel("User throughput (Mbps)")
# plt.ylabel("CDF")
# plt.grid(True)
# plt.legend()
# plt.tight_layout()
# plt.show()

def generate_random_claims(umac, min_prbs=10, max_prbs=40):
    for bs in umac.basestations:
        for user in bs.userassociated:
            user.claim = np.random.randint(
                min_prbs,
                max_prbs + 1
            )

throughput_underloaded = []
throughput_overloaded = []
num_realizations = 1000

for realization in range(num_realizations):

    # generate_random_claims(umac=umac)
    set_claims(umac=umac,model=model)

    users = umac.basestations[0].userassociated

    req = np.array([user.claim for user in users],dtype=float)

    F_b = np.sum(req)

    spect = np.array(
        [
            model.spectralefficiency(basestation=umac.basestations[0],user=user)
            for user in users
        ],
        dtype=float
    )

    N_b = umac.prbcount

    throughput = calculate_throughput(required_prbs=req,spectral_efficiency=spect,offered_prbs=N_b,prb_bandwidth=umac.prb_bandwidth)

    if F_b <= N_b:
        throughput_underloaded.extend(throughput)
    else:
        throughput_overloaded.extend(throughput)

x_under, y_under = empirical_cdf(throughput_underloaded)

x_over, y_over = empirical_cdf(throughput_overloaded)

plt.figure(figsize=(10, 6))

plt.plot(
    x_under / 1e6,
    y_under,
    label=r"$F_b \leq N_b$",
    linestyle="--",
    linewidth=2
)

plt.plot(
    x_over / 1e6,
    y_over,
    label=r"$F_b > N_b$",
    linestyle="-",
    linewidth=2
)

plt.xlabel("User throughput (Mbps)")
plt.ylabel("CDF")
plt.grid(True)
plt.legend()
plt.show()

# Claim vs allocated vs equal
target_bs = umac.basestations[0]  # Change index as needed
# Extract user labels and PRB metrics
user_labels = [
    (
        f"GUE {u.ID}"
        if u.__class__.__name__ == "GroundUser"
        else f"UAV {u.corridorID}"
    )
    for u in target_bs.userassociated
]
claims = [getattr(u, "claim", 0) for u in target_bs.userassociated]
allocated = [getattr(u, "prb", 0) for u in target_bs.userassociated]
equal_allocation = [(umac.prbcount / target_bs.usercount)]

# Dynamic x-axis matching associated user count
x_indices = np.arange(len(user_labels))
bar_width = 0.35

plt.figure(figsize=(9, 5))
plt.bar(
    x_indices - bar_width / 2,
    claims,
    width=bar_width,
    label="Claimed PRBs",
    color="skyblue",
    edgecolor="black",
)
plt.bar(
    x_indices + bar_width / 2,
    allocated,
    width=bar_width,
    label="Allocated PRBs",
    color="coral",
    edgecolor="black",
)
plt.bar(
    x_indices + bar_width,
    equal_allocation,
    width=bar_width,
    label="Equal Allocation",
    color="yellow",
    edgecolor="black",
)

plt.xlabel("Users")
plt.ylabel("PRB Count")
plt.title(f"Resource Allocation for Base Station {target_bs.ID}")
plt.xticks(x_indices, user_labels, rotation=30 if len(user_labels) > 6 else 0)
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()

# """ Plotting System Model """
# x = [bs.location[0] for bs in bslist]
# y = [bs.location[1] for bs in bslist]
# bs_label = [1, 2, 3, 4, 5, 6, 7]

# fig, ax = plt.subplots()
# for corridor in corridors:
#     cxmin, cxmax, cymin, cymax = corridor.coord
#     rect = patches.Rectangle((cxmin, cymin), (cxmax - cxmin), (cymax - cymin))
#     ax.add_patch(rect)
# plt.scatter(x,y, color="Red", marker='^')
# plt.grid(True)
# plt.show()

# bslist[0].adduser(Region(coord=[1,2], corridor=corridors[0]))
# print(bslist[0].userassociated)
# for _ in combined_users:
#     if _.__class__.__name__ != "GroundUser":
#         print(_.__class__.__name__)