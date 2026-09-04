from typing import TYPE_CHECKING
import numpy as np

GRADIENT_ASCENT = {
    "learningrate":0.005,
    "k":0.999,
    "threshold":1e-8,
    "barrier_strength":3,
    "max_iterations":500
}

if TYPE_CHECKING:
    from classes.bs import BaseStation
    from classes.network import Model
    from func.model import UMacro

# def delf(bs:"BaseStation", smallscalefading:float, user) -> float:
#     elevation = bs.elevation_angle(bs.location, user.coord, bs.height, user.height)
#     vgain = bs.vertical_gain(elevation, bs.theta)
#     ans = bs.transmissionpower * np.sqrt(-(vgain * (bs.vertical_beamwidth ** 2))/12) * smallscalefading
#     return ans

# def delg(bs:"BaseStation", bslist:list["BaseStation"], smallscalefading:float, user):
#     totalsum = 0
#     for otherbs in bslist:
#         if otherbs.ID != bs.ID:
#             elevation = otherbs.elevation_angle(otherbs.location, user.coord, otherbs.height, user.height)
#             vgain = otherbs.vertical_gain(elevation, otherbs.theta)
#             ans = (24 / (otherbs.vertical_beamwidth ** 2)) * otherbs.transmissionpower * np.sqrt(-(vgain * (otherbs.vertical_beamwidth ** 2))/12)
#             ans = ans * smallscalefading
#             totalsum = totalsum + ans
#     return totalsum

# def gradientascent(bs:"BaseStation",
#                    model:"UMacro",
#                    network:"Model",
#                    learningrate:float = GRADIENT_ASCENT["learningrate"], 
#                    threshold:float = GRADIENT_ASCENT["threshold"]) -> None:
#     """ Assuming that the association of user doesnot change with change in tilt """
#     """ We are optimizing the theta for individual bs for users associated with it """
#     while (True):
#         old_theta = bs.theta
#         guesum, uavsum = 0, 0
#         for user in bs.userassociated:
#             elevation = bs.elevation_angle(bs_coord=bs.location,user_coord=user.coord,height_bs=bs.height,height_user=user.height)
#             verticalgain = bs.vertical_gain(elevation_angle=elevation,vertical_tilt=bs.theta)
#             azimuth = bs.azimuth_angle(bs_coord=bs.location,user_coord=user.coord,azimuth_tilt=bs.phi)
#             horizontalgain = bs.horizontal_gain(azimuth_angle=azimuth,azimuth_tilt=bs.phi)
#             antennagain = bs.antenna_gain(vertical_gain=verticalgain, horizontal_gain=horizontalgain)
#             distance = model.euclidean_distance(user=user, basestation=bs)
#             shadow_fading = model.shadowfading(user=user)
#             loss = model.pathloss(distance=distance, freq=bs.frequency, bs=bs, user=user)
#             large_fading = model.largescalegain(pathloss=loss, shadowfading=shadow_fading, antenna_gain=antennagain)
#             small_fading = model.smallscalefading(user=user)
#             del_f = delf(user=user, bs=bs, smallscalefading=small_fading)
#             del_g = delg(bs=bs, bslist=model.basestations, user=user, smallscalefading=small_fading)
#             numerator = bs.transmissionpower * large_fading * ((small_fading) ** 2)
#             model.SINR(servingbs=bs, user=user)
#             del_sinr = ((del_f) - (user.SINR * del_g))/(numerator/user.SINR)
#             sinr_linear = 10 ** (user.SINR/10)
#             if user.__class__.__name__ == "GroundUser":
#                 denominator = np.log1p(sinr_linear) * (1 + sinr_linear)
#                 guesum += ((1 / denominator) * del_sinr)
#             else:
#                 denominator = (np.log1p(sinr_linear) * (np.log(2) * -network.minimumspectralcorridor(bs, user))) * (1 + sinr_linear)
#                 uavsum += ((1 / denominator) * del_sinr)
#         uavsum = GRADIENT_ASCENT["barrier_strength"] * uavsum
#         del_obj = guesum + uavsum
#         new_theta = old_theta + learningrate * del_obj
#         learningrate = learningrate * GRADIENT_ASCENT["k"]
#         bs.theta = new_theta
#         print("gue sum is ", guesum)
#         print("uav sum is ", uavsum)
#         print("del_obj is ", del_obj)
#         print("new theta is ",new_theta)
#         print("old theta is ",old_theta)
#         print("diff is ", new_theta - old_theta)
#         if np.linalg.norm(new_theta - old_theta) < threshold:
#             print("Completed for basestation ", bs.ID)
#             return

def delsinr(bs:"BaseStation", user, sinr_linear:float) -> float:
    elevation = bs.elevation_angle(bs_coord=bs.location, user_coord=user.coord, height_bs=bs.height, height_user=user.height)
    diff = elevation - bs.theta
    theta_3db = bs.vertical_beamwidth
    slav = bs.attenuation

    attenuation = 12.0 * (diff/theta_3db) ** 2

    if attenuation >= slav:
        return 0.0

    d_gain = (24.0 * diff)/(theta_3db ** 2)
    dgamma = sinr_linear * (np.log(10.0)/10.0) * d_gain

    return dgamma

def gradientascent(
    bs: "BaseStation",
    model: "UMacro",
    network: "Model",
    learningrate: float = GRADIENT_ASCENT["learningrate"],
    threshold: float = GRADIENT_ASCENT["threshold"],
    max_iters: int = GRADIENT_ASCENT["max_iterations"],
) -> None:
    """Optimizes vertical tilt (theta) using bounded 3GPP gradient ascent."""
    iteration = 0

    while iteration < max_iters:
        old_theta = bs.theta
        guesum, uavsum = 0.0, 0.0

        for user in bs.userassociated:
            # Refresh user SINR at current tilt
            sinr_linear = max(10.0 ** (user.SINR / 10.0), 1e-6)

            # Calculate exact analytical derivative
            del_sinr = delsinr(
                bs=bs, user=user, sinr_linear=sinr_linear
            )

            if user.__class__.__name__ == "GroundUser":
                # Ground User Term: 1 / (ln(1 + gamma) * (1 + gamma))
                denom_g = np.log1p(sinr_linear) * (1.0 + sinr_linear)
                guesum += del_sinr / denom_g
            else:
                # UAV Barrier Term: 1 / (ln(2) * (log2(1 + gamma) - tau_u) * (1 + gamma))
                tau_u = network.minimumspectralcorridor(bs, user)
                barrier_margin = np.maximum(
                    np.log2(1.0 + sinr_linear) - tau_u, 1e-4
                )

                denom_uav = (
                    np.log(2.0) * barrier_margin * (1.0 + sinr_linear)
                )
                uavsum += del_sinr / denom_uav

        # Apply barrier weight (kappa)
        uavsum *= GRADIENT_ASCENT["barrier_strength"]

        # Clip total gradient to [-1.0, 1.0] to prevent numeric explosion
        del_obj = np.clip(guesum + uavsum, np.deg2rad(-1.0), np.deg2rad(1.0))

        # Gradient Ascent parameter update
        new_theta = old_theta + learningrate * del_obj
        learningrate *= GRADIENT_ASCENT["k"]

        # 3GPP Projection: Constrain tilt to standard physical range [0°, 15°]
        bs.theta = float(np.clip(new_theta, np.deg2rad(0.0), np.deg2rad(15.0)))
        theta_deg = np.rad2deg(bs.theta)

        print(
            f"Iter {iteration} | GUE: {guesum:.4e} | UAV: {uavsum:.4e} | "
            f"Grad: {del_obj:.4e} | Theta: {theta_deg:.4f}°"
        )

        # Convergence Check
        if abs(bs.theta - old_theta) < threshold:
            print(
                f"Completed for BaseStation {bs.ID} at tilt {bs.theta:.4f}°"
            )
            return

        iteration += 1