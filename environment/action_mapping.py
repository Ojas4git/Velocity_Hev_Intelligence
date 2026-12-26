
import numpy as np


def map_relative_engine_request(
    action,
    demand_kw,
    battery,
    motor,
    dt_s,
):
    """
    Convert SAC action [-1, 1] into a demand-relative
    engine power request.

    Action interpretation:
        -1.0 : Maximum feasible engine surplus for charging
         0.0 : Engine follows wheel demand
        +1.0 : Request zero engine power

    Zero or negative wheel demand:
        Engine request is zero.

    Battery and motor feasibility are handled by the
    existing power allocation and motor models.
    """

    if dt_s <= 0:
        raise ValueError("dt_s must be positive.")

    action_value = float(
        np.asarray(action).reshape(-1)[0]
    )

    action_value = float(
        np.clip(action_value, -1.0, 1.0)
    )

    demand = float(demand_kw)

    if not np.isfinite(demand):
        raise ValueError("demand_kw must be finite.")

    # No engine operation during standstill or braking.
    if demand <= 1e-6:
        return 0.0

    # Charging mode: action from -1 to 0.
    if action_value <= 0.0:

        # Determine the battery's actual feasible
        # charging power for this SOC and timestep.
        feasible_charge_kw = abs(
            battery.limit_power(
                -battery.max_charge_power_kw,
                dt_s,
            )
        )

        # Convert battery-side charging power into
        # the corresponding motor mechanical power.
        maximum_surplus_kw = min(
            motor.max_regen_power_kw,
            feasible_charge_kw / motor.regen_efficiency,
        )

        engine_request_kw = (
            demand
            + (-action_value) * maximum_surplus_kw
        )

    # Battery-assistance mode: action from 0 to +1.
    else:

        engine_request_kw = (
            demand * (1.0 - action_value)
        )

    return float(engine_request_kw)
