
import math


def allocate_power(
    demand_kw,
    engine_request_kw,
    engine,
    motor,
    battery,
    dt_s,
):
    """
    Shared HEV power-allocation logic.

    Positive demand: propulsion.
    Negative demand: regenerative/friction braking.

    Battery feasibility accounts for the actual simulation time step.
    """

    d = float(demand_kw)
    request = float(engine_request_kw)

    if not math.isfinite(d) or not math.isfinite(request):
        raise ValueError("Demand and engine request must be finite.")

    if dt_s <= 0:
        raise ValueError("dt_s must be positive.")

    # CASE 1: Negative demand - braking
    if d < 0.0:
        engine_kw = 0.0

        requested_motor_kw = max(
            -motor.max_regen_power_kw, d
        )

        motor_kw = motor.feasible_mechanical_power_kw(
            requested_motor_kw, battery, dt_s
        )

        friction_brake_kw = max(
            0.0, abs(d) - abs(motor_kw)
        )

        unmet_propulsion_kw = 0.0

        power_error_kw = (
            d - engine_kw - motor_kw + friction_brake_kw
        )

    # CASE 2: Positive demand - propulsion
    else:
        engine_kw = engine.enforce_limits(request)

        requested_motor_kw = d - engine_kw

        motor_kw = motor.feasible_mechanical_power_kw(
            requested_motor_kw, battery, dt_s
        )

        # Handle surplus engine power by charging the battery.
        if requested_motor_kw < 0.0:
            engine_kw = engine.enforce_limits(d - motor_kw)

            requested_motor_kw = d - engine_kw

            motor_kw = motor.feasible_mechanical_power_kw(
                requested_motor_kw, battery, dt_s
            )

        unmet_propulsion_kw = max(
            0.0, d - engine_kw - motor_kw
        )

        # Fallback: increase engine output if battery assistance
        # cannot satisfy the requested propulsion demand.
        if unmet_propulsion_kw > 1e-9:
            required_engine_kw = min(
                engine.max_power_kw,
                max(engine.min_power_kw, d - motor_kw)
            )

            engine_kw = engine.enforce_limits(
                required_engine_kw
            )

            requested_motor_kw = d - engine_kw

            motor_kw = motor.feasible_mechanical_power_kw(
                requested_motor_kw, battery, dt_s
            )

            unmet_propulsion_kw = max(
                0.0, d - engine_kw - motor_kw
            )

        friction_brake_kw = 0.0
        power_error_kw = d - engine_kw - motor_kw

    return {
        "engine_kw": engine_kw,
        "motor_kw": motor_kw,
        "friction_brake_kw": friction_brake_kw,
        "unmet_propulsion_kw": unmet_propulsion_kw,
        "power_error_kw": power_error_kw,
    }
