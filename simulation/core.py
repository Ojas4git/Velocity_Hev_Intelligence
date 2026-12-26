
import os

import numpy as np
import pandas as pd

from models.vehicle import VehicleModel
from models.engine import EngineModel
from models.motor import MotorModel
from models.battery import BatteryModel
from controllers.rule_based_ems import RuleBasedEMS
from simulation.power_allocation import allocate_power


def load_cycle(path="data/wltc_class3b.csv"):
    """Load a driving cycle from CSV. Never generate fallback data."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Driving cycle not found: {path}. "
            "Please check the dataset location."
        )

    data = pd.read_csv(path)

    if not {"time_s", "speed_kmh"}.issubset(data.columns):
        raise ValueError("CSV must contain time_s and speed_kmh columns.")

    t = data["time_s"].to_numpy(dtype=float)
    v = data["speed_kmh"].to_numpy(dtype=float)

    if len(t) < 3:
        raise ValueError("Driving cycle must contain at least 3 samples.")

    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(v)):
        raise ValueError("Driving cycle contains non-finite values.")

    if np.any(np.diff(t) <= 0):
        raise ValueError("Time values must be strictly increasing.")

    if np.any(v < 0):
        raise ValueError("Vehicle speed cannot be negative.")

    return t, v


def simulate(t, v, mode="rule", engine_policy=None, initial_soc=0.70):
    """
    Simulate the HEV over a prescribed speed-versus-time cycle.

    mode="rule" uses the rule-based controller.
    Other modes use engine_policy(obs), which must return an engine
    mechanical-power request in kW.

    Positive wheel demand means propulsion.
    Negative wheel demand means braking.
    """
    t = np.asarray(t, dtype=float)
    v = np.asarray(v, dtype=float)

    if t.ndim != 1 or v.ndim != 1 or len(t) != len(v):
        raise ValueError("t and v must be one-dimensional arrays of equal length.")

    if len(t) < 3:
        raise ValueError("Simulation requires at least 3 samples.")

    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(v)):
        raise ValueError("Time and speed must contain finite values.")

    if np.any(np.diff(t) <= 0):
        raise ValueError("Time values must be strictly increasing.")

    if np.any(v < 0):
        raise ValueError("Vehicle speed cannot be negative.")

    if not 0.0 <= initial_soc <= 1.0:
        raise ValueError("initial_soc must be between 0 and 1.")

    if mode != "rule" and engine_policy is None:
        raise ValueError("engine_policy is required when mode is not 'rule'.")

    speed = v / 3.6  # km/h -> m/s

    car = VehicleModel()
    eng = EngineModel()
    mot = MotorModel()
    bat = BatteryModel(initial_soc=initial_soc)
    ems = RuleBasedEMS()

    acceleration = car.calculate_acceleration(speed, t)
    _, _, _, force = car.calculate_forces(speed, acceleration)
    wheel_power = car.wheel_power_kw(speed, force)

    rows = []

    for i, demand in enumerate(wheel_power):
        d = float(demand)

        if i < len(t) - 1:
            dt = t[i + 1] - t[i]
        else:
            dt = t[i] - t[i - 1]

        if mode == "rule":
            engine_request, _ = ems.calculate_power_split(d, bat.soc)
        else:
            obs = np.array(
                [
                np.clip(d / 60.0, -2.0, 2.0),
                np.clip(speed[i] / (140.0 / 3.6), 0.0, 1.0),
                bat.soc,
                np.clip((bat.temperature_c - 25.0) / 30.0, -2.0, 4.0),
                bat.soh,
                ],
                dtype=np.float32,
            )
            engine_request = float(engine_policy(obs))

        if not np.isfinite(engine_request):
            raise ValueError("Controller returned a non-finite engine request.")

        allocation = allocate_power(
            demand_kw=d,
            engine_request_kw=engine_request,
            engine=eng,
            motor=mot,
            battery=bat,
            dt_s=dt,
        )
        engine_kw = allocation["engine_kw"]
        motor_kw = allocation["motor_kw"]
        friction_brake_kw = allocation["friction_brake_kw"]
        unmet_propulsion_kw = allocation["unmet_propulsion_kw"]
        power_error = allocation["power_error_kw"]

        
        # Convert motor mechanical power to battery-side electrical power.
        battery_kw = mot.battery_power_kw(motor_kw)

        # Update battery state, temperature and illustrative SOH proxy.
        battery_state = bat.update(battery_kw, dt)

        # Fuel input is calculated from actual engine mechanical output.
        fuel_input_kw = eng.fuel_power_kw(engine_kw)

        rows.append(
            {
                "time_s": t[i],
                "speed_kmh": v[i],
                "wheel_demand_kw": d,
                "engine_kw": engine_kw,
                "motor_kw": motor_kw,
                "battery_kw": battery_kw,
                "fuel_input_kw": fuel_input_kw,
                "battery_loss_kw": battery_state["loss_kw"],
                "soc": battery_state["soc"],
                "temperature_c": battery_state["temperature_c"],
                "soh_proxy": battery_state["soh"],
                "friction_brake_kw": friction_brake_kw,
                "unmet_propulsion_kw": unmet_propulsion_kw,
                "power_balance_error_kw": power_error,
            }
        )

    df = pd.DataFrame(rows)

    # Integrate power in kW over time in seconds to obtain kWh.
    # Use the actual sample times, including irregular time intervals.
    def integrate_kwh(values):
        return float(np.trapezoid(np.asarray(values, dtype=float), t) / 3600.0)

    summary = {
        "duration_s": float(t[-1] - t[0]),
        "max_speed_kmh": float(np.max(v)),
        "max_wheel_kw": float(np.max(wheel_power)),
        "min_wheel_kw": float(np.min(wheel_power)),
        "initial_soc": float(initial_soc),
        "final_soc": float(df["soc"].iloc[-1]),
        "min_soc": float(df["soc"].min()),
        "max_soc": float(df["soc"].max()),
        "fuel_energy_kwh": integrate_kwh(df["fuel_input_kw"]),
        "battery_loss_kwh": integrate_kwh(df["battery_loss_kw"]),
        "max_temp_c": float(df["temperature_c"].max()),
        "final_soh_proxy": float(df["soh_proxy"].iloc[-1]),
        "max_abs_power_balance_error_kw": float(
            np.max(np.abs(df["power_balance_error_kw"]))
        ),
        "max_unmet_propulsion_kw": float(df["unmet_propulsion_kw"].max()),
        "max_friction_brake_kw": float(df["friction_brake_kw"].max()),
    }

    return df, summary
