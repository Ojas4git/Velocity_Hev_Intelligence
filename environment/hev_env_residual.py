
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from simulation.core import load_cycle, simulate
from models.battery import BatteryModel
from models.engine import EngineModel
from models.motor import MotorModel
from simulation.power_allocation import allocate_power
from environment.action_mapping import map_relative_engine_request


class HEVResidualEnv(gym.Env):
    """
    Residual SAC energy-management environment.

    A conventional SOC-feedback controller provides the baseline action.
    SAC learns a bounded correction to improve the baseline strategy.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        target_soc=0.70,
        feedback_gain=5.0,
        residual_scale=0.20,
    ):
        super().__init__()

        self.target_soc = float(target_soc)
        self.feedback_gain = float(feedback_gain)
        self.residual_scale = float(residual_scale)

        if not 0.40 <= self.target_soc <= 0.80:
            raise ValueError("target_soc must be between 0.40 and 0.80.")

        if self.residual_scale <= 0:
            raise ValueError("residual_scale must be positive.")

        self.t, self.v = load_cycle("data/wltc_class3b.csv")
        self.reference, _ = simulate(self.t, self.v)

        self.demand = self.reference["wheel_demand_kw"].to_numpy(
            dtype=float
        )
        self.speed = self.v / 3.6

        # SAC learns a residual correction in [-1, 1].
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(
            low=np.array(
                [-2.0, 0.0, 0.4, -2.0, 0.0],
                dtype=np.float32,
            ),
            high=np.array(
                [2.0, 1.0, 0.8, 4.0, 1.0],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.i = 0

        self.b = BatteryModel()
        self.initial_soc = self.b.soc

        self.e = EngineModel()
        self.m = MotorModel()

        self.fuel_energy_kwh = 0.0
        self.unmet_energy_kwh = 0.0

        self.initial_soh = self.b.soh

        return self._observation(), {}

    def _observation(self):
        i = min(self.i, len(self.t) - 1)

        return np.array(
            [
                np.clip(self.demand[i] / 60.0, -2.0, 2.0),
                np.clip(self.speed[i] / (140.0 / 3.6), 0.0, 1.0),
                self.b.soc,
                np.clip(
                    (self.b.temperature_c - 25.0) / 30.0,
                    -2.0,
                    4.0,
                ),
                self.b.soh,
            ],
            dtype=np.float32,
        )

    def step(self, action):

        if self.i >= len(self.t):
            raise RuntimeError(
                "Episode ended. Call reset() before step()."
            )

        i = self.i

        dt = (
            self.t[i + 1] - self.t[i]
            if i < len(self.t) - 1
            else self.t[i] - self.t[i - 1]
        )

        demand = float(self.demand[i])

        # -------------------------------------------------
        # 1. Baseline SOC-feedback controller
        # -------------------------------------------------

        feedback_action = np.clip(
            self.feedback_gain
            * (self.b.soc - self.target_soc),
            -1.0,
            1.0,
        )

        # -------------------------------------------------
        # 2. SAC residual correction
        # -------------------------------------------------

        residual_action = float(
            np.asarray(action).reshape(-1)[0]
        )

        residual_action = float(
            np.clip(residual_action, -1.0, 1.0)
        )

        residual_correction = (
            self.residual_scale * residual_action
        )

        # Combined action supplied to the relative mapping.
        final_action = float(
            np.clip(
                feedback_action + residual_correction,
                -1.0,
                1.0,
            )
        )

        # -------------------------------------------------
        # 3. Convert combined action into engine request
        # -------------------------------------------------

        engine_request = map_relative_engine_request(
            action=np.array([final_action], dtype=np.float32),
            demand_kw=demand,
            battery=self.b,
            motor=self.m,
            dt_s=dt,
        )

        # -------------------------------------------------
        # 4. Allocate engine, motor and braking power
        # -------------------------------------------------

        allocation = allocate_power(
            demand_kw=demand,
            engine_request_kw=engine_request,
            engine=self.e,
            motor=self.m,
            battery=self.b,
            dt_s=dt,
        )

        engine_kw = allocation["engine_kw"]
        motor_kw = allocation["motor_kw"]

        friction_brake_kw = allocation["friction_brake_kw"]
        unmet_propulsion_kw = allocation["unmet_propulsion_kw"]

        battery_kw = self.m.battery_power_kw(motor_kw)

        previous_soh = self.b.soh

        battery_state = self.b.update(battery_kw, dt)

        # -------------------------------------------------
        # 5. Fuel and energy calculations
        # -------------------------------------------------

        fuel_input_kw = self.e.fuel_power_kw(engine_kw)

        fuel_step_kwh = fuel_input_kw * dt / 3600.0

        self.fuel_energy_kwh += fuel_step_kwh

        self.unmet_energy_kwh += (
            unmet_propulsion_kw * dt / 3600.0
        )

        soc = battery_state["soc"]
        temperature = battery_state["temperature_c"]
        soh = battery_state["soh"]

        # -------------------------------------------------
        # 6. Reward: retain the existing V3 formulation
        # -------------------------------------------------

        soc_tracking_penalty = (
            20.0
            * abs(soc - self.initial_soc)
            * dt / 3600.0
        )

        thermal_penalty = (
            0.001
            * max(0.0, temperature - 35.0)
            * dt / 3600.0
        )

        degradation_step = max(
            0.0,
            previous_soh - soh,
        )

        degradation_penalty = (
            1000.0 * degradation_step
        )

        unmet_penalty = (
            100.0
            * unmet_propulsion_kw
            * dt / 3600.0
        )

        reward = -(
            fuel_step_kwh
            + soc_tracking_penalty
            + thermal_penalty
            + degradation_penalty
            + unmet_penalty
        )

        # -------------------------------------------------
        # 7. Advance the driving cycle
        # -------------------------------------------------

        self.i += 1

        terminated = self.i >= len(self.t)
        truncated = False

        if terminated:

            terminal_soc_penalty = (
                100.0 * abs(soc - self.initial_soc)
            )

            reward -= terminal_soc_penalty

            observation = np.array(
                [
                    0.0,
                    0.0,
                    self.b.soc,
                    np.clip(
                        (temperature - 25.0) / 30.0,
                        -2.0,
                        4.0,
                    ),
                    soh,
                ],
                dtype=np.float32,
            )

        else:
            observation = self._observation()

        # -------------------------------------------------
        # 8. Diagnostic information
        # -------------------------------------------------

        if demand >= 0:
            power_balance_error = (
                demand - engine_kw - motor_kw
            )
        else:
            power_balance_error = (
                demand
                - engine_kw
                - motor_kw
                + friction_brake_kw
            )

        info = {
            "soc": soc,
            "temperature_c": temperature,
            "soh_proxy": soh,

            "fuel_energy_kwh": self.fuel_energy_kwh,

            "engine_power_kw": engine_kw,
            "motor_power_kw": motor_kw,
            "battery_power_kw": battery_kw,

            "friction_brake_kw": friction_brake_kw,
            "unmet_propulsion_kw": unmet_propulsion_kw,
            "unmet_energy_kwh": self.unmet_energy_kwh,

            "feedback_action": float(feedback_action),
            "residual_action": residual_action,
            "residual_correction": float(residual_correction),
            "final_action": final_action,
            "engine_request_kw": engine_request,

            "power_balance_error_kw": float(
                power_balance_error
            ),

            "reward": float(reward),
        }

        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info,
        )
