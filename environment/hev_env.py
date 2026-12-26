
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from simulation.core import load_cycle, simulate
from models.battery import BatteryModel
from models.engine import EngineModel
from models.motor import MotorModel
from simulation.power_allocation import allocate_power


class HEVEnv(gym.Env):
    """Simplified HEV energy-management environment for SAC."""

    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()

        self.t, self.v = load_cycle("data/wltc_class3b.csv")
        self.reference, _ = simulate(self.t, self.v)
        self.demand = self.reference["wheel_demand_kw"].to_numpy(dtype=float)
        self.speed = self.v / 3.6

        # Action maps [-1, 1] to requested engine power [0, 60] kW.
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )

        self.observation_space = spaces.Box(
            low=np.array([-2.0, 0.0, 0.4, -2.0, 0.0], dtype=np.float32),
            high=np.array([2.0, 1.0, 0.8, 4.0, 1.0], dtype=np.float32),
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
                np.clip((self.b.temperature_c - 25.0) / 30.0, -2.0, 4.0),
                self.b.soh,
            ],
            dtype=np.float32,
        )

    def step(self, action):
        # Guard against calls after the episode has finished.
        if self.i >= len(self.t):
            raise RuntimeError("Episode ended. Call reset() before step().")

        i = self.i
        dt = (
            self.t[i + 1] - self.t[i]
            if i < len(self.t) - 1
            else self.t[i] - self.t[i - 1]
        )
        demand = float(self.demand[i])

        action_value = float(np.asarray(action).reshape(-1)[0])
        action_value = float(np.clip(action_value, -1.0, 1.0))
        engine_request = (action_value + 1.0) * 30.0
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

        # Fuel input energy accumulated over this time interval.
        fuel_input_kw = self.e.fuel_power_kw(engine_kw)
        fuel_step_kwh = fuel_input_kw * dt / 3600.0
        self.fuel_energy_kwh += fuel_step_kwh
        self.unmet_energy_kwh += unmet_propulsion_kw * dt / 3600.0

        soc = battery_state["soc"]
        temperature = battery_state["temperature_c"]
        soh = battery_state["soh"]


        # Reward components use energy-based quantities.
        fuel_step_kwh = fuel_input_kw * dt / 3600.0

        # Encourage SOC to remain close to its initial value.
        soc_tracking_penalty = (
            20.0
            * abs(soc - self.initial_soc)
            * dt / 3600.0
        )

        # Penalise excessive battery temperature.
        thermal_penalty = (
            0.001
            * max(0.0, temperature - 35.0)
            * dt / 3600.0
        )

        # Penalise only degradation during this timestep.
        degradation_step = max(
            0.0, previous_soh - soh
        )

        degradation_penalty = (
            1000.0 * degradation_step
        )

        # Penalise unmet propulsion energy.
        unmet_penalty = (
            100.0 * unmet_propulsion_kw * dt / 3600.0
        )

        reward = -(
            fuel_step_kwh
            + soc_tracking_penalty
            + thermal_penalty
            + degradation_penalty
            + unmet_penalty
        )



        

        self.i += 1

        terminated = self.i >= len(self.t)
        truncated = False

        # Encourage charge-sustaining operation at the end
        # of the complete driving cycle.
        if terminated:
            terminal_soc_penalty = (
                100.0 * abs(soc - self.initial_soc)
            )
            reward -= terminal_soc_penalty
        if terminated:
            observation = np.array(
                [
                    0.0,
                    0.0,
                    self.b.soc,
                    np.clip((temperature - 25.0) / 30.0, -2.0, 4.0),
                    soh,
                ],
                dtype=np.float32,
            )
        else:
            observation = self._observation()

        info = {
            "soc": soc,
            "temperature_c": temperature,
            "soh_proxy": soh,
            "fuel_energy_kwh": self.fuel_energy_kwh,
            "friction_brake_kw": friction_brake_kw,
            "unmet_propulsion_kw": unmet_propulsion_kw,
            "unmet_energy_kwh": self.unmet_energy_kwh,
            "battery_power_kw": battery_kw,
            "engine_power_kw": engine_kw,
            "motor_power_kw": motor_kw,
            "reward": float(reward),
        }

        return observation, float(reward), terminated, truncated, info
