

class BatteryModel:
    """Simplified battery model with time-step-aware energy limits.

    Positive battery power means discharge.
    Negative battery power means charging.

    The SOH calculation is illustrative, not a validated lifetime model.
    """

    def __init__(
        self,
        nominal_voltage=200.0,
        capacity_ah=7.5,
        internal_resistance=0.08,
        initial_soc=0.70,
        min_soc=0.40,
        max_soc=0.80,
        initial_temp_c=25.0,
        ambient_temp_c=25.0,
        thermal_capacity_j_per_k=18000.0,
        thermal_resistance_k_per_w=0.8,
        initial_soh=1.0,
        max_discharge_power_kw=30.0,
        max_charge_power_kw=15.0,
    ):
        if nominal_voltage <= 0 or capacity_ah <= 0:
            raise ValueError("Voltage and capacity must be positive.")
        if internal_resistance < 0:
            raise ValueError("Internal resistance cannot be negative.")
        if not 0 <= min_soc < max_soc <= 1:
            raise ValueError("Require 0 <= min_soc < max_soc <= 1.")
        if not min_soc <= initial_soc <= max_soc:
            raise ValueError("Initial SOC must be within SOC limits.")
        if thermal_capacity_j_per_k <= 0 or thermal_resistance_k_per_w <= 0:
            raise ValueError("Thermal parameters must be positive.")
        if max_discharge_power_kw <= 0 or max_charge_power_kw <= 0:
            raise ValueError("Power limits must be positive.")

        self.voltage = float(nominal_voltage)
        self.capacity_ah = float(capacity_ah)
        self.resistance = float(internal_resistance)
        self.soc = float(initial_soc)
        self.min_soc, self.max_soc = float(min_soc), float(max_soc)
        self.temperature_c = float(initial_temp_c)
        self.ambient_temp_c = float(ambient_temp_c)
        self.cth = float(thermal_capacity_j_per_k)
        self.rth = float(thermal_resistance_k_per_w)
        self.soh = float(initial_soh)
        self.throughput_kwh = 0.0
        self.max_discharge_power_kw = float(max_discharge_power_kw)
        self.max_charge_power_kw = float(max_charge_power_kw)

    @property
    def nominal_energy_kwh(self):
        return self.voltage * self.capacity_ah / 1000.0

    def calculate_current(self, p_kw):
        return float(p_kw) * 1000.0 / self.voltage

    def calculate_loss(self, p_kw):
        current = self.calculate_current(p_kw)
        return current * current * self.resistance / 1000.0

    def limit_power(self, requested_kw, dt_s):
        """Limit terminal power so SOC remains within bounds after dt_s."""

        if dt_s <= 0:
            raise ValueError("dt_s must be positive.")

        p = float(requested_kw)
        p = min(p, self.max_discharge_power_kw)
        p = max(p, -self.max_charge_power_kw)

        energy = self.nominal_energy_kwh

        # Available battery energy during this time step.
        discharge_room_kwh = max(
            0.0, (self.soc - self.min_soc) * energy
        )
        charge_room_kwh = max(
            0.0, (self.max_soc - self.soc) * energy
        )

        # Battery energy rate is terminal power plus internal losses.
        # SOC change = -(terminal power + loss) * dt / energy.
        def energy_rate(power_kw):
            return power_kw + self.calculate_loss(power_kw)

        if p > 0.0:
            max_allowed_rate = discharge_room_kwh * 3600.0 / dt_s

            if energy_rate(p) > max_allowed_rate:
                # Bisection finds the largest feasible discharge power.
                low, high = 0.0, p

                for _ in range(60):
                    mid = (low + high) / 2.0

                    if energy_rate(mid) <= max_allowed_rate:
                        low = mid
                    else:
                        high = mid

                p = low

        elif p < 0.0:
            max_allowed_charge_rate = charge_room_kwh * 3600.0 / dt_s

            if -energy_rate(p) > max_allowed_charge_rate:
                # Bisection finds the least restrictive feasible charge power.
                low, high = p, 0.0

                for _ in range(60):
                    mid = (low + high) / 2.0

                    if -energy_rate(mid) <= max_allowed_charge_rate:
                        high = mid
                    else:
                        low = mid

                p = high

        return p

    def update(self, p_kw, dt_s):
        if dt_s <= 0:
            raise ValueError("dt_s must be positive.")

        requested_kw = float(p_kw)
        applied_kw = self.limit_power(requested_kw, dt_s)

        current = self.calculate_current(applied_kw)
        loss_kw = self.calculate_loss(applied_kw)

        energy_kwh = self.nominal_energy_kwh

        self.soc -= (
            (applied_kw + loss_kw) * dt_s
            / 3600.0 / energy_kwh
        )

        # Clamp only against tiny floating-point boundary errors.
        self.soc = max(self.min_soc, min(self.soc, self.max_soc))

        heat_w = loss_kw * 1000.0
        cooling_w = (
            self.temperature_c - self.ambient_temp_c
        ) / self.rth

        self.temperature_c += (
            (heat_w - cooling_w) * dt_s / self.cth
        )

        throughput = abs(applied_kw) * dt_s / 3600.0
        self.throughput_kwh += throughput

        # Illustrative coefficient only; requires calibration.
        temp_factor = max(
            0.5,
            1.0 + max(0.0, self.temperature_c - 25.0) / 25.0
        )

        self.soh = max(
            0.0,
            self.soh - 1e-7 * throughput * temp_factor
        )

        return {
            "soc": self.soc,
            "temperature_c": self.temperature_c,
            "soh": self.soh,
            "current_a": current,
            "loss_kw": loss_kw,
            "throughput_kwh": self.throughput_kwh,
            "requested_power_kw": requested_kw,
            "applied_power_kw": applied_kw,
            "power_limited_kw": requested_kw - applied_kw,
        }

    def update_soc(self, p_kw, dt, loss_kw=None):
        state = self.update(p_kw, dt)
        return state["soc"]

    def get_state(self):
        return {
            "soc": self.soc,
            "temperature_c": self.temperature_c,
            "soh": self.soh,
        }
