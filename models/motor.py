
class MotorModel:
    def __init__(
        self,
        max_power_kw=40.0,
        max_regen_power_kw=25.0,
        efficiency=0.90,
        regen_efficiency=0.70,
    ):
        if not 0 < efficiency <= 1:
            raise ValueError("efficiency must be in (0, 1].")
        if not 0 < regen_efficiency <= 1:
            raise ValueError("regen_efficiency must be in (0, 1].")

        self.max_power_kw = float(max_power_kw)
        self.max_regen_power_kw = float(max_regen_power_kw)
        self.efficiency = float(efficiency)
        self.regen_efficiency = float(regen_efficiency)

    def enforce_limits(self, p):
        return max(
            -self.max_regen_power_kw,
            min(float(p), self.max_power_kw),
        )

    def battery_power_kw(self, p):
        p = self.enforce_limits(p)
        if p >= 0:
            return p / self.efficiency
        return p * self.regen_efficiency

    def mechanical_power_from_battery_kw(self, battery_kw):
        """Convert battery-side power to motor mechanical power."""
        battery_kw = float(battery_kw)
        if battery_kw >= 0:
            return battery_kw * self.efficiency
        return battery_kw / self.regen_efficiency

    def feasible_mechanical_power_kw(self, requested_motor_kw, battery, dt_s):
        """Limit motor power using motor and time-step-aware battery constraints."""

        motor_kw = self.enforce_limits(requested_motor_kw)

        battery_kw = self.battery_power_kw(motor_kw)

        feasible_battery_kw = battery.limit_power(
            battery_kw, dt_s
        )

        feasible_motor_kw = self.mechanical_power_from_battery_kw(
            feasible_battery_kw
        )

        return self.enforce_limits(feasible_motor_kw)
