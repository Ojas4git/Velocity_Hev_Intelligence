
class RuleBasedEMS:

    def __init__(
        self,
        low_soc=0.50,
        max_engine_power_kw=60.0,
        min_engine_power_kw=10.0,
        max_motor_power_kw=40.0,
    ):
        self.low_soc = low_soc
        self.max_engine_power_kw = max_engine_power_kw
        self.min_engine_power_kw = min_engine_power_kw
        self.max_motor_power_kw = max_motor_power_kw

    def calculate_power_split(self, demand_kw, soc):

        d = float(demand_kw)

        # Braking: engine off, regenerative braking where possible.
        if d <= 0:
            return 0.0, max(-25.0, d)

        # Low SOC: prioritise engine propulsion and protect the battery.
        if soc <= self.low_soc:
            engine_kw = min(
                max(d, self.min_engine_power_kw),
                self.max_engine_power_kw,
            )
            motor_kw = d - engine_kw
            return engine_kw, motor_kw

        # Normal SOC: use motor for low-demand operation.
        if d < self.min_engine_power_kw:
            return 0.0, min(d, self.max_motor_power_kw)

        # Normal hybrid operation.
        engine_kw = min(
            0.70 * d,
            self.max_engine_power_kw,
        )

        motor_kw = min(
            d - engine_kw,
            self.max_motor_power_kw,
        )

        return engine_kw, motor_kw
