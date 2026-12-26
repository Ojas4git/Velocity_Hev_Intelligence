class EngineModel:
    def __init__(self, max_power_kw=60., min_power_kw=10., efficiency=.32):
        self.max_power_kw, self.min_power_kw, self.efficiency = max_power_kw, min_power_kw, efficiency
    def enforce_limits(self, request):
        p = max(0., min(float(request), self.max_power_kw))
        return 0. if 0 < p < self.min_power_kw else p
    def fuel_power_kw(self, mechanical_kw):
        p = self.enforce_limits(mechanical_kw)
        return p/self.efficiency if p > 0 else 0.
