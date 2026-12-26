import numpy as np
class VehicleModel:
    def __init__(self, mass=1500., frontal_area=2.2, drag_coefficient=.29,
                 rolling_resistance=.012, air_density=1.225, gravity=9.81):
        self.mass, self.frontal_area, self.drag_coefficient = mass, frontal_area, drag_coefficient
        self.rolling_resistance, self.air_density, self.gravity = rolling_resistance, air_density, gravity
    def calculate_acceleration(self, speed, time):
        return np.gradient(np.asarray(speed, float), np.asarray(time, float))
    def calculate_forces(self, speed, acceleration):
        speed, acceleration = np.asarray(speed, float), np.asarray(acceleration, float)
        fa = self.mass * acceleration
        fr = np.full_like(speed, self.mass*self.gravity*self.rolling_resistance)
        fd = .5*self.air_density*self.drag_coefficient*self.frontal_area*speed**2
        return fa, fr, fd, fa+fr+fd
    def wheel_power_kw(self, speed, force):
        return np.asarray(speed)*np.asarray(force)/1000.
