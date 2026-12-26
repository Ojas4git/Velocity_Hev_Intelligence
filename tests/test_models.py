from models.battery import BatteryModel
from models.motor import MotorModel
from models.engine import EngineModel
def test_motor_power_and_regen():
    m=MotorModel(); assert abs(m.battery_power_kw(9)-10)<1e-9; assert abs(m.battery_power_kw(-10)+7)<1e-9
    assert m.enforce_limits(-30)==-25
def test_battery_soc_temp_directions():
    b=BatteryModel(); s=b.soc; b.update(10,10); assert b.soc<s and b.temperature_c>25
    s=b.soc; b.update(-5,10); assert b.soc>s
def test_engine_minimum():
    e=EngineModel(); assert e.enforce_limits(5)==0 and e.enforce_limits(15)==15
