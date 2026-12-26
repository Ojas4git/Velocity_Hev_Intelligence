import numpy as np
from simulation.core import simulate
def test_short_simulation():
    t=np.arange(11,dtype=float); v=np.array([0,5,10,15,20,20,15,10,5,2,0],float)
    df,s=simulate(t,v); assert len(df)==len(t); assert s["max_abs_power_balance_error_kw"]<1e-8
    assert df.soc.between(.4,.8).all()
