from models.battery import BatteryModel
b=BatteryModel()
print("Initial SOC:",b.soc)
for name,p in [("10 kW discharge",10.),("5 kW regenerative charge",-5.)]:
    s=b.update(p,10.)
    print(f"{name}: current={s['current_a']:.2f} A, loss={s['loss_kw']:.4f} kW, "
          f"SOC={s['soc']:.4%}, temp={s['temperature_c']:.3f} C, SOH proxy={s['soh']:.8f}")
