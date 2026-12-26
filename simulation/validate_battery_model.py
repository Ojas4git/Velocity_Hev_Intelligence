
from models.battery import BatteryModel


def print_state(label, battery, result):
    print(f"\n{label}")
    print("-" * 45)
    print(f"SOC:             {result['soc'] * 100:.4f}%")
    print(f"Temperature:     {result['temperature_c']:.4f} °C")
    print(f"Current:         {result['current_a']:.4f} A")
    print(f"Battery loss:    {result['loss_kw']:.6f} kW")
    print(f"Applied power:   {result['applied_power_kw']:.4f} kW")
    print(f"SOH:             {result['soh']:.8f}")


def main():
    print("BATTERY MODEL NUMERICAL VALIDATION")
    print("=" * 50)

    # Test 1: Discharging
    battery = BatteryModel()
    initial_soc = battery.soc
    initial_temp = battery.temperature_c

    result = battery.update(10.0, 10.0)

    assert result["soc"] < initial_soc
    assert result["temperature_c"] > initial_temp

    print_state("TEST 1: DISCHARGING AT 10 kW", battery, result)
    print("PASS: SOC decreased and temperature increased.")

    # Test 2: Charging
    battery = BatteryModel()
    initial_soc = battery.soc

    result = battery.update(-5.0, 10.0)

    assert result["soc"] > initial_soc

    print_state("TEST 2: CHARGING AT -5 kW", battery, result)
    print("PASS: SOC increased.")

    # Test 3: Maximum discharge power
    battery = BatteryModel()
    result = battery.update(50.0, 10.0)

    assert result["applied_power_kw"] <= 30.0 + 1e-9

    print_state("TEST 3: DISCHARGE POWER LIMIT", battery, result)
    print("PASS: Discharge power remained within 30 kW.")

    # Test 4: Maximum charge power
    battery = BatteryModel()
    result = battery.update(-25.0, 10.0)

    assert result["applied_power_kw"] >= -15.0 - 1e-9

    print_state("TEST 4: CHARGE POWER LIMIT", battery, result)
    print("PASS: Charge power remained within -15 kW.")

    # Test 5: SOC lower boundary
    battery = BatteryModel(initial_soc=0.41)
    result = battery.update(30.0, 3600.0)

    assert result["soc"] >= 0.40 - 1e-9

    print_state("TEST 5: MINIMUM SOC BOUNDARY", battery, result)
    print("PASS: SOC did not fall below 40%.")

    # Test 6: SOC upper boundary
    battery = BatteryModel(initial_soc=0.79)
    result = battery.update(-15.0, 3600.0)

    assert result["soc"] <= 0.80 + 1e-9

    print_state("TEST 6: MAXIMUM SOC BOUNDARY", battery, result)
    print("PASS: SOC did not exceed 80%.")

    print("\n" + "=" * 50)
    print("ALL BATTERY VALIDATION TESTS PASSED")


if __name__ == "__main__":
    main()
