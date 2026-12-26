# HEV Energy Management — Integrated Simulation Project

This is an integrated starter implementation for a hybrid-electric-vehicle energy-management research project. It includes vehicle dynamics, a rule-based baseline, battery electrical/thermal behaviour, an explicitly uncalibrated SOH proxy, a Gymnasium environment and SAC training/evaluation entry points.

**Scientific limitations:** parameters are assumptions, the included cycle is synthetic and is not WLTC, engine/motor efficiencies are simplified, and SOH is a proxy rather than a validated lifetime prediction. Do not claim real-world gains until validated.

## Setup
Python 3.10–3.12 recommended:
```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# Ubuntu: source .venv/bin/activate
pip install -r requirements.txt
python -m simulation.run_baseline
python -m simulation.run_battery_test
pytest -q
```
For RL:
```bash
pip install -r requirements-rl.txt
python -m training.train_sac
python -m evaluation.evaluate_controllers
```
Run commands from this folder. Outputs are written to `results/`.

Before research claims: replace the synthetic cycle with a documented official WLTC file, source/calibrate parameters, verify constraints and energy accounting, and compare controllers on identical conditions with multiple seeds.
