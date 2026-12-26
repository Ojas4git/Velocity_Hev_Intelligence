# VELOCITY | HEV Intelligence Platform



**An Integrated Hybrid Electric Vehicle Simulation, Energy Management and Reinforcement Learning Platform**



[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)

[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)](https://streamlit.io/)

[![Reinforcement Learning](https://img.shields.io/badge/RL-Soft%20Actor--Critic-purple)](https://stable-baselines3.readthedocs.io/)

[![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)]()



**Live Application:** https://velocityhevintelligence-gh4gkqzwg8xcwvqc8gsuvg.streamlit.app/



**GitHub Repository:** https://github.com/Ojas4git/Velocity_Hev_Intelligence



## Live Dashboard Preview



The VELOCITY platform provides an interactive interface for configuring HEV simulations and analysing energy management strategies.



![VELOCITY Dashboard Overview](assets/dashboard_overview.png)



[Launch Live Dashboard](https://velocityhevintelligence-gh4gkqzwg8xcwvqc8gsuvg.streamlit.app/)



---



## 1. Project Overview



VELOCITY is an integrated Hybrid Electric Vehicle (HEV) energy management and simulation platform developed to investigate intelligent power allocation between an internal combustion engine, electric motor and battery system.



The project combines:



* Vehicle longitudinal dynamics.
* Engine and electric motor modelling.
* Battery electrical and thermal modelling.
* Rule-based energy management.
* Soft Actor-Critic (SAC) reinforcement learning.
* SOC-feedback and residual reinforcement learning strategies.
* Controller benchmarking and performance evaluation.
* An interactive Streamlit dashboard.



The platform provides a simulation environment to investigate how different energy management strategies affect fuel-energy consumption, battery State of Charge (SOC), regenerative braking, battery losses and thermal behaviour.



## 2. Research Objectives



The primary objectives are:



1. Develop an integrated HEV powertrain simulation.

2. Implement a conventional rule-based energy management strategy.

3. Develop reinforcement-learning-based energy management controllers.

4. Investigate SOC-aware and residual RL control approaches.

5. Compare controller performance under common simulation conditions.

6. Evaluate battery SOC sustainability, fuel-energy estimates and thermal behaviour.

7. Provide an interactive dashboard for experimentation and visualization.



## 3. System Architecture



The project is organized into modular components.



| Module | Responsibility |

|---|---|

| `models/` | Vehicle, engine, motor and battery models |

| `environment/` | Gymnasium-based HEV RL environments |

| `controllers/` | Rule-based energy management |

| `training/` | SAC model training scripts |

| `simulation/` | Driving-cycle simulation and power allocation |

| `evaluation/` | Controller comparison and robustness analysis |

| `data/` | Driving-cycle datasets |

| `results/` | Trained models and experimental outputs |

| `dashboard/` | Interactive Streamlit application |

| `docs/` | Parameter documentation |



### System workflow



Driving Cycle Ã¢â€ â€™ Vehicle Dynamics Ã¢â€ â€™ Power Demand Ã¢â€ â€™ Energy Management Controller Ã¢â€ â€™ Engine/Motor/Battery Power Allocation Ã¢â€ â€™ Battery and Thermal Modelling Ã¢â€ â€™ Performance Evaluation.



## 4. HEV Modelling



The simulation includes the following subsystems:



### Vehicle Model



Models longitudinal vehicle behaviour and the power demand associated with driving conditions.



### Engine Model



Represents engine power constraints and simplified efficiency assumptions.



### Electric Motor Model



Models traction and regenerative braking power limits with separate motoring and regeneration efficiency assumptions.



### Battery Model



Includes:



* State of Charge (SOC).
* Electrical losses.
* Battery power constraints.
* Thermal behaviour.
* An illustrative State of Health (SOH) degradation proxy.



### Current Model Parameters



| Parameter | Default |

|---|---:|

| Vehicle mass | 1500 kg |

| Frontal area | 2.2 mÃ‚Â² |

| Drag coefficient | 0.29 |

| Rolling resistance coefficient | 0.012 |

| Engine maximum power | 60 kW |

| Engine minimum power | 10 kW |

| Engine efficiency | 32% |

| Motor traction limit | 40 kW |

| Motor regenerative limit | 25 kW |

| Motor traction efficiency | 90% |

| Regenerative efficiency | 70% |

| Battery voltage | 200 V |

| Battery capacity | 7.5 Ah |

| Battery resistance | 0.08 ÃŽÂ© |



**Important:** These values are modelling assumptions or simplified approximations, not a fully calibrated production-vehicle parameter set. The SOH model is an illustrative proxy, not a validated battery lifetime prediction.



See [`docs/PARAMETER_REGISTER.md`](docs/PARAMETER_REGISTER.md).



## 5. Energy Management Controllers



The final comparison evaluates four controllers.



### 1. Rule-Based EMS



A conventional rule-based energy management strategy used as a reference controller.



### 2. Original V3 SAC



A Soft Actor-Critic reinforcement learning controller trained for HEV energy management.



### 3. SOC Feedback K5



An SOC-feedback-based energy management strategy designed to regulate battery charge sustainability.



### 4. Residual SAC



A residual reinforcement learning approach investigated for improving energy management while accounting for SOC-related behaviour.



The purpose of this comparison is to evaluate different control strategies rather than assume that one controller is optimal across every performance metric.



## 6. Reinforcement Learning Methodology



The project uses Soft Actor-Critic (SAC), an off-policy, maximum-entropy reinforcement learning algorithm.



The learning environment is built around the Gymnasium interface and the Stable-Baselines3 framework.



The overall workflow includes:



1. Constructing the HEV simulation environment.

2. Defining observations and control actions.

3. Designing reward functions.

4. Training SAC agents.

5. Saving trained model checkpoints.

6. Evaluating trained policies under driving-cycle conditions.

7. Comparing performance with conventional and feedback-based controllers.



Relevant implementation files:



* `environment/`
* `training/train_sac_v3.py`
* `training/train_sac_residual.py`
* `evaluation/`



## 7. Experimental Results



The following results are from the final four-controller comparison, with an initial battery SOC of 70%.



### Controller Performance



| Controller | Fuel energy (kWh) | Equivalent fuel estimate (kWh) | Final SOC |

|---|---:|---:|---:|

| Rule-Based EMS | 8.216 | 9.291 | 53.95% |

| Original V3 SAC | 11.327 | 10.657 | 80.00% |

| SOC Feedback K5 | 9.041 | **8.797** | 73.65% |

| Residual SAC | 8.956 | 8.890 | 70.98% |



### Battery and Thermal Performance



| Controller | Regenerated battery energy (kWh) | Battery losses (kWh) | Peak temperature |

|---|---:|---:|---:|

| Rule-Based EMS | 0.567 | 0.0258 | 29.83Ã‚Â°C |

| Original V3 SAC | 0.064 | 0.0128 | 27.39Ã‚Â°C |

| SOC Feedback K5 | 0.567 | 0.0173 | 28.26Ã‚Â°C |

| Residual SAC | 0.567 | 0.0178 | 28.36Ã‚Â°C |



### Battery State-of-Charge Analysis



The SOC trajectory illustrates how each energy management strategy manages battery charge throughout the driving cycle.



![Battery SOC Analysis](assets/battery_soc_analysis.png)



### Battery Thermal Analysis



Battery temperature is monitored to compare the thermal behaviour of the different control strategies.



![Battery Temperature Analysis](assets/battery_temperature_analysis.png)



### Interpretation



The results reveal different trade-offs:



* SOC Feedback K5 produced the lowest equivalent fuel estimate in this comparison.
* Residual SAC maintained a final SOC closest to its initial value.
* Original V3 SAC achieved the lowest peak battery temperature but showed substantial SOC accumulation and a higher equivalent fuel estimate.
* The rule-based controller demonstrated higher raw fuel use than the feedback and residual controllers, while its final SOC was substantially lower.



Equivalent fuel estimates account for the battery SOC correction used by the simulation. They should not be interpreted as directly measured real-world fuel consumption.



These are individual simulation results, not statistical guarantees of controller superiority.



### Live Controller Comparison



The dashboard enables users to compare four energy management strategies under identical simulation conditions.



![Four Controller Comparison](assets/controller_comparison.png)



## 8. Interactive Dashboard



The project includes a Streamlit dashboard for interactive HEV simulation and controller comparison.



**Launch the dashboard:** https://velocityhevintelligence-gh4gkqzwg8xcwvqc8gsuvg.streamlit.app/



The dashboard supports:



* Driving-cycle selection.
* Initial battery SOC configuration.
* Controller comparison.
* Simulation execution.
* Performance metric visualization.
* Driving-cycle speed profile visualization.
* Comparison of energy management strategies.



## 9. Installation and Execution



### Prerequisites



* Python 3.10Ã¢â‚¬â€œ3.12 recommended.
* Git.
* pip.
* A Windows or Linux environment.



### Clone the Repository



```bash

git clone https://github.com/Ojas4git/Velocity_Hev_Intelligence.git

cd Velocity_Hev_Intelligence

```



### Create a Virtual Environment



Windows PowerShell:



```powershell

python -m venv .venv

.venv\\\\Scripts\\\\Activate.ps1

```



Ubuntu/Linux:



```bash

python3 -m venv .venv

source .venv/bin/activate

```



### Install Dependencies



```bash

pip install -r requirements.txt

```



### Launch the Dashboard



```bash

python -m streamlit run dashboard/app.py

```



The application will open in your browser.



### Run Simulation and Tests



```bash

python -m simulation.run_baseline

python -m simulation.run_battery_test

pytest -q

```



### Reinforcement Learning



```bash

pip install -r requirements-rl.txt

python -m training.train_sac

```



Additional training and evaluation scripts are available under `training/` and `evaluation/`.



## 10. Repository Structure



```text

Velocity_Hev_Intelligence/

Ã¢â€â€š

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ controllers/

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ dashboard/

Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ app.py

Ã¢â€â€š

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ data/

Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ development_cycle.csv

Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ ftp75.csv

Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ wltc_class3b.csv

Ã¢â€â€š

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ docs/

Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ PARAMETER_REGISTER.md

Ã¢â€â€š

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ environment/

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ evaluation/

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ models/

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ results/

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ simulation/

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ tests/

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ training/

Ã¢â€â€š

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ requirements.txt

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ requirements-rl.txt

Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ README.md

```



## 11. Scientific Limitations



This project is a research-oriented simulation prototype.



Important limitations include:



* Vehicle and powertrain parameters are assumed or simplified.
* Engine efficiency is represented using a constant approximation rather than a calibrated engine fuel map.
* Motor efficiency is simplified.
* Battery thermal parameters require calibration against measured data.
* The SOH calculation is an illustrative degradation proxy, not a validated battery lifetime model.
* Equivalent fuel estimates depend on the selected SOC correction method.
* The reported controller comparison represents a particular simulation experiment and does not establish statistically significant generalization.
* Driving-cycle provenance and dataset versions should be documented before claiming validation against official standardized test procedures.



The platform should not be interpreted as a validated production HEV controller.



## 12. Future Development



Potential future work includes:



* Calibration using documented vehicle and battery datasets.
* Improved engine and motor efficiency maps.
* More comprehensive battery electrothermal modelling.
* Multi-seed reinforcement learning evaluation.
* Driving-cycle generalization and robustness analysis.
* Constraint-aware energy management.
* Improved battery degradation modelling.
* Hardware-in-the-loop experimentation.
* Real-time controller deployment.



## 13. Technologies Used



* Python
* NumPy
* Pandas
* Matplotlib
* Gymnasium
* Stable-Baselines3
* PyTorch
* Streamlit
* Git and GitHub



---



**VELOCITY | HEV Intelligence Platform**



An integrated research platform exploring conventional and reinforcement-learning-based energy management for Hybrid Electric Vehicles.



