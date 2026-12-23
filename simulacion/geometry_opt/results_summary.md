# Geometry optimization — results summary
_Generated 2026-12-21 12:11 by `geometry_opt/run_pipeline.py`._

## Configuration
- FS_torque = 1.2, FS_material = 1.2, FS_speed = 1.0; wall thickness t = 4.0 mm
- Catalog: `motors_MyActuator_Series_L_H_X.csv`, 32 motors (discontinued ones left out)
- Left/right motors: selected independently per joint
- Motor criteria: peak torque ≥ FS·|τ|max, nominal torque ≥ FS·τ_RMS, rated speed ≥ FS_speed·|ω|max
- Convergence: motors unchanged AND total mass change ≤ 1% (max 10 iterations)
- Link structure mass in the loop: True (hollow tubes, combined criterion); foot sphere infill 1.0
- Joint-limit stops carry their load: True; joint damping: thesis value (1.5 N·m·s/rad hip/knee, 0.05 ankle)
- Anisotropy factor on σ_yield: 1.0

| Material | σ_yield [MPa] | σ_adm [MPa] | E [GPa] | ρ [kg/m³] | Source |
|---|---|---|---|---|---|
| PLA | 51.0 | 42.5 | 2.3 | 1240.0 | Prusament PLA TDS 2021-10: printed horizontal, ISO 527-1 |
| PETG | 47.0 | 39.2 | 1.5 | 1270.0 | Prusament PETG TDS 2021-10: printed horizontal, ISO 527-1 |

## Initial parameters (thesis, stored in `thesis_params.py`)
| Joint / segment | Length front [cm] | Length back [cm] | Torque limit [N·m] |
|---|---|---|---|
| hip | 12.1 | 16.6 | ±80 |
| knee | 11.1 | 23.1 | ±80 |
| ankle | 15.3 | 14.8 | ±40 |

- Torso mass: 3.0 kg (only explicit mass in the thesis model; leg masses come from the capsule geometry at MuJoCo's default density, 1000 kg/m³).
- thesis <-> XML: all segment lengths, ROMs, torso mass and torque limits match
- Source: Nicolás' thesis (tesis nicolas.pdf): Table V p. 32, Sec. 3.2.1 pp. 31-32, Table II p. 11

## Overview

| Policy | Material | Converged | Iterations | Final mass [kg] | Motors [kg] | Structure [kg] | Motor models used |
|---|---|---|---|---|---|---|---|
| 100M @ 0.218 m/s (no-slip reference) | PLA | yes | 3 | 8.73 | 5.03 | 0.70 | X4-10-L 12.5:1, X4-36 36:1, X6-50-L 19,612:1, X8-32 9:1 |
| 100M @ 0.218 m/s (no-slip reference) | PETG | yes | 3 | 8.76 | 5.03 | 0.73 | X4-10-L 12.5:1, X4-36 36:1, X6-50-L 19,612:1, X8-32 9:1 |
| 100M @ 1.40 m/s (mocap-speed reference) | PLA | yes | 3 | 9.68 | 5.96 | 0.72 | X4-36 36:1, X6-50-L 19,612:1, X6-60 19,612:1, X8-32 9:1 |
| 100M @ 1.40 m/s (mocap-speed reference) | PETG | yes | 3 | 9.72 | 5.96 | 0.76 | X4-36 36:1, X6-50-L 19,612:1, X6-60 19,612:1, X8-32 9:1 |

## 100M @ 0.218 m/s (no-slip reference)
- Agent: `seneca_loco/artifacts/trained_agents/2026-09-27/07-12-14/PPOJax_saved.pkl`; reference: `trajectory_adapted.noslip_0218.npz`
- Recorded gait: 13 robots × 850 control steps (11050 states), forward speed 0.211 m/s, trained model mass 7.83 kg
- Inverse-dynamics validation on the trained model (iteration 0 vs forward simulation): max torque RMS error 0.000 N·m, peak ratio 1.000–1.000, base residual max 0.00% of weight, hinge-moment check 0.000 N·m

### PLA — converged in 3 iterations

**1. Convergence history** (mass of the model simulated at each iteration; |τ|max per joint in N·m; Δ = relative change of the next design's mass)

| Iter | Total [kg] | Motors [kg] | Structure [kg] | FR-h | FR-k | FR-a | FL-h | FL-k | FL-a | BR-h | BR-k | BR-a | BL-h | BL-k | BL-a | Motors changed | Δ mass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 7.83 | 0.00 | 4.83 | 9.1 | 27.7 | 12.6 | 10.6 | 22.8 | 12.9 | 7.1 | 15.0 | 8.4 | 6.3 | 18.7 | 8.5 | — | 10.6% |
| 1 | 8.67 | 5.00 | 0.67 | 8.0 | 30.4 | 11.4 | 10.8 | 25.7 | 11.9 | 9.9 | 17.2 | 7.6 | 8.1 | 20.6 | 7.6 | yes | 0.7% |
| 2 | 8.72 | 5.03 | 0.69 | 8.0 | 30.4 | 11.4 | 10.8 | 25.7 | 11.9 | 10.0 | 17.3 | 7.7 | 8.1 | 20.7 | 7.7 | no | 0.0% |

Final design: **8.73 kg** (torso 3.00, motors 5.03, PLA structure 0.70).

Consistency of the last iteration: unbalanced base force max 21.23% (mean 2.657%) of the robot weight; hinge-moment check 4.2e-14 N·m.

**2. Selected actuators**

| Joint | Torque max sim [N·m] | Torque RMS [N·m] | ω max [rpm] | Selected motor | Motor peak [N·m] | Motor nominal [N·m] | Motor speed [rpm] | Motor mass [kg] | Binding criterion | Damping part of τmax [N·m] | Base residual at τmax [% weight] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fr_hip | 8.01 | 3.54 | 59 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | speed | 6.0 | 3.0 |
| fr_knee | 30.44 | 7.85 | 125 | X6-50-L 19,612:1 | 45.0 | 20.0 | 176 | 0.780 | peak torque | 18.0 | 0.9 |
| fr_ankle | 11.41 | 2.90 | 176 | X8-32 9:1 | 32.0 | 8.0 | 277 | 0.550 | speed | 0.4 | 20.3 |
| fl_hip | 10.79 | 3.71 | 57 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | speed | 8.6 | 12.8 |
| fl_knee | 25.74 | 7.72 | 105 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | speed | 15.4 | 1.1 |
| fl_ankle | 11.89 | 2.92 | 227 | X8-32 9:1 | 32.0 | 8.0 | 277 | 0.550 | speed | 0.7 | 9.3 |
| br_hip | 9.96 | 3.09 | 35 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | RMS torque | 3.1 | 1.2 |
| br_knee | 17.29 | 7.06 | 67 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | RMS torque | 5.6 | 1.2 |
| br_ankle | 7.66 | 2.09 | 84 | X4-10-L 12.5:1 | 11.0 | 4.0 | 317 | 0.330 | peak torque | 0.2 | 1.1 |
| bl_hip | 8.14 | 2.59 | 34 | X4-10-L 12.5:1 | 11.0 | 4.0 | 317 | 0.330 | peak torque | 4.6 | 0.3 |
| bl_knee | 20.74 | 7.22 | 68 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | RMS torque | 7.9 | 1.0 |
| bl_ankle | 7.68 | 2.10 | 114 | X4-10-L 12.5:1 | 11.0 | 4.0 | 317 | 0.330 | peak torque | 0.1 | 1.0 |

_Base residual_: unbalanced base force of the inverse dynamics at the instant of the joint's peak (fixed-kinematics limitation, mainly in flight / single-support phases); > 5% marks a less reliable peak.

Total actuator mass: 5.03 kg.

### PETG — converged in 3 iterations

**1. Convergence history** (mass of the model simulated at each iteration; |τ|max per joint in N·m; Δ = relative change of the next design's mass)

| Iter | Total [kg] | Motors [kg] | Structure [kg] | FR-h | FR-k | FR-a | FL-h | FL-k | FL-a | BR-h | BR-k | BR-a | BL-h | BL-k | BL-a | Motors changed | Δ mass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 7.83 | 0.00 | 4.83 | 9.1 | 27.7 | 12.6 | 10.6 | 22.8 | 12.9 | 7.1 | 15.0 | 8.4 | 6.3 | 18.7 | 8.5 | — | 11.0% |
| 1 | 8.70 | 5.00 | 0.70 | 8.0 | 30.4 | 11.4 | 10.8 | 25.7 | 11.9 | 10.0 | 17.2 | 7.6 | 8.2 | 20.7 | 7.7 | yes | 0.7% |
| 2 | 8.76 | 5.03 | 0.73 | 8.0 | 30.5 | 11.5 | 10.8 | 25.8 | 11.9 | 10.0 | 17.3 | 7.7 | 8.2 | 20.8 | 7.7 | no | 0.0% |

Final design: **8.76 kg** (torso 3.00, motors 5.03, PETG structure 0.73).

Consistency of the last iteration: unbalanced base force max 20.97% (mean 2.606%) of the robot weight; hinge-moment check 4.0e-14 N·m.

**2. Selected actuators**

| Joint | Torque max sim [N·m] | Torque RMS [N·m] | ω max [rpm] | Selected motor | Motor peak [N·m] | Motor nominal [N·m] | Motor speed [rpm] | Motor mass [kg] | Binding criterion | Damping part of τmax [N·m] | Base residual at τmax [% weight] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fr_hip | 8.01 | 3.54 | 59 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | speed | 6.0 | 3.0 |
| fr_knee | 30.46 | 7.86 | 125 | X6-50-L 19,612:1 | 45.0 | 20.0 | 176 | 0.780 | peak torque | 18.0 | 0.9 |
| fr_ankle | 11.46 | 2.91 | 176 | X8-32 9:1 | 32.0 | 8.0 | 277 | 0.550 | speed | 0.4 | 20.0 |
| fl_hip | 10.80 | 3.71 | 57 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | speed | 8.6 | 12.5 |
| fl_knee | 25.77 | 7.73 | 105 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | speed | 15.4 | 1.1 |
| fl_ankle | 11.94 | 2.93 | 227 | X8-32 9:1 | 32.0 | 8.0 | 277 | 0.550 | speed | 0.7 | 8.9 |
| br_hip | 9.98 | 3.09 | 35 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | RMS torque | 3.1 | 1.2 |
| br_knee | 17.31 | 7.08 | 67 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | RMS torque | 5.6 | 1.2 |
| br_ankle | 7.69 | 2.09 | 84 | X4-10-L 12.5:1 | 11.0 | 4.0 | 317 | 0.330 | peak torque | 0.2 | 1.1 |
| bl_hip | 8.18 | 2.59 | 34 | X4-10-L 12.5:1 | 11.0 | 4.0 | 317 | 0.330 | peak torque | 4.6 | 0.3 |
| bl_knee | 20.77 | 7.24 | 68 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | RMS torque | 7.9 | 1.0 |
| bl_ankle | 7.72 | 2.11 | 114 | X4-10-L 12.5:1 | 11.0 | 4.0 | 317 | 0.330 | peak torque | 0.1 | 1.0 |

_Base residual_: unbalanced base force of the inverse dynamics at the instant of the joint's peak (fixed-kinematics limitation, mainly in flight / single-support phases); > 5% marks a less reliable peak.

Total actuator mass: 5.03 kg.

### 3. Structural sizing (hollow tubes, t = 4.0 mm)

**Axial criterion** σ = F/A ≤ σ_adm (loads of each material's converged design). `*` = the required area is below the smallest t = 4 mm tube: the minimum is a solid rod Ø8 mm.

| Link | L [mm] | F axial max [N] (PLA/PETG) | F resultant max [N] | A_min PLA [mm²] | D_ext,min PLA [mm] | A_min PETG [mm²] | D_ext,min PETG [mm] |
|---|---|---|---|---|---|---|---|
| fr_upper (hip→knee) | 121 | 112 / 112 | 148 / 149 | 2.63 | 8.0* | 2.86 | 8.0* |
| fr_lower (knee→ankle) | 111 | 118 / 118 | 173 / 174 | 2.78 | 8.0* | 3.03 | 8.0* |
| fr_foot (ankle→foot) | 153 | 240 / 240 | 246 / 247 | 5.64 | 8.0* | 6.13 | 8.0* |
| fl_upper (hip→knee) | 121 | 147 / 147 | 188 / 188 | 3.45 | 8.0* | 3.75 | 8.0* |
| fl_lower (knee→ankle) | 111 | 135 / 135 | 214 / 215 | 3.17 | 8.0* | 3.45 | 8.0* |
| fl_foot (ankle→foot) | 153 | 261 / 262 | 262 / 263 | 6.15 | 8.0* | 6.69 | 8.0* |
| br_upper (hip→knee) | 166 | 95 / 96 | 121 / 122 | 2.24 | 8.0* | 2.44 | 8.0* |
| br_lower (knee→ankle) | 231 | 102 / 103 | 138 / 139 | 2.41 | 8.0* | 2.62 | 8.0* |
| br_foot (ankle→foot) | 148 | 149 / 149 | 169 / 170 | 3.50 | 8.0* | 3.81 | 8.0* |
| bl_upper (hip→knee) | 166 | 76 / 76 | 99 / 99 | 1.78 | 8.0* | 1.94 | 8.0* |
| bl_lower (knee→ankle) | 231 | 100 / 100 | 116 / 117 | 2.35 | 8.0* | 2.56 | 8.0* |
| bl_foot (ankle→foot) | 148 | 113 / 113 | 151 / 152 | 2.66 | 8.0* | 2.89 | 8.0* |

**Combined criterion** (axial + bending + shear + torsion, von Mises, simultaneous components): this is the sizing used for the link masses in the loop.

| Link | Bending max [N·m] (PLA) | Torsion max [N·m] | Shear max [N] | D_ext,min PLA [mm] | Tube mass PLA [g] | D_ext,min PETG [mm] | Tube mass PETG [g] | Governing |
|---|---|---|---|---|---|---|---|---|
| fr_upper | 16.1 | 3.71 | 133 | 16.2 | 23 | 16.7 | 25 | bending |
| fr_lower | 16.2 | 2.97 | 223 | 16.2 | 21 | 16.7 | 22 | bending |
| fr_foot | 13.0 | 0.06 | 61 | 15.0 | 26 | 15.5 | 28 | bending |
| fl_upper | 21.0 | 8.64 | 176 | 17.9 | 26 | 18.5 | 28 | bending |
| fl_lower | 21.1 | 6.42 | 235 | 17.9 | 24 | 18.4 | 26 | bending |
| fl_foot | 12.0 | 0.02 | 60 | 14.6 | 25 | 15.1 | 27 | bending |
| br_upper | 20.7 | 8.85 | 104 | 17.7 | 35 | 18.3 | 38 | bending |
| br_lower | 20.7 | 5.41 | 144 | 17.7 | 49 | 18.2 | 52 | bending |
| br_foot | 19.1 | 0.33 | 100 | 17.2 | 30 | 17.8 | 32 | bending |
| bl_upper | 13.3 | 9.48 | 98 | 16.0 | 31 | 16.5 | 33 | bending |
| bl_lower | 18.7 | 6.22 | 114 | 17.4 | 48 | 18.0 | 51 | bending |
| bl_foot | 19.8 | 0.39 | 106 | 17.4 | 31 | 18.0 | 33 | bending |

## 100M @ 1.40 m/s (mocap-speed reference)
- Agent: `seneca_loco/artifacts/trained_agents/2026-09-27/18-22-14/PPOJax_saved.pkl`; reference: `trajectory_adapted.preRootSpeed.bak.npz`
- Recorded gait: 13 robots × 850 control steps (11050 states), forward speed 1.394 m/s, trained model mass 7.83 kg
- Inverse-dynamics validation on the trained model (iteration 0 vs forward simulation): max torque RMS error 0.000 N·m, peak ratio 1.000–1.000, base residual max 0.00% of weight, hinge-moment check 0.000 N·m

### PLA — converged in 3 iterations

**1. Convergence history** (mass of the model simulated at each iteration; |τ|max per joint in N·m; Δ = relative change of the next design's mass)

| Iter | Total [kg] | Motors [kg] | Structure [kg] | FR-h | FR-k | FR-a | FL-h | FL-k | FL-a | BR-h | BR-k | BR-a | BL-h | BL-k | BL-a | Motors changed | Δ mass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 7.83 | 0.00 | 4.83 | 18.9 | 32.8 | 8.9 | 15.3 | 35.3 | 13.0 | 10.3 | 17.4 | 16.2 | 10.9 | 14.2 | 12.8 | — | 19.7% |
| 1 | 9.38 | 5.70 | 0.68 | 22.3 | 35.9 | 12.9 | 18.5 | 43.9 | 17.1 | 12.4 | 22.2 | 15.5 | 13.7 | 19.3 | 12.5 | yes | 3.2% |
| 2 | 9.68 | 5.96 | 0.72 | 22.2 | 35.9 | 13.6 | 19.0 | 45.7 | 17.1 | 12.9 | 22.4 | 15.6 | 14.1 | 19.3 | 12.1 | no | 0.0% |

Final design: **9.68 kg** (torso 3.00, motors 5.96, PLA structure 0.72).

Consistency of the last iteration: unbalanced base force max 37.70% (mean 5.525%) of the robot weight; hinge-moment check 5.2e-14 N·m.

**2. Selected actuators**

| Joint | Torque max sim [N·m] | Torque RMS [N·m] | ω max [rpm] | Selected motor | Motor peak [N·m] | Motor nominal [N·m] | Motor speed [rpm] | Motor mass [kg] | Binding criterion | Damping part of τmax [N·m] | Base residual at τmax [% weight] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fr_hip | 22.22 | 5.63 | 70 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | peak torque | 7.5 | 0.9 |
| fr_knee | 35.91 | 8.73 | 160 | X6-50-L 19,612:1 | 45.0 | 20.0 | 176 | 0.780 | peak torque | 15.8 | 1.3 |
| fr_ankle | 13.58 | 3.45 | 178 | X8-32 9:1 | 32.0 | 8.0 | 277 | 0.550 | speed | 0.3 | 1.2 |
| fl_hip | 18.95 | 5.65 | 42 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | peak torque | 2.6 | 1.0 |
| fl_knee | 45.65 | 9.77 | 163 | X6-60 19,612:1 | 60.0 | 20.0 | 176 | 0.820 | speed | 20.0 | 1.3 |
| fl_ankle | 17.08 | 3.55 | 182 | X8-32 9:1 | 32.0 | 8.0 | 277 | 0.550 | speed | 0.5 | 1.0 |
| br_hip | 12.87 | 4.14 | 32 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | RMS torque | 2.1 | 1.6 |
| br_knee | 22.36 | 7.88 | 61 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | RMS torque | 2.7 | 1.2 |
| br_ankle | 15.61 | 5.03 | 193 | X8-32 9:1 | 32.0 | 8.0 | 277 | 0.550 | RMS torque | 0.1 | 26.3 |
| bl_hip | 14.13 | 4.30 | 29 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | peak torque | 2.9 | 2.5 |
| bl_knee | 19.30 | 6.96 | 68 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | RMS torque | 2.0 | 1.6 |
| bl_ankle | 12.14 | 4.64 | 185 | X8-32 9:1 | 32.0 | 8.0 | 277 | 0.550 | RMS torque | 0.4 | 2.5 |

_Base residual_: unbalanced base force of the inverse dynamics at the instant of the joint's peak (fixed-kinematics limitation, mainly in flight / single-support phases); > 5% marks a less reliable peak.

Total actuator mass: 5.96 kg.

### PETG — converged in 3 iterations

**1. Convergence history** (mass of the model simulated at each iteration; |τ|max per joint in N·m; Δ = relative change of the next design's mass)

| Iter | Total [kg] | Motors [kg] | Structure [kg] | FR-h | FR-k | FR-a | FL-h | FL-k | FL-a | BR-h | BR-k | BR-a | BL-h | BL-k | BL-a | Motors changed | Δ mass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 7.83 | 0.00 | 4.83 | 18.9 | 32.8 | 8.9 | 15.3 | 35.3 | 13.0 | 10.3 | 17.4 | 16.2 | 10.9 | 14.2 | 12.8 | — | 20.1% |
| 1 | 9.41 | 5.70 | 0.71 | 22.2 | 35.9 | 12.9 | 18.5 | 44.0 | 17.1 | 12.5 | 22.2 | 15.5 | 13.7 | 19.3 | 12.5 | yes | 3.2% |
| 2 | 9.71 | 5.96 | 0.75 | 22.1 | 36.0 | 13.6 | 18.9 | 45.7 | 17.1 | 12.9 | 22.4 | 15.6 | 14.2 | 19.4 | 12.2 | no | 0.0% |

Final design: **9.72 kg** (torso 3.00, motors 5.96, PETG structure 0.76).

Consistency of the last iteration: unbalanced base force max 36.96% (mean 5.411%) of the robot weight; hinge-moment check 6.1e-14 N·m.

**2. Selected actuators**

| Joint | Torque max sim [N·m] | Torque RMS [N·m] | ω max [rpm] | Selected motor | Motor peak [N·m] | Motor nominal [N·m] | Motor speed [rpm] | Motor mass [kg] | Binding criterion | Damping part of τmax [N·m] | Base residual at τmax [% weight] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fr_hip | 22.13 | 5.63 | 70 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | peak torque | 7.5 | 0.9 |
| fr_knee | 35.97 | 8.75 | 160 | X6-50-L 19,612:1 | 45.0 | 20.0 | 176 | 0.780 | peak torque | 15.8 | 1.3 |
| fr_ankle | 13.55 | 3.45 | 178 | X8-32 9:1 | 32.0 | 8.0 | 277 | 0.550 | speed | 0.3 | 1.2 |
| fl_hip | 18.90 | 5.65 | 42 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | peak torque | 2.6 | 0.9 |
| fl_knee | 45.72 | 9.78 | 163 | X6-60 19,612:1 | 60.0 | 20.0 | 176 | 0.820 | speed | 20.0 | 1.3 |
| fl_ankle | 17.07 | 3.55 | 182 | X8-32 9:1 | 32.0 | 8.0 | 277 | 0.550 | speed | 0.5 | 1.0 |
| br_hip | 12.92 | 4.14 | 32 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | RMS torque | 2.1 | 1.5 |
| br_knee | 22.40 | 7.89 | 61 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | RMS torque | 2.7 | 1.2 |
| br_ankle | 15.64 | 5.05 | 193 | X8-32 9:1 | 32.0 | 8.0 | 277 | 0.550 | RMS torque | 0.1 | 25.7 |
| bl_hip | 14.19 | 4.32 | 29 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | peak torque | 2.9 | 2.5 |
| bl_knee | 19.36 | 6.98 | 68 | X4-36 36:1 | 34.0 | 10.5 | 111 | 0.360 | RMS torque | 2.0 | 1.6 |
| bl_ankle | 12.18 | 4.65 | 185 | X8-32 9:1 | 32.0 | 8.0 | 277 | 0.550 | RMS torque | 0.4 | 2.5 |

_Base residual_: unbalanced base force of the inverse dynamics at the instant of the joint's peak (fixed-kinematics limitation, mainly in flight / single-support phases); > 5% marks a less reliable peak.

Total actuator mass: 5.96 kg.

### 3. Structural sizing (hollow tubes, t = 4.0 mm)

**Axial criterion** σ = F/A ≤ σ_adm (loads of each material's converged design). `*` = the required area is below the smallest t = 4 mm tube: the minimum is a solid rod Ø8 mm.

| Link | L [mm] | F axial max [N] (PLA/PETG) | F resultant max [N] | A_min PLA [mm²] | D_ext,min PLA [mm] | A_min PETG [mm²] | D_ext,min PETG [mm] |
|---|---|---|---|---|---|---|---|
| fr_upper (hip→knee) | 121 | 166 / 166 | 220 / 220 | 3.90 | 8.0* | 4.25 | 8.0* |
| fr_lower (knee→ankle) | 111 | 165 / 165 | 247 / 248 | 3.87 | 8.0* | 4.21 | 8.0* |
| fr_foot (ankle→foot) | 153 | 354 / 355 | 361 / 362 | 8.32 | 8.0* | 9.05 | 8.0* |
| fl_upper (hip→knee) | 121 | 144 / 144 | 179 / 179 | 3.38 | 8.0* | 3.68 | 8.0* |
| fl_lower (knee→ankle) | 111 | 166 / 166 | 208 / 208 | 3.91 | 8.0* | 4.25 | 8.0* |
| fl_foot (ankle→foot) | 153 | 321 / 321 | 328 / 328 | 7.55 | 8.0* | 8.21 | 8.0* |
| br_upper (hip→knee) | 166 | 104 / 104 | 128 / 129 | 2.44 | 8.0* | 2.66 | 8.0* |
| br_lower (knee→ankle) | 231 | 88 / 88 | 150 / 150 | 2.06 | 8.0* | 2.24 | 8.0* |
| br_foot (ankle→foot) | 148 | 149 / 149 | 172 / 173 | 3.50 | 8.0* | 3.82 | 8.0* |
| bl_upper (hip→knee) | 166 | 110 / 110 | 135 / 135 | 2.58 | 8.0* | 2.81 | 8.0* |
| bl_lower (knee→ankle) | 231 | 85 / 86 | 153 / 153 | 2.01 | 8.0* | 2.19 | 8.0* |
| bl_foot (ankle→foot) | 148 | 149 / 150 | 177 / 178 | 3.51 | 8.0* | 3.83 | 8.0* |

**Combined criterion** (axial + bending + shear + torsion, von Mises, simultaneous components): this is the sizing used for the link masses in the loop.

| Link | Bending max [N·m] (PLA) | Torsion max [N·m] | Shear max [N] | D_ext,min PLA [mm] | Tube mass PLA [g] | D_ext,min PETG [mm] | Tube mass PETG [g] | Governing |
|---|---|---|---|---|---|---|---|---|
| fr_upper | 20.3 | 7.42 | 201 | 17.9 | 26 | 18.5 | 28 | bending |
| fr_lower | 20.6 | 5.78 | 327 | 17.9 | 24 | 18.4 | 26 | bending |
| fr_foot | 19.9 | 0.30 | 76 | 17.6 | 33 | 18.2 | 35 | bending |
| fl_upper | 21.3 | 10.76 | 176 | 18.0 | 26 | 18.5 | 28 | bending |
| fl_lower | 21.3 | 7.96 | 283 | 17.9 | 24 | 18.5 | 26 | bending |
| fl_foot | 15.8 | 0.28 | 131 | 16.2 | 29 | 16.7 | 31 | bending |
| br_upper | 22.8 | 9.78 | 116 | 18.3 | 37 | 18.9 | 40 | bending |
| br_lower | 22.8 | 5.96 | 152 | 18.3 | 51 | 18.9 | 55 | bending |
| br_foot | 16.0 | 0.38 | 92 | 16.1 | 28 | 16.6 | 30 | bending |
| bl_upper | 20.0 | 12.96 | 108 | 18.0 | 36 | 18.6 | 39 | bending |
| bl_lower | 20.9 | 9.25 | 155 | 18.0 | 51 | 18.7 | 54 | bending |
| bl_foot | 19.6 | 0.70 | 103 | 17.4 | 31 | 17.9 | 33 | bending |

## Method and limitations
- The trained policies do not transfer to heavier robots (tested: at ~15 kg the joint error grows from 7–8° to 20–25° and the 1.40 m/s gait slows to 0.5–0.65 m/s). Loads are therefore obtained by inverse dynamics of the gait each policy achieves on the thesis model: every design must perform that same gait; ground forces are re-solved per sample for the new masses (friction pyramid, NNLS) and joint-limit / dry-friction / self-contact forces are kept as simulated.
- With fixed kinematics, phases with 0–1 feet on the ground cannot be balanced exactly for a different mass distribution (momentum is not conserved the same way); the residual is reported per iteration and at every joint's torque peak. The link bending peaks all occur at residuals of a few %.
- Validation: on the trained model the inverse dynamics reproduces the forward simulation exactly (torques, ground forces, base balance), and the link wrenches satisfy the hinge-moment identity to machine precision for every design.
- Joint torques include the thesis model's joint damping (a simulation regularizer); its share at each joint's peak is listed. Set `JOINT_DAMPING_OVERRIDE` in config.py to size for a real value.
- Motors are point masses at the joints (the catalog dimensions are not used); rotor inertia/gear reflected inertia is the model's armature (0.01 kg·m²), not motor-specific. It is probably low: the X4-36-L datasheet gives 8.2e-5 kg·m² (≈0.106 kg·m² at the output if it is the rotor's, ×36²) and the unloaded bench records of hardware/myactuator_esp32/sysid give ≈0.026 (assuming kp 20, kd 1).
- Torque–speed coupling is not checked beyond peak torque and rated speed separately.
- The RR transmission linkage (--linkage) is sized only from the range of motion of the recorded gait: the bars are zero-width segments (no collision with the torso or fixed joints), and neither their mass nor the transmission ratios enter the dynamics loop. The gait is that of the RRR model (thigh present); the RR model (senecabot_loco_rr.xml) needs a policy retrained on it.
- FDM strength: horizontal-print TDS values; parts loaded across layers can retain only ~50–70% (`ANISOTROPY_FACTOR`). Stiffness, buckling, fatigue and joint/connection design are not covered.
