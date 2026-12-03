# Dimensionamiento de la pata RR al estilo RRR

Generado por `dimensionar_rr.py`. Dinámica inversa sobre la marcha grabada (cinemática fija) y lazo masa de motores <-> selección (criterios de geometry_opt: pico >= 1.2 |tau|max, nominal >= 1.2 tau_RMS, velocidad >= |omega|max; izquierda = derecha). Par en la salida del motor (sin el amortiguamiento de manivela del XML).

## Referencia: marcha RRR v140 llevada por el mismo mecanismo (septiembre)

| actuator | tau_max | tau_rms | omega_max_rpm | joint | joint_tau_max | joint_omega_max_rpm | model |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | 71.4 | 16.9 | 91.4 | knee | 35.9 | 160.3 | X8-102 19,612:1 |
| fr_rr2 | 14.6 | 3.8 | 135.8 | ankle | 13.5 | 178.3 | X8-32 9:1 |
| br_rr1 | 94.9 | 27.9 | 42 | knee | 22.3 | 61.4 | X8-102 19,612:1 |
| br_rr2 | 51.1 | 15.5 | 87.4 | ankle | 15.6 | 192.9 | X8-102 19,612:1 |

## Agente 2026-11-11/20-50-08

Marcha: 15 entornos x 850 pasos, 1.127 m/s, modelo de 6.05 kg.

**Validación** (iteración 0, sin motores: dinámica inversa vs par del actuador simulado)

| index | RMS error [N·m] | RMS tau_sim [N·m] | corr | residuo lazo medio [N·m] |
| --- | --- | --- | --- | --- |
| fr_rr1 | 0.324 | 18.41 | 1 | 0.132 |
| fr_rr2 | 1.393 | 12 | 0.993 | 0.132 |
| fl_rr1 | 1.37 | 25.8 | 0.999 | 0.132 |
| fl_rr2 | 1.151 | 13.51 | 0.997 | 0.132 |
| br_rr1 | 2.302 | 29.41 | 0.999 | 0.132 |
| br_rr2 | 2.809 | 18.29 | 0.99 | 0.132 |
| bl_rr1 | 2.419 | 27.58 | 0.998 | 0.132 |
| bl_rr2 | 3.303 | 17.41 | 0.986 | 0.132 |

**Fracción del tiempo con la manivela en la rama de diseño** (RR 1, RR 2): fr 31% / 48%, fl 3% / 39%, br 16% / 100%, bl 19% / 100%

**|det G| mínimo del mecanismo de diseño en la marcha:** 0.208

**Demanda, simulada (iter 0)**

| index | |tau|max | |tau|p99.9 | tau_RMS | |w|max rpm | |w|p99.9 rpm | |w|p50 rpm | P mec + [W] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | 34.8 | 34.2 | 9 | 202.4 | 201.1 | 39.8 | 49.7 |
| fr_rr2 | 19.6 | 19.2 | 4.9 | 154.2 | 152.8 | 34.6 | 14.4 |
| fl_rr1 | 57.8 | 55.6 | 13 | 215.7 | 212.4 | 68.6 | 92 |
| fl_rr2 | 36.4 | 32.3 | 6.4 | 165.4 | 156.5 | 31.5 | 18.1 |
| br_rr1 | 58.2 | 57.6 | 14.8 | 317.5 | 315.6 | 55 | 110.3 |
| br_rr2 | 70.9 | 68.3 | 14.8 | 70.1 | 67.7 | 16 | 19.7 |
| bl_rr1 | 55.3 | 54.7 | 14.1 | 283.5 | 277.4 | 44.7 | 96.4 |
| bl_rr2 | 76.3 | 74.8 | 13.8 | 66.9 | 66.5 | 14.2 | 16.6 |

**Demanda, diseño (iter 0)**

| index | |tau|max | |tau|p99.9 | tau_RMS | |w|max rpm | |w|p99.9 rpm | |w|p50 rpm | P mec + [W] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | 24.6 | 24.3 | 7.6 | 83.3 | 82.5 | 10.7 | 19.6 |
| fr_rr2 | 10.4 | 9.7 | 2.6 | 114.5 | 112.4 | 38.6 | 4.6 |
| fl_rr1 | 33.4 | 32.5 | 8.4 | 77.6 | 76.5 | 8.1 | 19.8 |
| fl_rr2 | 12.3 | 12 | 3.4 | 134.4 | 133.7 | 38.8 | 5.5 |
| br_rr1 | 66.3 | 65.6 | 17.9 | 36.2 | 35.7 | 8.4 | 12.2 |
| br_rr2 | 65.2 | 62.5 | 13.5 | 69.8 | 67.6 | 14.5 | 13.4 |
| bl_rr1 | 59 | 58.5 | 15.6 | 38.8 | 38.2 | 6.7 | 10.2 |
| bl_rr2 | 65.6 | 64 | 12.1 | 67.1 | 66.2 | 14.5 | 10.7 |

### Variante simulada (convergió)

| iter | estructura | masa_kg | masa_siguiente_kg | dm | motores | residuo_base_max_pct | residuo_base_medio_pct | infactibles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | tesis | 6.055 | 22.11 | 2.652 | X15-450 | X6-50-L | X15-450 | X6-50-L | X15-450 | X8-150 | X15-450 | X8-150 | 4.914 | 0.217 | fr_rr1,fl_rr1,br_rr1,bl_rr1 |
| 1 | tubos PLA | 22.11 | 29.63 | 0.34 | X15-450 | X15-450 | X15-450 | X15-450 | X15-450 | X12-320 | X15-450 | X12-320 | 104.8 | 8.497 | fr_rr1,fr_rr2,fl_rr1,fl_rr2,br_rr1,bl_rr1 |
| 2 | tubos PLA | 29.63 | 31.89 | 0.076 | X15-450 | X15-450 | X15-450 | X15-450 | X15-450 | X15-450 | X15-450 | X15-450 | 103.6 | 8.444 | fr_rr1,fr_rr2,fl_rr1,fl_rr2,br_rr1,bl_rr1 |
| 3 | tubos PLA | 31.89 | 31.89 | 0 | X15-450 | X15-450 | X15-450 | X15-450 | X15-450 | X15-450 | X15-450 | X15-450 | 107.9 | 8.604 | fr_rr1,fr_rr2,fl_rr1,fl_rr2,br_rr1,bl_rr1 |

| joint | model | mass | peak | nominal | speed | req_peak | req_nominal | req_speed | feasible | binding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 215.4 | 43.8 | 215.7 | False | speed |
| fr_rr2 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 148.8 | 23.3 | 165.4 | False | speed |
| fl_rr1 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 215.4 | 43.8 | 215.7 | False | speed |
| fl_rr2 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 148.8 | 23.3 | 165.4 | False | speed |
| br_rr1 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 316 | 61.6 | 317.5 | False | speed |
| br_rr2 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 404.7 | 71.7 | 70.1 | True | peak torque |
| bl_rr1 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 316 | 61.6 | 317.5 | False | speed |
| bl_rr2 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 404.7 | 71.7 | 70.1 | True | peak torque |

### Variante diseño (convergió)

| iter | estructura | masa_kg | masa_siguiente_kg | dm | motores | residuo_base_max_pct | residuo_base_medio_pct | infactibles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | tesis | 6.055 | 11.87 | 0.961 | X6-50-L | X8-32 | X6-50-L | X8-32 | X8-150 | X8-150 | X8-150 | X8-150 | 4.914 | 0.217 |  |
| 1 | tubos PLA | 11.87 | 16.21 | 0.366 | X8-150 | X6-60 | X8-150 | X6-60 | X12-320 | X10-200 | X12-320 | X10-200 | 103.1 | 8.032 |  |
| 2 | tubos PLA | 16.21 | 18.69 | 0.153 | X8-150 | X8-150 | X8-150 | X8-150 | X12-320 | X12-320 | X12-320 | X12-320 | 111.2 | 8.745 |  |
| 3 | tubos PLA | 18.69 | 18.69 | 0 | X8-150 | X8-150 | X8-150 | X8-150 | X12-320 | X12-320 | X12-320 | X12-320 | 113.2 | 8.818 |  |

| joint | model | mass | peak | nominal | speed | req_peak | req_nominal | req_speed | feasible | binding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | X8-150 19,612:1 | 1.3 | 120 | 43 | 158 | 106.8 | 19.5 | 83.3 | True | peak torque |
| fr_rr2 | X8-150 19,612:1 | 1.3 | 120 | 43 | 158 | 91.9 | 12.9 | 134.4 | True | speed |
| fl_rr1 | X8-150 19,612:1 | 1.3 | 120 | 43 | 158 | 106.8 | 19.5 | 83.3 | True | peak torque |
| fl_rr2 | X8-150 19,612:1 | 1.3 | 120 | 43 | 158 | 91.9 | 12.9 | 134.4 | True | speed |
| br_rr1 | X12-320 20:1 | 2.4 | 320 | 85 | 125 | 315.9 | 62.7 | 38.8 | True | peak torque |
| br_rr2 | X12-320 20:1 | 2.4 | 320 | 85 | 125 | 256.9 | 45.6 | 69.8 | True | peak torque |
| bl_rr1 | X12-320 20:1 | 2.4 | 320 | 85 | 125 | 315.9 | 62.7 | 38.8 | True | peak torque |
| bl_rr2 | X12-320 20:1 | 2.4 | 320 | 85 | 125 | 256.9 | 45.6 | 69.8 | True | peak torque |

## Agente 2026-11-04/17-37-28

Marcha: 15 entornos x 850 pasos, 1.158 m/s, modelo de 6.05 kg.

**Validación** (iteración 0, sin motores: dinámica inversa vs par del actuador simulado)

| index | RMS error [N·m] | RMS tau_sim [N·m] | corr | residuo lazo medio [N·m] |
| --- | --- | --- | --- | --- |
| fr_rr1 | 0.429 | 18.67 | 1 | 0.107 |
| fr_rr2 | 0.699 | 9.029 | 0.997 | 0.107 |
| fl_rr1 | 1.184 | 21.39 | 0.999 | 0.107 |
| fl_rr2 | 0.527 | 10.35 | 0.999 | 0.107 |
| br_rr1 | 2.206 | 26.78 | 0.999 | 0.107 |
| br_rr2 | 1.714 | 17.23 | 0.995 | 0.107 |
| bl_rr1 | 2.045 | 24.65 | 0.999 | 0.107 |
| bl_rr2 | 1.324 | 15.73 | 0.997 | 0.107 |

**Fracción del tiempo con la manivela en la rama de diseño** (RR 1, RR 2): fr 28% / 49%, fl 7% / 50%, br 14% / 97%, bl 16% / 99%

**|det G| mínimo del mecanismo de diseño en la marcha:** 0.203

**Demanda, simulada (iter 0)**

| index | |tau|max | |tau|p99.9 | tau_RMS | |w|max rpm | |w|p99.9 rpm | |w|p50 rpm | P mec + [W] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | 25.7 | 25.5 | 8.1 | 176.1 | 174.9 | 43.7 | 53.8 |
| fr_rr2 | 6.1 | 6 | 2.3 | 98.5 | 98 | 39.2 | 5.6 |
| fl_rr1 | 28.1 | 27.8 | 9.9 | 174.2 | 169.9 | 62.5 | 62.5 |
| fl_rr2 | 7.4 | 7.3 | 3.2 | 119.4 | 119 | 36.1 | 8.7 |
| br_rr1 | 39.7 | 39.3 | 12 | 296.7 | 295.2 | 41.3 | 90.1 |
| br_rr2 | 56.8 | 55.7 | 13.7 | 67.3 | 63.4 | 19 | 24.3 |
| bl_rr1 | 33.8 | 33.5 | 11.1 | 264.1 | 262.2 | 39 | 76.1 |
| bl_rr2 | 54.3 | 53.8 | 12.5 | 71.2 | 70.5 | 16.4 | 19.4 |

**Demanda, diseño (iter 0)**

| index | |tau|max | |tau|p99.9 | tau_RMS | |w|max rpm | |w|p99.9 rpm | |w|p50 rpm | P mec + [W] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | 20.7 | 20.4 | 8.1 | 79.8 | 79.3 | 14.8 | 21.8 |
| fr_rr2 | 5.1 | 5 | 1.9 | 102.1 | 101.4 | 42.4 | 2.7 |
| fl_rr1 | 23.2 | 22.9 | 6.9 | 76.4 | 76 | 7.2 | 17.6 |
| fl_rr2 | 7.2 | 7.2 | 2.7 | 122.4 | 119.4 | 39.2 | 4.1 |
| br_rr1 | 69 | 67 | 19 | 36 | 33.3 | 8.4 | 11.1 |
| br_rr2 | 56.9 | 56.1 | 13.4 | 68.6 | 64.2 | 16.2 | 17.7 |
| bl_rr1 | 58.1 | 57.8 | 16.4 | 40.7 | 40.4 | 8.1 | 12.9 |
| bl_rr2 | 53.1 | 52.7 | 12 | 68.4 | 67.3 | 15.3 | 13.9 |

### Variante simulada (convergió)

| iter | estructura | masa_kg | masa_siguiente_kg | dm | motores | residuo_base_max_pct | residuo_base_medio_pct | infactibles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | tesis | 6.055 | 16.51 | 1.727 | X10-40 | X4-10-L | X10-40 | X4-10-L | X15-450 | X8-150 | X15-450 | X8-150 | 3.961 | 0.212 | br_rr1,bl_rr1 |
| 1 | tubos PLA | 16.51 | 25.29 | 0.532 | X15-450 | X8-150 | X15-450 | X8-150 | X15-450 | X12-320 | X15-450 | X12-320 | 84.34 | 9.111 | fr_rr1,fl_rr1,br_rr1,bl_rr1 |
| 2 | tubos PLA | 25.29 | 25.29 | 0 | X15-450 | X8-150 | X15-450 | X8-150 | X15-450 | X12-320 | X15-450 | X12-320 | 67.42 | 8.604 | fr_rr1,fl_rr1,br_rr1,bl_rr1 |

| joint | model | mass | peak | nominal | speed | req_peak | req_nominal | req_speed | feasible | binding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 141.2 | 39.3 | 176.1 | False | speed |
| fr_rr2 | X8-150 19,612:1 | 1.3 | 120 | 43 | 158 | 99.2 | 16.2 | 119.4 | True | peak torque |
| fl_rr1 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 141.2 | 39.3 | 176.1 | False | speed |
| fl_rr2 | X8-150 19,612:1 | 1.3 | 120 | 43 | 158 | 99.2 | 16.2 | 119.4 | True | peak torque |
| br_rr1 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 202.7 | 45.2 | 296.7 | False | speed |
| br_rr2 | X12-320 20:1 | 2.4 | 320 | 85 | 125 | 291.6 | 60.6 | 71.2 | True | peak torque |
| bl_rr1 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 202.7 | 45.2 | 296.7 | False | speed |
| bl_rr2 | X12-320 20:1 | 2.4 | 320 | 85 | 125 | 291.6 | 60.6 | 71.2 | True | peak torque |

### Variante diseño (convergió)

| iter | estructura | masa_kg | masa_siguiente_kg | dm | motores | residuo_base_max_pct | residuo_base_medio_pct | infactibles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | tesis | 6.055 | 10.59 | 0.749 | X4-36 | X4-10-L | X4-36 | X4-10-L | X8-150 | X8-150 | X8-150 | X8-150 | 3.961 | 0.212 |  |
| 1 | tubos PLA | 10.59 | 13.19 | 0.245 | X6-40 | X6-50-L | X6-40 | X6-50-L | X10-200 | X10-200 | X10-200 | X10-200 | 75.29 | 7.789 |  |
| 2 | tubos PLA | 13.19 | 15.19 | 0.152 | X6-60 | X6-60 | X6-60 | X6-60 | X12-320 | X10-200 | X12-320 | X10-200 | 70.7 | 7.966 |  |
| 3 | tubos PLA | 15.19 | 17.67 | 0.163 | X6-60 | X8-150 | X6-60 | X8-150 | X12-320 | X12-320 | X12-320 | X12-320 | 74.4 | 8.406 |  |
| 4 | tubos PLA | 17.67 | 18.69 | 0.058 | X8-150 | X8-150 | X8-150 | X8-150 | X12-320 | X12-320 | X12-320 | X12-320 | 73.08 | 8.467 |  |
| 5 | tubos PLA | 18.69 | 18.69 | 0 | X8-150 | X8-150 | X8-150 | X8-150 | X12-320 | X12-320 | X12-320 | X12-320 | 68.28 | 8.377 |  |

| joint | model | mass | peak | nominal | speed | req_peak | req_nominal | req_speed | feasible | binding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | X8-150 19,612:1 | 1.3 | 120 | 43 | 158 | 73.3 | 17.3 | 79.8 | True | peak torque |
| fr_rr2 | X8-150 19,612:1 | 1.3 | 120 | 43 | 158 | 76.1 | 11.8 | 122.4 | True | speed |
| fl_rr1 | X8-150 19,612:1 | 1.3 | 120 | 43 | 158 | 73.3 | 17.3 | 79.8 | True | peak torque |
| fl_rr2 | X8-150 19,612:1 | 1.3 | 120 | 43 | 158 | 76.1 | 11.8 | 122.4 | True | speed |
| br_rr1 | X12-320 20:1 | 2.4 | 320 | 85 | 125 | 280.2 | 66.5 | 40.7 | True | peak torque |
| br_rr2 | X12-320 20:1 | 2.4 | 320 | 85 | 125 | 223 | 47.3 | 68.6 | True | peak torque |
| bl_rr1 | X12-320 20:1 | 2.4 | 320 | 85 | 125 | 280.2 | 66.5 | 40.7 | True | peak torque |
| bl_rr2 | X12-320 20:1 | 2.4 | 320 | 85 | 125 | 223 | 47.3 | 68.6 | True | peak torque |
