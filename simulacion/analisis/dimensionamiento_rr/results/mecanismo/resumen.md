# Rediseño del mecanismo RR con prioridad al par

Generado por `redisenar_mecanismo.py`. Variante "diseño" de `dimensionar_rr.py` con cada mecanismo.

## actual (v140)

| leg | l1 | l2 | l3 | l4 | dx | dy | f1 | f2 | a3_deg | rr1_branch | extended_range_pct | torque_amplification | gait_reached_pct | gait_no_overlap_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FR | 0.0409 | 0.0715 | 0.033 | 0.1105 | 0.0342 | 0.0347 | 0.5 | 0.2 | -134.7 | 1 | 82.25 | 1.563 | 100 | 100 |
| BR | 0.0307 | 0.0723 | 0.2095 | 0.1114 | 0.0347 | 0.0347 | 0.3 | 0.5 | -117.4 | 1 | 100 | 4.17 | 100 | 100 |

**20-50-08**: muestras alcanzables 100.0%; masa final 18.69 kg (convergió); |det G| mín por pata [0.626, 0.603, 0.208, 0.22]

Demanda a 6 kg (modelo entrenado, sin motores):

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

**17-37-28**: muestras alcanzables 100.0%; masa final 18.69 kg (convergió); |det G| mín por pata [0.593, 0.688, 0.203, 0.21]

Demanda a 6 kg (modelo entrenado, sin motores):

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

## w_torque 1

| leg | l1 | l2 | l3 | l4 | dx | dy | f1 | f2 | a3_deg | rr1_branch | extended_range_pct | torque_amplification | gait_reached_pct | gait_no_overlap_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FR | 0.0247 | 0.0846 | 0.0437 | 0.1083 | 0.0342 | 0.0343 | 0.4 | 0.3 | -134.8 | 1 | 81.07 | 0.8426 | 100 | 100 |
| BR | 0.0325 | 0.068 | 0.2353 | 0.0851 | 0.0343 | 0.0347 | 0.3 | 0.5 | -123.3 | 1 | 95.27 | 3.138 | 100 | 100 |

**20-50-08**: muestras alcanzables 100.0%; masa final 23.21 kg (convergió); |det G| mín por pata [0.661, 0.633, 0.138, 0.154]

Demanda a 6 kg (modelo entrenado, sin motores):

| index | |tau|max | |tau|p99.9 | tau_RMS | |w|max rpm | |w|p99.9 rpm | |w|p50 rpm | P mec + [W] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | 21.9 | 21.5 | 7.3 | 87.6 | 87.1 | 10.6 | 19.7 |
| fr_rr2 | 9.2 | 8.5 | 2.3 | 121.5 | 119.6 | 42.3 | 4.4 |
| fl_rr1 | 29.8 | 29 | 8.1 | 83 | 81.9 | 7.7 | 20 |
| fl_rr2 | 10.8 | 10.5 | 3 | 142 | 141.6 | 43.6 | 5.2 |
| br_rr1 | 105.3 | 103.8 | 26.1 | 30 | 29.6 | 6.7 | 12.9 |
| br_rr2 | 80.2 | 77 | 16.3 | 66.8 | 64.9 | 12.9 | 14.7 |
| bl_rr1 | 90.6 | 89.9 | 22.1 | 31.5 | 31.1 | 5.4 | 10.4 |
| bl_rr2 | 78.7 | 76.8 | 14.3 | 66.4 | 65.4 | 13.2 | 11.6 |

| iter | estructura | masa_kg | masa_siguiente_kg | dm | motores | residuo_base_max_pct | residuo_base_medio_pct | infactibles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | tesis | 6.055 | 12.11 | 1 | X6-40 | X8-32 | X6-40 | X8-32 | X10-200 | X8-150 | X10-200 | X8-150 | 4.914 | 0.217 |  |
| 1 | tubos PLA | 12.11 | 18.91 | 0.561 | X6-60 | X6-60 | X6-60 | X6-60 | X15-450 | X12-320 | X15-450 | X12-320 | 110.1 | 8.56 |  |
| 2 | tubos PLA | 18.91 | 23.21 | 0.227 | X8-150 | X8-150 | X8-150 | X8-150 | X15-450 | X15-450 | X15-450 | X15-450 | 132.4 | 10.37 | br_rr1,bl_rr1 |
| 3 | tubos PLA | 23.21 | 23.21 | 0 | X8-150 | X8-150 | X8-150 | X8-150 | X15-450 | X15-450 | X15-450 | X15-450 | 128.6 | 10.02 | br_rr1,bl_rr1 |

| joint | model | mass | peak | nominal | speed | req_peak | req_nominal | req_speed | feasible | binding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | X8-150 19,612:1 | 1.3 | 120 | 43 | 158 | 97.9 | 19.1 | 87.6 | True | peak torque |
| fr_rr2 | X8-150 19,612:1 | 1.3 | 120 | 43 | 158 | 106.6 | 13.6 | 142 | True | speed |
| fl_rr1 | X8-150 19,612:1 | 1.3 | 120 | 43 | 158 | 97.9 | 19.1 | 87.6 | True | peak torque |
| fl_rr2 | X8-150 19,612:1 | 1.3 | 120 | 43 | 158 | 106.6 | 13.6 | 142 | True | speed |
| br_rr1 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 610.9 | 115.5 | 31.5 | False | peak torque |
| br_rr2 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 396.5 | 69.4 | 66.8 | True | peak torque |
| bl_rr1 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 610.9 | 115.5 | 31.5 | False | peak torque |
| bl_rr2 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 396.5 | 69.4 | 66.8 | True | peak torque |

**17-37-28**: muestras alcanzables 100.0%; masa final 19.93 kg (convergió); |det G| mín por pata [0.62, 0.759, 0.132, 0.141]

Demanda a 6 kg (modelo entrenado, sin motores):

| index | |tau|max | |tau|p99.9 | tau_RMS | |w|max rpm | |w|p99.9 rpm | |w|p50 rpm | P mec + [W] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | 19.9 | 19.5 | 7.8 | 86.6 | 85.8 | 14.3 | 21.8 |
| fr_rr2 | 4.5 | 4.3 | 1.7 | 108.8 | 108.4 | 46.2 | 2.6 |
| fl_rr1 | 20.8 | 20.5 | 6.4 | 80.5 | 79.4 | 7 | 17.8 |
| fl_rr2 | 6.4 | 6.3 | 2.4 | 131.7 | 127.4 | 44.6 | 3.8 |
| br_rr1 | 107.2 | 104.4 | 27.8 | 29 | 27.5 | 6.8 | 11.4 |
| br_rr2 | 70.3 | 69.1 | 16.3 | 66.4 | 59.9 | 15 | 19.5 |
| bl_rr1 | 88.9 | 88.6 | 23.4 | 34.5 | 34.1 | 6.5 | 13.3 |
| bl_rr2 | 64.3 | 63.7 | 14.4 | 68.2 | 67 | 14.1 | 15.2 |

| iter | estructura | masa_kg | masa_siguiente_kg | dm | motores | residuo_base_max_pct | residuo_base_medio_pct | infactibles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | tesis | 6.055 | 11.21 | 0.852 | X4-36 | X4-10-L | X4-36 | X4-10-L | X10-200 | X8-150 | X10-200 | X8-150 | 3.961 | 0.212 |  |
| 1 | tubos PLA | 11.21 | 14.65 | 0.307 | X6-40 | X6-50-L | X6-40 | X6-50-L | X12-320 | X10-200 | X12-320 | X10-200 | 79.07 | 8.106 |  |
| 2 | tubos PLA | 14.65 | 18.83 | 0.285 | X6-50-L | X6-60 | X6-50-L | X6-60 | X15-450 | X12-320 | X15-450 | X12-320 | 77.85 | 8.494 |  |
| 3 | tubos PLA | 18.83 | 19.93 | 0.058 | X6-60 | X8-150 | X6-60 | X8-150 | X15-450 | X12-320 | X15-450 | X12-320 | 87.47 | 9.268 |  |
| 4 | tubos PLA | 19.93 | 19.93 | 0 | X6-60 | X8-150 | X6-60 | X8-150 | X15-450 | X12-320 | X15-450 | X12-320 | 80.94 | 9.014 | br_rr1,bl_rr1 |

| joint | model | mass | peak | nominal | speed | req_peak | req_nominal | req_speed | feasible | binding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | X6-60 19,612:1 | 0.8 | 60 | 20 | 176 | 58.1 | 14.9 | 86.6 | True | peak torque |
| fr_rr2 | X8-150 19,612:1 | 1.3 | 120 | 43 | 158 | 75.5 | 11.1 | 131.7 | True | speed |
| fl_rr1 | X6-60 19,612:1 | 0.8 | 60 | 20 | 176 | 58.1 | 14.9 | 86.6 | True | peak torque |
| fl_rr2 | X8-150 19,612:1 | 1.3 | 120 | 43 | 158 | 75.5 | 11.1 | 131.7 | True | speed |
| br_rr1 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 469 | 109 | 34.5 | False | peak torque |
| br_rr2 | X12-320 20:1 | 2.4 | 320 | 85 | 125 | 297.3 | 63.4 | 68.2 | True | peak torque |
| bl_rr1 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 469 | 109 | 34.5 | False | peak torque |
| bl_rr2 | X12-320 20:1 | 2.4 | 320 | 85 | 125 | 297.3 | 63.4 | 68.2 | True | peak torque |

## w_torque 5

| leg | l1 | l2 | l3 | l4 | dx | dy | f1 | f2 | a3_deg | rr1_branch | extended_range_pct | torque_amplification | gait_reached_pct | gait_no_overlap_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FR | 0.013 | 0.1077 | 0.0572 | 0.1074 | 0.0342 | 0.042 | 0.5 | 0.4 | -135.1 | 1 | 75.74 | 0.6462 | 100 | 100 |
| BR | 0.0329 | 0.1158 | 0.1661 | 0.1543 | 0.0348 | 0.034 | 0.5 | 0.5 | -111.6 | 1 | 99.41 | 1.857 | 100 | 100 |

**20-50-08**: muestras alcanzables 100.0%; masa final 15.67 kg (convergió); |det G| mín por pata [1.14, 1.077, 0.229, 0.219]

Demanda a 6 kg (modelo entrenado, sin motores):

| index | |tau|max | |tau|p99.9 | tau_RMS | |w|max rpm | |w|p99.9 rpm | |w|p50 rpm | P mec + [W] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | 10 | 9.7 | 3.5 | 200.4 | 197.1 | 19.5 | 19.7 |
| fr_rr2 | 9 | 8.3 | 2.2 | 122.8 | 120.9 | 43.2 | 4.4 |
| fl_rr1 | 13.7 | 12.2 | 4.2 | 184.9 | 181.4 | 13.6 | 20 |
| fl_rr2 | 10.6 | 10.3 | 2.9 | 143.4 | 143.1 | 44.5 | 5.1 |
| br_rr1 | 63.2 | 62.6 | 17 | 29.6 | 29.2 | 6.9 | 11.6 |
| br_rr2 | 49.3 | 47.2 | 10.3 | 75.1 | 72.4 | 17.2 | 12.1 |
| bl_rr1 | 57.8 | 56 | 15.5 | 31.8 | 31.3 | 5.5 | 9.9 |
| bl_rr2 | 50.8 | 49.6 | 9.5 | 68.5 | 67.7 | 16.8 | 9.8 |

| iter | estructura | masa_kg | masa_siguiente_kg | dm | motores | residuo_base_max_pct | residuo_base_medio_pct | infactibles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | tesis | 6.055 | 11.41 | 0.885 | X8-32 | X8-32 | X8-32 | X8-32 | X8-150 | X8-150 | X8-150 | X8-150 | 4.914 | 0.217 |  |
| 1 | tubos PLA | 11.41 | 14.57 | 0.277 | X8-32 | X6-50-L | X8-32 | X6-50-L | X12-320 | X10-200 | X12-320 | X10-200 | 105.8 | 8.205 |  |
| 2 | tubos PLA | 14.57 | 15.67 | 0.075 | X8-32 | X8-150 | X8-32 | X8-150 | X12-320 | X10-200 | X12-320 | X10-200 | 120.2 | 9.367 |  |
| 3 | tubos PLA | 15.67 | 15.67 | 0 | X8-32 | X8-150 | X8-32 | X8-150 | X12-320 | X10-200 | X12-320 | X10-200 | 113.5 | 8.823 |  |

| joint | model | mass | peak | nominal | speed | req_peak | req_nominal | req_speed | feasible | binding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 29.5 | 7.3 | 200.4 | True | peak torque |
| fr_rr2 | X8-150 19,612:1 | 1.3 | 120 | 43 | 158 | 64.8 | 9.1 | 143.4 | True | speed |
| fl_rr1 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 29.5 | 7.3 | 200.4 | True | peak torque |
| fl_rr2 | X8-150 19,612:1 | 1.3 | 120 | 43 | 158 | 64.8 | 9.1 | 143.4 | True | speed |
| br_rr1 | X12-320 20:1 | 2.4 | 320 | 85 | 125 | 234.7 | 49.6 | 31.8 | True | peak torque |
| br_rr2 | X10-200 20:1 | 1.6 | 170 | 60 | 80 | 164.2 | 29.6 | 75.1 | True | peak torque |
| bl_rr1 | X12-320 20:1 | 2.4 | 320 | 85 | 125 | 234.7 | 49.6 | 31.8 | True | peak torque |
| bl_rr2 | X10-200 20:1 | 1.6 | 170 | 60 | 80 | 164.2 | 29.6 | 75.1 | True | peak torque |

**17-37-28**: muestras alcanzables 100.0%; masa final 12.49 kg (convergió); |det G| mín por pata [1.047, 1.367, 0.226, 0.225]

Demanda a 6 kg (modelo entrenado, sin motores):

| index | |tau|max | |tau|p99.9 | tau_RMS | |w|max rpm | |w|p99.9 rpm | |w|p50 rpm | P mec + [W] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | 11.8 | 11.6 | 3.9 | 228.2 | 222.3 | 25.8 | 21.8 |
| fr_rr2 | 4.3 | 4.2 | 1.6 | 110.1 | 109.6 | 47 | 2.5 |
| fl_rr1 | 7.8 | 7.7 | 3 | 192.5 | 191.4 | 12.6 | 17.9 |
| fl_rr2 | 6.3 | 6.2 | 2.3 | 133.3 | 128.9 | 45.6 | 3.7 |
| br_rr1 | 57.5 | 55.9 | 18.2 | 29.5 | 27.2 | 6.9 | 11 |
| br_rr2 | 42.9 | 42.4 | 10.3 | 72.3 | 71.6 | 18.6 | 15.6 |
| bl_rr1 | 52.5 | 52.2 | 15.9 | 33.3 | 33.1 | 6.7 | 12.5 |
| bl_rr2 | 40.8 | 40.6 | 9.3 | 69.9 | 69.5 | 18 | 12.4 |

| iter | estructura | masa_kg | masa_siguiente_kg | dm | motores | residuo_base_max_pct | residuo_base_medio_pct | infactibles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | tesis | 6.055 | 9.951 | 0.643 | X8-32 | X4-10-L | X8-32 | X4-10-L | X8-150 | X6-60 | X8-150 | X6-60 | 3.961 | 0.212 |  |
| 1 | tubos PLA | 9.951 | 12.03 | 0.209 | X8-32 | X8-32 | X8-32 | X8-32 | X10-200 | X8-150 | X10-200 | X8-150 | 66.12 | 7.354 |  |
| 2 | tubos PLA | 12.03 | 12.49 | 0.038 | X8-32 | X6-50-L | X8-32 | X6-50-L | X10-200 | X8-150 | X10-200 | X8-150 | 72 | 7.908 |  |
| 3 | tubos PLA | 12.49 | 12.49 | 0 | X8-32 | X6-50-L | X8-32 | X6-50-L | X10-200 | X8-150 | X10-200 | X8-150 | 68.33 | 7.811 |  |

| joint | model | mass | peak | nominal | speed | req_peak | req_nominal | req_speed | feasible | binding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 14.7 | 5.3 | 228.2 | True | speed |
| fr_rr2 | X6-50-L 19,612:1 | 0.8 | 45 | 20 | 176 | 40.4 | 6.5 | 133.3 | True | peak torque |
| fl_rr1 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 14.7 | 5.3 | 228.2 | True | speed |
| fl_rr2 | X6-50-L 19,612:1 | 0.8 | 45 | 20 | 176 | 40.4 | 6.5 | 133.3 | True | peak torque |
| br_rr1 | X10-200 20:1 | 1.6 | 170 | 60 | 80 | 164.9 | 42.9 | 33.3 | True | peak torque |
| br_rr2 | X8-150 19,612:1 | 1.3 | 120 | 43 | 158 | 114 | 25 | 72.3 | True | peak torque |
| bl_rr1 | X10-200 20:1 | 1.6 | 170 | 60 | 80 | 164.9 | 42.9 | 33.3 | True | peak torque |
| bl_rr2 | X8-150 19,612:1 | 1.3 | 120 | 43 | 158 | 114 | 25 | 72.3 | True | peak torque |

## w_torque 10

| leg | l1 | l2 | l3 | l4 | dx | dy | f1 | f2 | a3_deg | rr1_branch | extended_range_pct | torque_amplification | gait_reached_pct | gait_no_overlap_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FR | 0.0101 | 0.1025 | 0.0438 | 0.1079 | 0.0344 | 0.0512 | 0.4 | 0.3 | -134.1 | 1 | 70.41 | 0.6191 | 100 | 100 |
| BR | 0.0218 | 0.0791 | 0.0303 | 0.2599 | 0.0365 | 0.0351 | 0.3 | 0.3 | -55.89 | 1 | 64.5 | 0.7239 | 100 | 100 |

**20-50-08**: muestras alcanzables 95.9%; masa final 15.81 kg (convergió); |det G| mín por pata [1.393, 1.369, 1.124, 0.994]

Demanda a 6 kg (modelo entrenado, sin motores):

| index | |tau|max | |tau|p99.9 | tau_RMS | |w|max rpm | |w|p99.9 rpm | |w|p50 rpm | P mec + [W] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | 8 | 7.7 | 2.7 | 5588 | 1097 | 21.9 | 19.1 |
| fr_rr2 | 9.1 | 8.5 | 2.2 | 121.3 | 119.4 | 42.4 | 4.3 |
| fl_rr1 | 8.9 | 8.3 | 3.1 | 260 | 254.9 | 18.3 | 20.5 |
| fl_rr2 | 10.8 | 10.6 | 2.9 | 141.7 | 141.3 | 43.7 | 4.7 |
| br_rr1 | 18.7 | 17.6 | 4.2 | 94.2 | 89.5 | 20 | 11.3 |
| br_rr2 | 16.7 | 16.1 | 3.9 | 118.6 | 118 | 37.2 | 9.7 |
| bl_rr1 | 23.6 | 20.8 | 4.6 | 91.4 | 90 | 15.7 | 10.2 |
| bl_rr2 | 19 | 18.6 | 4 | 110.4 | 109.4 | 33.3 | 8.1 |

| iter | estructura | masa_kg | masa_siguiente_kg | dm | motores | residuo_base_max_pct | residuo_base_medio_pct | infactibles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | tesis | 6.055 | 13.81 | 1.281 | X15-450 | X8-32 | X15-450 | X8-32 | X4-36 | X8-32 | X4-36 | X8-32 | 4.914 | 0.217 | fr_rr1,fl_rr1 |
| 1 | tubos PLA | 13.81 | 15.19 | 0.1 | X15-450 | X6-50-L | X15-450 | X6-50-L | X6-40 | X6-50-L | X6-40 | X6-50-L | 83.57 | 8.844 | fr_rr1,fl_rr1 |
| 2 | tubos PLA | 15.19 | 15.73 | 0.036 | X15-450 | X6-60 | X15-450 | X6-60 | X6-50-L | X6-60 | X6-50-L | X6-60 | 85.41 | 8.502 | fr_rr1,fl_rr1 |
| 3 | tubos PLA | 15.73 | 15.81 | 0.005 | X15-450 | X6-60 | X15-450 | X6-60 | X6-60 | X6-60 | X6-60 | X6-60 | 85.99 | 8.306 | fr_rr1,fl_rr1 |
| 4 | tubos PLA | 15.81 | 15.81 | 0 | X15-450 | X6-60 | X15-450 | X6-60 | X6-60 | X6-60 | X6-60 | X6-60 | 86.07 | 8.269 | fr_rr1,fl_rr1 |

| joint | model | mass | peak | nominal | speed | req_peak | req_nominal | req_speed | feasible | binding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 27.8 | 6.8 | 5588 | False | speed |
| fr_rr2 | X6-60 19,612:1 | 0.8 | 60 | 20 | 176 | 47.5 | 10.8 | 141.7 | True | speed |
| fl_rr1 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 27.8 | 6.8 | 5588 | False | speed |
| fl_rr2 | X6-60 19,612:1 | 0.8 | 60 | 20 | 176 | 47.5 | 10.8 | 141.7 | True | speed |
| br_rr1 | X6-60 19,612:1 | 0.8 | 60 | 20 | 176 | 46.8 | 8.7 | 94.2 | True | peak torque |
| br_rr2 | X6-60 19,612:1 | 0.8 | 60 | 20 | 176 | 48.5 | 9.8 | 118.6 | True | peak torque |
| bl_rr1 | X6-60 19,612:1 | 0.8 | 60 | 20 | 176 | 46.8 | 8.7 | 94.2 | True | peak torque |
| bl_rr2 | X6-60 19,612:1 | 0.8 | 60 | 20 | 176 | 48.5 | 9.8 | 118.6 | True | peak torque |

**17-37-28**: muestras alcanzables 88.6%; masa final 15.65 kg (convergió); |det G| mín por pata [1.314, 1.651, 1.069, 1.066]

Demanda a 6 kg (modelo entrenado, sin motores):

| index | |tau|max | |tau|p99.9 | tau_RMS | |w|max rpm | |w|p99.9 rpm | |w|p50 rpm | P mec + [W] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | 9.5 | 9.3 | 3.1 | 5264 | 1278 | 31.6 | 22 |
| fr_rr2 | 4.4 | 4.3 | 1.7 | 108.7 | 108.2 | 45.3 | 2.7 |
| fl_rr1 | 5.6 | 5.5 | 2.2 | 3189 | 1282 | 15 | 18.9 |
| fl_rr2 | 6.4 | 6.3 | 2.3 | 131.6 | 127.3 | 46.1 | 4.1 |
| br_rr1 | 17.7 | 17.5 | 4.3 | 85.7 | 76.8 | 18.6 | 9.5 |
| br_rr2 | 14.4 | 14.3 | 4 | 127.5 | 127.3 | 37.5 | 13 |
| bl_rr1 | 20.1 | 19.7 | 4.2 | 93 | 91.8 | 16.7 | 11.3 |
| bl_rr2 | 15.4 | 15.3 | 3.8 | 120.8 | 117.4 | 35.1 | 10.2 |

| iter | estructura | masa_kg | masa_siguiente_kg | dm | motores | residuo_base_max_pct | residuo_base_medio_pct | infactibles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | tesis | 6.055 | 13.37 | 1.208 | X15-450 | X4-10-L | X15-450 | X4-10-L | X4-36 | X8-32 | X4-36 | X8-32 | 3.961 | 0.212 | fr_rr1,fl_rr1 |
| 1 | tubos PLA | 13.37 | 14.27 | 0.067 | X15-450 | X8-32 | X15-450 | X8-32 | X4-36 | X6-50-L | X4-36 | X6-50-L | 65.67 | 8.139 | fr_rr1,fl_rr1 |
| 2 | tubos PLA | 14.27 | 15.57 | 0.091 | X15-450 | X6-50-L | X15-450 | X6-50-L | X6-50-L | X6-50-L | X6-50-L | X6-50-L | 66.27 | 8.171 | fr_rr1,fl_rr1 |
| 3 | tubos PLA | 15.57 | 15.65 | 0.005 | X15-450 | X6-50-L | X15-450 | X6-50-L | X6-60 | X6-50-L | X6-60 | X6-50-L | 66.83 | 8.135 | fr_rr1,fl_rr1 |
| 4 | tubos PLA | 15.65 | 15.65 | 0 | X15-450 | X6-50-L | X15-450 | X6-50-L | X6-60 | X6-50-L | X6-60 | X6-50-L | 66.83 | 8.124 | fr_rr1,fl_rr1 |

| joint | model | mass | peak | nominal | speed | req_peak | req_nominal | req_speed | feasible | binding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 13.9 | 4.8 | 5264 | False | speed |
| fr_rr2 | X6-50-L 19,612:1 | 0.8 | 45 | 20 | 176 | 35.2 | 8 | 131.6 | True | peak torque |
| fl_rr1 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 13.9 | 4.8 | 5264 | False | speed |
| fl_rr2 | X6-50-L 19,612:1 | 0.8 | 45 | 20 | 176 | 35.2 | 8 | 131.6 | True | peak torque |
| br_rr1 | X6-60 19,612:1 | 0.8 | 60 | 20 | 176 | 46.3 | 7.6 | 93 | True | peak torque |
| br_rr2 | X6-50-L 19,612:1 | 0.8 | 45 | 20 | 176 | 41.6 | 9.6 | 127.5 | True | peak torque |
| bl_rr1 | X6-60 19,612:1 | 0.8 | 60 | 20 | 176 | 46.3 | 7.6 | 93 | True | peak torque |
| bl_rr2 | X6-50-L 19,612:1 | 0.8 | 45 | 20 | 176 | 41.6 | 9.6 | 127.5 | True | peak torque |

## w_torque 20

| leg | l1 | l2 | l3 | l4 | dx | dy | f1 | f2 | a3_deg | rr1_branch | extended_range_pct | torque_amplification | gait_reached_pct | gait_no_overlap_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FR | 0.011 | 0.131 | 0.0724 | 0.1052 | 0.0341 | 0.0703 | 0.5 | 0.5 | -133.7 | 1 | 56.21 | 0.571 | 100 | 100 |
| BR | 0.0192 | 0.1169 | 0.0421 | 0.277 | 0.035 | 0.0379 | 0.5 | 0.5 | -58.27 | 1 | 43.2 | 0.615 | 100 | 100 |

**20-50-08**: muestras alcanzables 68.0%; masa final 14.73 kg (convergió); |det G| mín por pata [2.128, 2.013, 1.679, 1.584]

Demanda a 6 kg (modelo entrenado, sin motores):

| index | |tau|max | |tau|p99.9 | tau_RMS | |w|max rpm | |w|p99.9 rpm | |w|p50 rpm | P mec + [W] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | 3.3 | 3.2 | 1.2 | 3492 | 1623 | 24.5 | 10 |
| fr_rr2 | 9 | 8.6 | 1.9 | 95.6 | 94.9 | 31.6 | 1.6 |
| fl_rr1 | 4.6 | 4.5 | 1.7 | 4884 | 1392 | 20.1 | 14.5 |
| fl_rr2 | 10.7 | 10.5 | 2.4 | 134.8 | 133 | 34.4 | 4.4 |
| br_rr1 | 14.3 | 13.5 | 3 | 88.9 | 81.8 | 17.3 | 6.9 |
| br_rr2 | 14.6 | 14.2 | 3.8 | 133.9 | 133.3 | 36.2 | 12.2 |
| bl_rr1 | 19.4 | 17.3 | 3.2 | 87.4 | 84.7 | 16 | 6.7 |
| bl_rr2 | 16.6 | 16.3 | 3.9 | 124.7 | 123.9 | 25.3 | 10 |

| iter | estructura | masa_kg | masa_siguiente_kg | dm | motores | residuo_base_max_pct | residuo_base_medio_pct | infactibles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | tesis | 6.055 | 13.81 | 1.281 | X15-450 | X8-32 | X15-450 | X8-32 | X4-36 | X8-32 | X4-36 | X8-32 | 4.914 | 0.217 | fr_rr1,fl_rr1 |
| 1 | tubos PLA | 13.81 | 14.73 | 0.067 | X15-450 | X6-50-L | X15-450 | X6-50-L | X4-36 | X6-50-L | X4-36 | X6-50-L | 83.57 | 8.844 | fr_rr1,fl_rr1 |
| 2 | tubos PLA | 14.73 | 14.73 | 0 | X15-450 | X6-50-L | X15-450 | X6-50-L | X4-36 | X6-50-L | X4-36 | X6-50-L | 85.46 | 8.804 | fr_rr1,fl_rr1 |

| joint | model | mass | peak | nominal | speed | req_peak | req_nominal | req_speed | feasible | binding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 10.7 | 2.9 | 4884 | False | speed |
| fr_rr2 | X6-50-L 19,612:1 | 0.8 | 45 | 20 | 176 | 35.5 | 6.6 | 134.8 | True | peak torque |
| fl_rr1 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 10.7 | 2.9 | 4884 | False | speed |
| fl_rr2 | X6-50-L 19,612:1 | 0.8 | 45 | 20 | 176 | 35.5 | 6.6 | 134.8 | True | peak torque |
| br_rr1 | X4-36 36:1 | 0.4 | 34 | 10.5 | 111 | 29.4 | 4.1 | 88.9 | True | peak torque |
| br_rr2 | X6-50-L 19,612:1 | 0.8 | 45 | 20 | 176 | 38.7 | 9.1 | 133.9 | True | peak torque |
| bl_rr1 | X4-36 36:1 | 0.4 | 34 | 10.5 | 111 | 29.4 | 4.1 | 88.9 | True | peak torque |
| bl_rr2 | X6-50-L 19,612:1 | 0.8 | 45 | 20 | 176 | 38.7 | 9.1 | 133.9 | True | peak torque |

**17-37-28**: muestras alcanzables 61.3%; masa final 13.89 kg (convergió); |det G| mín por pata [2.269, 2.369, 1.667, 1.65]

Demanda a 6 kg (modelo entrenado, sin motores):

| index | |tau|max | |tau|p99.9 | tau_RMS | |w|max rpm | |w|p99.9 rpm | |w|p50 rpm | P mec + [W] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | 4.6 | 4.5 | 1.3 | 1.277e+04 | 2907 | 30.5 | 10.3 |
| fr_rr2 | 4.4 | 4.3 | 1.6 | 88.9 | 88.5 | 31.3 | 1.5 |
| fl_rr1 | 2.4 | 2.4 | 0.9 | 3390 | 1610 | 19.9 | 9.4 |
| fl_rr2 | 3.9 | 3.8 | 1.5 | 107.2 | 105.9 | 38.7 | 1.8 |
| br_rr1 | 7 | 6.9 | 2.6 | 76.5 | 76.2 | 18.3 | 6.5 |
| br_rr2 | 12.6 | 12.5 | 3.6 | 144.2 | 144 | 34.3 | 14.1 |
| bl_rr1 | 15.4 | 14.9 | 3.2 | 104.5 | 95.5 | 17.4 | 8.4 |
| bl_rr2 | 13.4 | 13.3 | 3.6 | 134.9 | 131.3 | 31.4 | 12.4 |

| iter | estructura | masa_kg | masa_siguiente_kg | dm | motores | residuo_base_max_pct | residuo_base_medio_pct | infactibles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | tesis | 6.055 | 13.23 | 1.185 | X15-450 | X2-7 | X15-450 | X2-7 | X4-36 | X8-32 | X4-36 | X8-32 | 3.961 | 0.212 | fr_rr1,fl_rr1 |
| 1 | tubos PLA | 13.23 | 13.89 | 0.05 | X15-450 | X4-36 | X15-450 | X4-36 | X4-36 | X6-50-L | X4-36 | X6-50-L | 65.47 | 8.096 | fr_rr1,fl_rr1 |
| 2 | tubos PLA | 13.89 | 13.89 | 0 | X15-450 | X4-36 | X15-450 | X4-36 | X4-36 | X6-50-L | X4-36 | X6-50-L | 65.75 | 8.067 | fr_rr1,fl_rr1 |

| joint | model | mass | peak | nominal | speed | req_peak | req_nominal | req_speed | feasible | binding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 7.1 | 2.1 | 1.277e+04 | False | speed |
| fr_rr2 | X4-36 36:1 | 0.4 | 34 | 10.5 | 111 | 18.8 | 5.1 | 107.2 | True | speed |
| fl_rr1 | X15-450 20.25:1 | 3.5 | 450 | 145 | 108 | 7.1 | 2.1 | 1.277e+04 | False | speed |
| fl_rr2 | X4-36 36:1 | 0.4 | 34 | 10.5 | 111 | 18.8 | 5.1 | 107.2 | True | speed |
| br_rr1 | X4-36 36:1 | 0.4 | 34 | 10.5 | 111 | 17.8 | 3.3 | 104.5 | True | speed |
| br_rr2 | X6-50-L 19,612:1 | 0.8 | 45 | 20 | 176 | 32.2 | 8.4 | 144.2 | True | speed |
| bl_rr1 | X4-36 36:1 | 0.4 | 34 | 10.5 | 111 | 17.8 | 3.3 | 104.5 | True | speed |
| bl_rr2 | X6-50-L 19,612:1 | 0.8 | 45 | 20 | 176 | 32.2 | 8.4 | 144.2 | True | speed |

## combo 5:20

| leg | l1 | l2 | l3 | l4 | dx | dy | f1 | f2 | a3_deg | rr1_branch | extended_range_pct | torque_amplification | gait_reached_pct | gait_no_overlap_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FR | 0.013 | 0.1077 | 0.0572 | 0.1074 | 0.0342 | 0.042 | 0.5 | 0.4 | -135.1 | 1 | 75.74 | 0.6462 | 100 | 100 |
| BR | 0.0192 | 0.1169 | 0.0421 | 0.277 | 0.035 | 0.0379 | 0.5 | 0.5 | -58.27 | 1 | 43.2 | 0.615 | 100 | 100 |

**20-50-08**: muestras alcanzables 100.0%; masa final 7.91 kg (convergió); |det G| mín por pata [1.14, 1.077, 1.679, 1.584]

Demanda a 6 kg (modelo entrenado, sin motores):

| index | |tau|max | |tau|p99.9 | tau_RMS | |w|max rpm | |w|p99.9 rpm | |w|p50 rpm | P mec + [W] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | 10 | 9.7 | 3.5 | 200.4 | 197.1 | 19.5 | 19.7 |
| fr_rr2 | 9 | 8.3 | 2.2 | 122.8 | 120.9 | 43.2 | 4.4 |
| fl_rr1 | 13.7 | 12.2 | 4.2 | 184.9 | 181.4 | 13.6 | 20 |
| fl_rr2 | 10.6 | 10.3 | 2.9 | 143.4 | 143.1 | 44.5 | 5.1 |
| br_rr1 | 14.3 | 13.4 | 3.8 | 100.6 | 99.2 | 24.1 | 11.6 |
| br_rr2 | 14.6 | 14.1 | 3.3 | 133.9 | 133 | 44.1 | 9.3 |
| bl_rr1 | 19.4 | 16.8 | 3.8 | 106.8 | 105.2 | 19.3 | 10.3 |
| bl_rr2 | 16.6 | 16.2 | 3.4 | 124.7 | 123.8 | 38.9 | 7.8 |

| iter | estructura | masa_kg | masa_siguiente_kg | dm | motores | residuo_base_max_pct | residuo_base_medio_pct | infactibles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | tesis | 6.055 | 7.911 | 0.307 | X8-32 | X8-32 | X8-32 | X8-32 | X4-36 | X8-32 | X4-36 | X8-32 | 4.914 | 0.217 |  |
| 1 | tubos PLA | 7.911 | 7.911 | 0 | X8-32 | X8-32 | X8-32 | X8-32 | X4-36 | X8-32 | X4-36 | X8-32 | 71.37 | 5.961 |  |

| joint | model | mass | peak | nominal | speed | req_peak | req_nominal | req_speed | feasible | binding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 20.5 | 5.5 | 200.4 | True | speed |
| fr_rr2 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 21.6 | 4.7 | 143.4 | True | peak torque |
| fl_rr1 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 20.5 | 5.5 | 200.4 | True | speed |
| fl_rr2 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 21.6 | 4.7 | 143.4 | True | peak torque |
| br_rr1 | X4-36 36:1 | 0.4 | 34 | 10.5 | 111 | 24.4 | 5.3 | 106.8 | True | speed |
| br_rr2 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 23.6 | 4.9 | 133.9 | True | peak torque |
| bl_rr1 | X4-36 36:1 | 0.4 | 34 | 10.5 | 111 | 24.4 | 5.3 | 106.8 | True | speed |
| bl_rr2 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 23.6 | 4.9 | 133.9 | True | peak torque |

**17-37-28**: muestras alcanzables 100.0%; masa final 8.29 kg (convergió); |det G| mín por pata [1.047, 1.367, 1.667, 1.65]

Demanda a 6 kg (modelo entrenado, sin motores):

| index | |tau|max | |tau|p99.9 | tau_RMS | |w|max rpm | |w|p99.9 rpm | |w|p50 rpm | P mec + [W] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | 11.8 | 11.6 | 3.9 | 228.2 | 222.3 | 25.8 | 21.8 |
| fr_rr2 | 4.3 | 4.2 | 1.6 | 110.1 | 109.6 | 47 | 2.5 |
| fl_rr1 | 7.8 | 7.7 | 3 | 192.5 | 191.4 | 12.6 | 17.9 |
| fl_rr2 | 6.3 | 6.2 | 2.3 | 133.3 | 128.9 | 45.6 | 3.7 |
| br_rr1 | 13.9 | 13.8 | 3.9 | 99 | 92.1 | 24.2 | 12 |
| br_rr2 | 12.6 | 12.5 | 3.3 | 144.8 | 144.1 | 42.3 | 11.3 |
| bl_rr1 | 15.4 | 15.2 | 3.5 | 114.8 | 113.3 | 24.4 | 12.6 |
| bl_rr2 | 13.4 | 13.3 | 3.1 | 134.9 | 130.9 | 42.6 | 9.2 |

| iter | estructura | masa_kg | masa_siguiente_kg | dm | motores | residuo_base_max_pct | residuo_base_medio_pct | infactibles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | tesis | 6.055 | 7.851 | 0.297 | X8-32 | X4-10-L | X8-32 | X4-10-L | X8-32 | X8-32 | X8-32 | X8-32 | 3.961 | 0.212 |  |
| 1 | tubos PLA | 7.851 | 8.291 | 0.056 | X8-32 | X8-32 | X8-32 | X8-32 | X8-32 | X8-32 | X8-32 | X8-32 | 50.51 | 6.098 |  |
| 2 | tubos PLA | 8.291 | 8.291 | 0 | X8-32 | X8-32 | X8-32 | X8-32 | X8-32 | X8-32 | X8-32 | X8-32 | 52.34 | 6.182 |  |

| joint | model | mass | peak | nominal | speed | req_peak | req_nominal | req_speed | feasible | binding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 12.4 | 4.8 | 228.2 | True | speed |
| fr_rr2 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 17.1 | 4.1 | 133.3 | True | peak torque |
| fl_rr1 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 12.4 | 4.8 | 228.2 | True | speed |
| fl_rr2 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 17.1 | 4.1 | 133.3 | True | peak torque |
| br_rr1 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 25.5 | 5.8 | 114.8 | True | peak torque |
| br_rr2 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 21.8 | 5.2 | 144.8 | True | peak torque |
| bl_rr1 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 25.5 | 5.8 | 114.8 | True | peak torque |
| bl_rr2 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 21.8 | 5.2 | 144.8 | True | peak torque |

## combo 5:10

| leg | l1 | l2 | l3 | l4 | dx | dy | f1 | f2 | a3_deg | rr1_branch | extended_range_pct | torque_amplification | gait_reached_pct | gait_no_overlap_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FR | 0.013 | 0.1077 | 0.0572 | 0.1074 | 0.0342 | 0.042 | 0.5 | 0.4 | -135.1 | 1 | 75.74 | 0.6462 | 100 | 100 |
| BR | 0.0218 | 0.0791 | 0.0303 | 0.2599 | 0.0365 | 0.0351 | 0.3 | 0.3 | -55.89 | 1 | 64.5 | 0.7239 | 100 | 100 |

**20-50-08**: muestras alcanzables 100.0%; masa final 7.91 kg (convergió); |det G| mín por pata [1.14, 1.077, 1.124, 0.994]

Demanda a 6 kg (modelo entrenado, sin motores):

| index | |tau|max | |tau|p99.9 | tau_RMS | |w|max rpm | |w|p99.9 rpm | |w|p50 rpm | P mec + [W] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | 10 | 9.7 | 3.5 | 200.4 | 197.1 | 19.5 | 19.7 |
| fr_rr2 | 9 | 8.3 | 2.2 | 122.8 | 120.9 | 43.2 | 4.4 |
| fl_rr1 | 13.7 | 12.2 | 4.2 | 184.9 | 181.4 | 13.6 | 20 |
| fl_rr2 | 10.6 | 10.3 | 2.9 | 143.4 | 143.1 | 44.5 | 5.1 |
| br_rr1 | 18.7 | 17.6 | 4.4 | 94.2 | 89.5 | 20.6 | 11.5 |
| br_rr2 | 16.7 | 16.1 | 3.8 | 118.6 | 118 | 38.3 | 9.5 |
| bl_rr1 | 23.6 | 20.7 | 4.5 | 91.4 | 90 | 16.5 | 10.1 |
| bl_rr2 | 19 | 18.6 | 3.9 | 110.4 | 109.4 | 34.2 | 7.9 |

| iter | estructura | masa_kg | masa_siguiente_kg | dm | motores | residuo_base_max_pct | residuo_base_medio_pct | infactibles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | tesis | 6.055 | 7.911 | 0.307 | X8-32 | X8-32 | X8-32 | X8-32 | X4-36 | X8-32 | X4-36 | X8-32 | 4.914 | 0.217 |  |
| 1 | tubos PLA | 7.911 | 7.911 | 0 | X8-32 | X8-32 | X8-32 | X8-32 | X4-36 | X8-32 | X4-36 | X8-32 | 71.37 | 5.961 |  |

| joint | model | mass | peak | nominal | speed | req_peak | req_nominal | req_speed | feasible | binding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 20.5 | 5.5 | 200.4 | True | speed |
| fr_rr2 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 21.6 | 4.7 | 143.4 | True | peak torque |
| fl_rr1 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 20.5 | 5.5 | 200.4 | True | speed |
| fl_rr2 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 21.6 | 4.7 | 143.4 | True | peak torque |
| br_rr1 | X4-36 36:1 | 0.4 | 34 | 10.5 | 111 | 31.8 | 6.2 | 94.2 | True | peak torque |
| br_rr2 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 27 | 5.7 | 118.6 | True | peak torque |
| bl_rr1 | X4-36 36:1 | 0.4 | 34 | 10.5 | 111 | 31.8 | 6.2 | 94.2 | True | peak torque |
| bl_rr2 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 27 | 5.7 | 118.6 | True | peak torque |

**17-37-28**: muestras alcanzables 100.0%; masa final 7.91 kg (convergió); |det G| mín por pata [1.047, 1.367, 1.069, 1.066]

Demanda a 6 kg (modelo entrenado, sin motores):

| index | |tau|max | |tau|p99.9 | tau_RMS | |w|max rpm | |w|p99.9 rpm | |w|p50 rpm | P mec + [W] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | 11.8 | 11.6 | 3.9 | 228.2 | 222.3 | 25.8 | 21.8 |
| fr_rr2 | 4.3 | 4.2 | 1.6 | 110.1 | 109.6 | 47 | 2.5 |
| fl_rr1 | 7.8 | 7.7 | 3 | 192.5 | 191.4 | 12.6 | 17.9 |
| fl_rr2 | 6.3 | 6.2 | 2.3 | 133.3 | 128.9 | 45.6 | 3.7 |
| br_rr1 | 17.7 | 17.5 | 4.6 | 85.7 | 77.8 | 20.4 | 11.7 |
| br_rr2 | 14.4 | 14.3 | 3.8 | 131.2 | 130.7 | 37.6 | 11.6 |
| bl_rr1 | 20.1 | 19.7 | 4.2 | 104.5 | 101.3 | 21.6 | 12.4 |
| bl_rr2 | 15.4 | 15.2 | 3.6 | 120.8 | 117.4 | 38.5 | 9.4 |

| iter | estructura | masa_kg | masa_siguiente_kg | dm | motores | residuo_base_max_pct | residuo_base_medio_pct | infactibles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | tesis | 6.055 | 7.471 | 0.234 | X8-32 | X4-10-L | X8-32 | X4-10-L | X4-36 | X8-32 | X4-36 | X8-32 | 3.961 | 0.212 |  |
| 1 | tubos PLA | 7.471 | 7.911 | 0.059 | X8-32 | X8-32 | X8-32 | X8-32 | X4-36 | X8-32 | X4-36 | X8-32 | 49.69 | 5.864 |  |
| 2 | tubos PLA | 7.911 | 7.911 | 0 | X8-32 | X8-32 | X8-32 | X8-32 | X4-36 | X8-32 | X4-36 | X8-32 | 51.65 | 6.011 |  |

| joint | model | mass | peak | nominal | speed | req_peak | req_nominal | req_speed | feasible | binding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fr_rr1 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 12.2 | 4.8 | 228.2 | True | speed |
| fr_rr2 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 16.6 | 4 | 133.3 | True | peak torque |
| fl_rr1 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 12.2 | 4.8 | 228.2 | True | speed |
| fl_rr2 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 16.6 | 4 | 133.3 | True | peak torque |
| br_rr1 | X4-36 36:1 | 0.4 | 34 | 10.5 | 111 | 31.2 | 6.6 | 104.5 | True | speed |
| br_rr2 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 23.6 | 5.7 | 131.2 | True | peak torque |
| bl_rr1 | X4-36 36:1 | 0.4 | 34 | 10.5 | 111 | 31.2 | 6.6 | 104.5 | True | speed |
| bl_rr2 | X8-32 9:1 | 0.6 | 32 | 8 | 277 | 23.6 | 5.7 | 131.2 | True | peak torque |
