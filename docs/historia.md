# Historia del proyecto

Qué se hizo, en qué orden y por qué. El detalle técnico de cada cambio está en los change logs
(`simulacion/seneca_loco/CLAUDE.md` → *Change Log*, y `simulacion/loco-mujoco-seneca/SENECA_LOCAL_CHANGES.md`);
este documento es el resumen para orientarse.

---

## Punto de partida (hasta junio de 2026)

**Tesis de Nicolás Andrade Manrique** (Uniandes, junio 2026): modelo MuJoCo de SenecaBot con patas RRR
(cadera, rodilla, tobillo), pipeline MOCAP de una oveja → trayectoria de referencia, y entrenamiento por
imitación estilo DeepMimic con PPO en JAX sobre un fork de LocoMuJoCo. Es lo que hoy está en
`simulacion/seneca_loco/` y `simulacion/loco-mujoco-seneca/`. Su mejor agente caminaba a la velocidad de la oveja
pero con **microsaltos** (hasta 3 toques del pie por ciclo).

## Continuación (desde septiembre de 2026)

El trabajo de Carlos Andrés Tovar avanzó en dos repositorios en paralelo, que aquí se unieron:

- **Simulación** (antes `Definicion-Senecabot`, hoy `simulacion/`).
- **Robot físico** (antes `Senecabot_mini`, hoy `hardware/`).

### Cronología

| Fecha | Parte | Qué se hizo |
|---|---|---|
| 09-24 | hardware | Control de los 12 servos con ESP32 + PCA9685 y medición de corriente con INA219. Se confirma a mano que las patas delanteras y traseras están montadas en espejo (`JOINT_SIGN`). |
| 09-26 | simulación | Arreglo de la caminata scripted (columnas `*_knee_angle`). |
| 09-27 | simulación | **Diagnóstico de los microsaltos**: la referencia avanzaba a 1.40 m/s (velocidad de la oveja), unas 7 veces más de lo que las patas del robot pueden empujar sin deslizar (~0.2 m/s). Se añadieron una velocidad de referencia sin deslizamiento, una recompensa por patrón de contacto y penalizaciones de suavidad. |
| 09-27 | simulación | **Bug de reinicio de MJWarp** arreglado: un entorno con NaN quedaba atascado y hundía la curva de entrenamiento. |
| 09-27 | simulación | Dos agentes de 100 M pasos sin microsaltos: **v0218** (0.21 m/s) y **v140** (1.39 m/s). |
| 09-27 | simulación | **`geometry_opt`**: dinámica inversa sobre la marcha grabada → selección de motores MyActuator → dimensionamiento de eslabones como tubos de PLA/PETG. |
| 09-29 | simulación | **Pendientes**: v140 se cae desde +25° de subida y en −35°. Tras un ajuste fino con recompensa de tarea, camina sin caídas de −35° a +30°. |
| 10-06 | simulación | Los microsaltos traseros que quedaban en v140 vienen de la referencia (apoyo trasero con doble bajada), no del agente. |
| 10-24 | hardware | **Transmisión por paralelogramos**: todos los motores en el torso; se calculan los ángulos de motor del ciclo de marcha. Se verifica que los CSV de marcha son exactamente el `qpos` de la simulación. |
| sin fecha | hardware | Notebooks `Mecanismo*.ipynb`: exploración de una pata con dos mecanismos de barras RR. `MecanismoV2.ipynb` se portó luego a `simulacion/geometry_opt/linkage.py`. |
| 11-03 → 11-04 | simulación | **Rediseño de la pata a RR** (frente activo): sin muslo ni cadera; rodilla y tobillo movidos desde el torso por dos mecanismos de barras. Mecanismo dimensionado, modelo MuJoCo generado, entorno `SenecaBotRR` y agentes entrenados. Elegido: `trained_agents_rr/2026-11-04/17-37-28`. |
| 11-06 | hardware | Seguimiento de trayectoria con el motor MyActuator (registro `track_fr_hip_motor_20261106_*`) y señales de identificación de sistema (`sysid/`) grabadas. |
| 11-10 | hardware | **Identificación del MyActuator** (`hardware/myactuator_esp32/sysid/visualizar_sysid.ipynb`): se elige el modo 0x400 y el modelo de 1.er orden G(s) = 1.013 / (0.0146 s + 1) · e^(−0.005 s), ajuste 86–90 %. |
| 11-10 | — | Los dos repositorios se fusionan en este (`Tesis-Senecabot`), con su historial. |
| 11-11 | simulación | Fine-tune del agente RR elegido con **control por posición a través de la G(s) del MyActuator** (`conf_rr_finetune_tf.yaml`, `TFPDControl`): la red comanda el ángulo de cada manivela, que pasa por G(s) y un PD saturado al par del motor. Con la capa de salida en cero, dos corridas caminaron hacia atrás (−0.34 m/s); con la capa ajustada a la marcha de 17-37-28 y un rango de manivela amplio, **`trained_agents_rr/2026-11-11/20-50-08`**: 1.125 m/s, 0 caídas, RMS 8.3°. |
| 11-11 | simulación | **Análisis de par y energía con las curvas MyActuator** (`simulacion/analisis/energia_rr/energia_rr.ipynb`): 8 × X4-36 no alcanza (térmico, pico y velocidad); con `geometry_opt` las RR 2 tienen motor (X6-50-L / X8-150), pero **ninguno del catálogo da la velocidad de las RR 1 (200–316 rpm)**. Motores: 7.9 kg; el agente no camina con esa masa sin reentrenar. El amortiguamiento de manivelas heredado en el XML se lleva el 61 % de la potencia. |
| 11-12 | simulación | **Dimensionamiento RR al estilo RRR** (`simulacion/analisis/dimensionamiento_rr/`): los agentes RR llevan la manivela RR 1 en la rama de codo de diseño solo el 3–31 % del tiempo (cruzan el punto muerto; de ahí las 200–317 rpm). Por la rama de diseño las manivelas irían a 36–134 rpm, pero el mecanismo trasero multiplica el par de la rodilla 2.5–4× (60–70 N·m a 6 kg); con la masa de los motores el lazo converge a 18.7 kg (X8-150 delante, X12-320 detrás) frente a 9.7 kg del RRR. |
| 11-12 | simulación | **Mecanismo RR rediseñado para par** (`simulacion/analisis/dimensionamiento_rr/redisenar_mecanismo.py`): con más peso al término de par de `linkage.py` y los pares de la marcha RR, delantero w=5 + trasero w=10 (`results/mecanismo/linkage_combo_5_10.csv`) baja el par de las manivelas a 11–24 N·m a 6 kg (antes 23–69) y el lazo de masas converge a **7.9 kg** con X8-32 ×6 y X4-36 ×2 (antes 18.7 kg). Las manivelas giran más (94–228 rpm). Pendiente: XML con este mecanismo, topes de codo y reentrenar. |
| 11-12 | simulación | **Comparación de arquitecturas de transmisión** (`simulacion/analisis/mecanismos_rr/comparacion_mecanismos.ipynb`, sin política, curvas de motor): A rediseñada para par 9.15 kg / 133 W / 33 Wh/km; solo RR principal (motores en rodilla y tobillo) 12.75 kg / 210 W; rodilla directa + 1 RR al metatarso 14.5 kg / 258 W; A actual 15.8 kg, infactible atrás. Con la marcha a la mitad de velocidad, A par queda con 8 × X4-36-L (6.8 kg). |
| 11-12 | catálogo | **Motores descontinuados**: columna `discontinued` en `simulacion/catalogo_myactuator/` (X6-7, X6-40, X8-25, X10-100 = `yes`); `geometry_opt/catalog.load()` y `motores.motores_con_curva()` los excluyen. Comparación de mecanismos rehecha: A par 10.0 kg a 1.13 m/s (el motor 1 delantero queda sin motor vigente, X10-40 infactible al 2 %), 6.8 kg con 8 × X4-36-L a media velocidad. |
| 11-19 → 11-20 | simulación | **Agente A par con G(s) a media velocidad** (0.70 m/s, ciclo 1.27 s). Modelo `senecabot_loco_rr_apar.xml` (solo cambian las barras: mecanismo "A par"). Fine-tune por etapas de fresh-salad-25 (20-50-08): A par a 1.40 m/s (23-08-29: 1.34 m/s, 0 caídas, pero 18 % de acciones saturadas), media velocidad con la referencia estirada ×2 (00-05-50: 0.67 m/s, RMS 9.9°, pasitos de equilibrio) y rango de acción más ancho (02-12-39). Al estirar la referencia se conserva el apoyo corto de la oveja a 1.40 m/s (una sola pata apoyada el 41 % del ciclo); la referencia de **apoyo largo** (`--swing-scale 1.25`: balanceo 1.25× el de 1.40 m/s, apoyo 50–62 %; `simulacion/analisis/referencia_media_velocidad/`) dio **`trained_agents_rr/2026-11-20/02-59-27`**: 0.654 m/s (93 %), 0 caídas, RMS 7.0°, 0.6 % saturado. |
| 11-20 | simulación | **Motores con la marcha del agente A par a 0.70 m/s** (`simulacion/analisis/mecanismos_rr/agente_apar.py`): ya no salen 8 × X4-36-L. Esa cifra venía de la marcha de 20-50-08 con las velocidades × 0.5; el agente real lleva las manivelas RR 2 a 130–147 rpm (X4-36-L: 111) y el lazo de masas converge a 12.3 kg (X6-50-L / X8-150) por la rama de diseño. Con las manivelas como las mueve la política (fuera de la rama de diseño) ningún motor del catálogo sirve. |
| 11-20 | simulación | **Agente A par a 0.70 m/s con los límites del X4-36-L** (modelo de masas de la selección, 6.77 kg: patas de tubo PLA + 8 motores en el torso; `TFPDControl` con envolvente par–velocidad y comando ≤ 600 dps). En dos etapas (solo masas `08-08-25`, luego límites) → **`trained_agents_rr/2026-11-20/09-30-53`**: 0 caídas, 0.51 m/s (72 %), RMS 9.8°, un toque por ciclo en las cuatro patas. Selección con su marcha: por la rama de diseño alcanzan X4-36-L (6.65 kg); con las manivelas como las mueve la política, no: las RR 1 recorren arcos ~2× la rama de diseño y el par RMS (10–19 N·m) supera el nominal del X4-36-L (10.5). |
| 11-20 → 11-21 | simulación | **Agente A par a 0.70 m/s con el X4-36-L, final: `trained_agents_rr/2026-11-21/01-28-15`** (0 caídas, 0.664 m/s = 95 %, RMS 7.4°). Hallazgos en el camino: (1) los lazos del mecanismo se estiraban hasta ~2 cm con el `solref` por defecto de MuJoCo (manivela y tibia acopladas elásticamente; no era un cambio de rama): se generan rígidos con `make_rr_xml --loop-solref`; (2) el término D del PD de `TFPDControl` era inestable con paso de 1 ms y hacía vibrar el rotor (par del motor inflado ~4×): paso de 0.5 ms; (3) los topes de manivela solo servían de apoyo pasivo y se quitaron. Con la marcha final los 8 X4-36-L dan 3–6 N·m RMS (nominal 10.5) y ≤ 100 rpm: en simulación alcanzan, justos en pico en la RR 1 trasera. |
| 11-23 | simulación | **Envolvente conservadora del X4-36-L**: la recta de la simulación partía del vacío de catálogo (111 rpm), pero la curva medida del fabricante (24 V) solo muestra 83 rpm hasta ~17 N·m, y 01-28-15 pasaba de 83 rpm el 2.2 % del tiempo (hasta 101). Fine-tune con tope de 83 rpm (`TFPDControl` `motor_max_rpm`) → **`trained_agents_rr/2026-11-23/15-53-56`, nuevo agente final**: 0 caídas, 0.659 m/s (94 %), RMS 7.25°, par RMS 4.6 N·m, ≤ 89 rpm. Figuras y frames del póster: `simulacion/analisis/poster/`. |
| 11-10 | simulación | Catálogo MyActuator ampliado desde la web del fabricante: dimensiones de 29 motores, curvas características de 19, 6 motores nuevos y fichas PDF (`simulacion/catalogo_myactuator/README.md`). Cambia la selección de `geometry_opt` (aún no regenerada). |

---

## Resultados principales

### Agentes RRR (100 M pasos)

| Política | Velocidad | Microsaltos | Coincidencia de contacto | Masa final (PLA, `geometry_opt`) |
|---|---|---|---|---|
| Referencia original, recompensa original (tesis) | 1.38 m/s | sí (hasta 3 toques por ciclo) | 61 % | — |
| v0218: referencia sin deslizamiento | 0.21 m/s | no (1 toque por ciclo) | 94 % | 8.77 kg |
| v140: referencia 1.40 m/s + nuevas recompensas | 1.39 m/s | no | 93 % | 9.72 kg |

**Motores y eslabones** (`geometry_opt`): las rodillas delanteras son las más exigentes (**X6-60**); el resto usa
**X4-36 / X8-32 / X4-10**. La velocidad articular, más que el torque, decide la mayoría de los motores. Los
eslabones quedan como tubos de ≈Ø15–19 mm con pared de 4 mm (gobierna la flexión).

### Agente RR elegido (`17-37-28`)

0 caídas en 32 × 1000 pasos, 1.156 m/s (82 % de la referencia), RMS de rodilla/tobillo 9.6°, masa total del
modelo 6.06 kg.

### Agente RR con la G(s) del MyActuator (`20-50-08`)

Control por posición (G(s) del modo 0x400 + PD). 0 caídas en 32 × 1000 pasos, 1.125 m/s (80 %), RMS 8.3°. Par y
energía en `simulacion/analisis/energia_rr/`: las manivelas RR 1 se mueven en arcos de 65–120° (la referencia,
14–16°) y piden 200–316 rpm, más de lo que da cualquier motor del catálogo con par suficiente; COT mecánico ≈ 6.9.

### Agente A par con G(s) a media velocidad (`02-59-27`)

Mecanismo "A par" (rediseñado para par), control por posición con G(s), referencia a 0.70 m/s con apoyo largo. 0 caídas en 32 × 1000 pasos, 0.654 m/s (93 %), RMS rodilla/tobillo 7.0°, 0.6 % de acciones saturadas: igual o mejor que 20-50-08 en todas las métricas. Un balanceo principal por ciclo en cada pata; FR/FL rozan el suelo al bajar el pie y BL copia una joroba que la referencia tiene en el apoyo trasero (meseta a ~50 mm).

### Agente A par con el X4-36-L (`15-53-56`, final)

Mecanismo A par con lazos rígidos, modelo de masas de la selección (6.77 kg), límites del X4-36-L (30 N·m, envolvente par–velocidad conservadora: recta de catálogo limitada a los 83 rpm de la curva medida, comando ≤ 600 dps), PD estable (paso 0.5 ms) y referencia de apoyo largo a 0.70 m/s. 0 caídas en 32 × 1000 pasos, 0.659 m/s (94 %), RMS rodilla/tobillo 7.25°. Motores en la simulación: 3.4–5.8 N·m RMS (nominal 10.5), ≤ 89 rpm, la RR 1 trasera en el pico de 30 N·m el 1.8 % del tiempo. Su predecesor `01-28-15` (sin el tope de 83 rpm) daba 0.664 m/s y RMS 7.4°. FL/BR levantan el pie una vez de más por ciclo (~4–5 cm).

### Dónde están los agentes

| Agente | Ruta (`simulacion/seneca_loco/artifacts/…`) | ¿En el repo? |
|---|---|---|
| Tesis (Nicolás) | `trained_agents/curated/4_best_try/17-19-49/PPOJax_saved.pkl` | no |
| v0218 | `trained_agents/2026-09-27/07-12-14/PPOJax_saved.pkl` | no |
| v140 | `trained_agents/2026-09-27/18-22-14/PPOJax_saved.pkl` | **sí** |
| Pendientes (tarea) | `trained_agents/2026-09-29/18-49-47/PPOJax_final.pkl` | no |
| **RR elegido** | `trained_agents_rr/2026-11-04/17-37-28/PPOJax_final.pkl` | **sí** (junto con los demás agentes RR del 11-03 y 11-04) |
| **RR con G(s)** | `trained_agents_rr/2026-11-11/20-50-08/PPOJax_final.pkl` | **sí** (junto con 06-43-54 y 08-21-19, que caminan hacia atrás) |
| **A par + G(s), 0.70 m/s** | `trained_agents_rr/2026-11-20/02-59-27/PPOJax_final.pkl` | **sí** (junto con las etapas intermedias de 2026-11-19 y 2026-11-20) |
| **A par + G(s), 0.70 m/s, límites X4-36-L** | `trained_agents_rr/2026-11-20/09-30-53/PPOJax_final.pkl` | **sí** |
| **A par, 0.70 m/s, X4-36-L** | `trained_agents_rr/2026-11-21/01-28-15/PPOJax_final.pkl` | **sí** |
| **A par, 0.70 m/s, X4-36-L, ≤ 83 rpm (final)** | `trained_agents_rr/2026-11-23/15-53-56/PPOJax_final.pkl` | **sí** |

Los marcados "no" se citan en la documentación pero nunca se subieron a git; existen solo en el equipo donde se
entrenaron. Para reproducirlos hay que volver a entrenar (las configuraciones sí están en el repo). Las marchas
grabadas de v0218 y v140 que usa `geometry_opt` sí están (`geometry_opt/results/gait_*.npz`).

---

## Dos diseños de transmisión de la pata

Conviven dos ideas para llevar los motores al torso, y conviene no confundirlas:

| | Paralelogramos | Mecanismo de barras RR |
|---|---|---|
| Dónde | `hardware/leg_transmission/leg_transmission.py` | `simulacion/geometry_opt/linkage.py`, `make_rr_xml.py`, modelo `senecabot_loco_rr.xml` |
| Pata | RRR (conserva la cadera, de accionamiento directo) | RR (se elimina el muslo y la cadera) |
| Motores por pata | 3 | 2 |
| Estado | Ángulos de motor calculados; falta calibración física | Modelo y agentes entrenados en simulación |

La documentación de cada parte no deja escrito cuál de los dos es el definitivo; confírmalo antes de construir,
porque la elección afecta tanto al hardware como al modelo de simulación.

---

## Pendientes conocidos

**Simulación**

- Agente RR: las patas traseras rebotan ~2 cm tras aterrizar; la velocidad queda en el 82 % de la referencia; los
  tobillos delanteros tienen un error RMS alto. Ya se probó sin éxito subir el tronco (agente `18-32-41`).
- `geometry_opt` con el mecanismo no cierra el lazo dinámico: los motores no se mueven al torso ni se suma la masa
  de las barras, y los torques usan la marcha RRR. Se podría grabar la marcha del agente RR y usarla.
- Agente con G(s): las manivelas RR 1 piden 200–316 rpm (ningún motor del catálogo con par suficiente las da) y la
  marcha es muy cara (COT mecánico ≈ 6.9). Probar a penalizar la velocidad/potencia de las manivelas, revisar el
  amortiguamiento de manivelas del XML (1.5 N·m·s/rad heredado del RRR) y reentrenar con la masa de los motores para
  cerrar el lazo de selección (`simulacion/analisis/energia_rr/`).
- Agente A par a media velocidad (`02-59-27`): la joroba de la referencia en el apoyo trasero (resto de `flatten_double_dip`, meseta a ~50 mm sobre el umbral de contacto) hace que BL levante el pie dos veces por ciclo; aplanarla a la altura de apoyo lo quitaría. Resuelto el 11-21 con el agente final `01-28-15` (8 × X4-36-L alcanzan en simulación, ver cronología). Pendiente: el levantamiento extra de FL/BR, validar la inercia del rotor reflejada (armature 0.01 kg·m² supuesto) y llevarlo a hardware.
- Las patas izquierdas (FL/BL) se copian en espejo de las derechas; no se dimensionan por separado.
- Regenerar `geometry_opt/results_summary.md` con el catálogo MyActuator ampliado (cambia algunos motores) y,
  si sirve, usar las dimensiones de los motores (radio con holgura) en el modelo en vez de masas puntuales.

**Hardware**

- Calibrar offsets y signos físicos de la transmisión por paralelogramos.
- Corregir (o marcar como obsoletos) los cálculos de `plot_leg_actuator_angles.ipynb` y `phase_match_*.py` que
  usan la convención "90 = recto".
- MyActuator (modo 0x400): el modelo lineal ya está identificado; falta modelar la zona muerta/fricción (~0.3° de
  error estático), validarlo con trayectorias reales (p. ej. `fr_hip_motor`) y diseñar el prefiltro/compensador.
- Llevar a hardware real la estimación de fase con un IMU en el tobillo (hoy solo simulada; `firmware/test_bmi160`
  es el primer paso).
- El firmware de la ESP32 para el MyActuator (`motor_control.ino`) no está en este repo; vive en el proyecto
  `PCR_GP-main`.

**General**

- Decidir entre paralelogramos y mecanismo RR (ver arriba).
- Definir una licencia para el código nuevo.
