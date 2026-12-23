# CLAUDE.md — `simulacion/` (antes repositorio Definicion-Senecabot)

Contexto para Claude Code (y para personas) que trabajan en la parte de simulación de `Tesis-Senecabot`. Resume el
trabajo hecho desde sep. 2026. El detalle de cada cambio vive en los dos change logs que se citan abajo; este archivo
es el mapa. Última actualización: 2026-12-21.

> Desde el 2026-11-10 esta carpeta es `simulacion/` dentro del repo unificado `Tesis-Senecabot` (la otra mitad es
> `../hardware/`). Todas las rutas de este archivo son relativas a `simulacion/`. Las rutas antiguas de los change
> logs se traducen en `../docs/rutas_antiguas.md`; las convenciones comunes están en `../docs/convenciones.md`.

---

## 1. Qué es el proyecto

**SenecaBot** es un cuadrúpedo bioinspirado en la cabra que aprende a caminar imitando la marcha de una oveja
capturada con MOCAP (imitación estilo DeepMimic, PPO en JAX sobre LocoMuJoCo con MJX/MJWarp en GPU).

- La base (`seneca_loco/` y el fork `loco-mujoco-seneca/`) es la tesis de pregrado de Nicolás Andrade Manrique
  (Uniandes, jun. 2026), terminada en junio. Su mejor agente: `seneca_loco/artifacts/trained_agents/curated/4_best_try/17-19-49`.
- **Esta parte es la continuación de Carlos** (usuario actual, `ca.tovar2@uniandes.edu.co`), desde 2026-09-26:
  1. Corregir la referencia y la recompensa (microsaltos, velocidad imposible).
  2. Arreglar un bug de reinicio de MJWarp.
  3. Entrenar agentes de 100 M pasos sin microsaltos (0.218 m/s y 1.40 m/s).
  4. Pruebas y fine-tune en pendientes.
  5. `geometry_opt/`: dinámica inversa → selección de motores MyActuator → dimensionamiento de tubos PLA/PETG.
  6. **Rediseño de la pata de RRR a RR** (sin cadera; rodilla y tobillo movidos desde el torso por dos mecanismos
     de barras), modelo MuJoCo generado, entorno nuevo y agentes RR entrenados. **Este es el frente activo.**

El usuario escribe en español; los commits y la documentación del usuario están en español, los change logs técnicos
(`seneca_loco/CLAUDE.md`, `SENECA_LOCAL_CHANGES.md`, `geometry_opt/README.md`) en inglés.

---

## 2. Estructura

| Carpeta | Contenido |
|---|---|
| `seneca_loco/` | Proyecto SenecaBot: XML MuJoCo, pipeline MOCAP → referencia, entrenamiento (Hydra), evaluación, agentes (`artifacts/`). **Tiene su propio `CLAUDE.md` con arquitectura y Change Log: léelo antes de tocar entrenamiento.** |
| `loco-mujoco-seneca/` | Fork de LocoMuJoCo con los entornos `SenecaBot` y `SenecaBotRR`. Todo cambio local va marcado `[SENECA LOCAL CHANGE]` en el código y registrado en `SENECA_LOCAL_CHANGES.md` (más nuevo arriba). Tiene su propio `CLAUDE.md` (genérico de LocoMuJoCo). |
| `geometry_opt/` | Pipeline de motores + estructura + mecanismo RR (`linkage.py`) + generador del XML RR (`make_rr_xml.py`). Ver `geometry_opt/README.md`, `results_summary.md`. |
| `analisis/pata_rr/` | Análisis de los agentes RR: `patas_rr.ipynb` (gráficas, GIFs, figura de geometría 2D), rollouts `.npz`, copia del XML de la geometría anterior (`senecabot_loco_rr_10-10-34.xml`). |
| `analisis/energia_rr/` | Par y energía del agente RR con G(s) usando las curvas MyActuator: 8× X4-36-L y motores elegidos por `geometry_opt` en lazo cerrado (`energia_rr.ipynb`, `preparar_datos.py`, `motores.py`, `rollout.py`, `seleccion.py`). Resumen de hallazgos (marcha hacia atrás, rango de manivelas, amortiguamiento, catálogo) con evidencia: `hallazgos.ipynb` (`diag_pies.py` + `build_hallazgos.py`). |
| `analisis/dimensionamiento_rr/` | Dimensionamiento de motores RR al estilo RRR (`dimensionar_rr.py`): dinámica inversa con lazos cerrados sobre la marcha grabada (cinemática fija) + lazo masa↔selección con piernas de tubo PLA; variantes "simulada" (manivelas como en la marcha) y "diseño" (rodilla/tobillo llevados por el Jacobiano del mecanismo `linkage_v140`). Resultados en `results/resumen.md`. Rediseño del mecanismo con prioridad al par (`redisenar_mecanismo.py`, barrido del peso `torque` de `linkage.cost` con los pares de la marcha RR): `results/mecanismo/` (mejor: delantero w=5 + trasero w=10, `linkage_combo_5_10.csv`). |
| `analisis/mecanismos_rr/` | Comparación sin política de arquitecturas de transmisión de la pata RR (A: 2 RR secundarios, actual y rediseñado para par; B: rodilla directa + 1 RR al metatarso con base ≠ O; C: solo el RR principal con motores en rodilla y tobillo): misma marcha grabada, dinámica inversa, lazo masa↔selección con los 11 motores vigentes con curva (sin descontinuados), selección del motor más liviano que cumple y energía con sus curvas. `mecanismos.py` (incluye `medidas_normalizadas`: longitudes, nodos y cinemática adimensionales para escalar), `comparar.py` (CPU), `build_notebook.py` → `comparacion_mecanismos.ipynb`. `agente_apar.py`: misma selección con la marcha de un agente entrenado en A par (XML `senecabot_loco_rr_apar.xml`), variantes "diseno" y "simulada" (`datos/resultados_A_par_agente_*.json`); `margen_punto_muerto.py`: margen de los RR a sus configuraciones singulares y cambio de rama en una marcha; `build_requerimientos_agente.py --execute` → `requerimientos_agente_apar.ipynb` compara esa estimación con la inicial (sin agente). |
| `analisis/referencia_media_velocidad/` | Referencia A par a 0.70 m/s: estirada ×2 vs. apoyo largo (`--swing-scale`), figuras de pies/rodilla/tobillo y pisadas (`comparar_referencias.py`). |
| `analisis/microsaltos/` | Diagnóstico antes/después de los microsaltos de los agentes RRR (alturas de patas, deslizamiento). |
| `analisis/microsaltos_traseros/` | `hop_diagnosis.py`: microsaltos traseros de v140 (vienen de la referencia, ver §6). |
| `analisis/pendientes/` | Pruebas en pendientes (`slope_test.py`, `gait_by_slope.py`, `render_slopes.py`, `visualize_slopes.ipynb`, JSON de resultados, videos). |
| `analisis/robustez/` | Robustez del agente final (`robustez.py`, una condición por proceso en GPU; `contactos.py`, qué pieza carga el peso y cuánto desliza). Conclusiones en su `README.md`. |
| `colab/` | Entrenar en Google Colab. `trabajador.ipynb` corre en Colab los trabajos que `cola.py` deja en Drive (`G:\My Drive\senecabot`, vía `powershell.exe`): así se lanzan, vigilan y relanzan desde aquí. Ver su `README.md`; ahí está también por qué no sirve el cluster Hypatia. |
| `catalogo_myactuator/` | Catálogo MyActuator series L/H/X (CSV + xlsx) para la selección de motores, con dimensiones (Ø, largo, radio + 5 mm), curvas características (`curvas/`) y fichas PDF originales (`fichas/`). Ver su `README.md`. |
| `requirements.txt` | Versiones exactas del entorno (Python 3.12, CUDA 12, mujoco 3.8.0). |

`seneca_loco/` y `loco-mujoco-seneca/` son carpetas normales (sin su historial git original). `seneca_loco/artifacts/`
**sí está versionado** (agentes `.pkl`, figuras; ~300 MB), pero no todos los agentes citados aquí: v0218, el de
pendientes y el de la tesis nunca se subieron (ver `../docs/historia.md`). `tesis nicolas.pdf` y `reporte_latex/`
están en el `.gitignore` de la raíz.

---

## 3. Entorno

- WSL2 Ubuntu 24.04, GPU NVIDIA, **`.venv` en la raíz de `Tesis-Senecabot/`** (no conda); los comandos se corren desde `simulacion/`. Paquetes editables: `pip install -e loco-mujoco-seneca -e seneca_loco`.
- `export SENECA_HOME="$HOME/Tesis-Senecabot/simulacion/seneca_loco"` y `export MUJOCO_GL=egl` (en `~/.bashrc`).
- Los `hydra.run.dir` de los yaml apuntan a `${oc.env:SENECA_HOME,/home/andre/Tesis-Senecabot/simulacion/seneca_loco}` (los registros de agentes ya
  entrenados conservan la ruta antigua `Definicion-Senecabot/`; es normal).
- `seneca_loco/CLAUDE.md` todavía menciona el entorno de Nicolás (conda `workspace`, `/home/ndam/...`, RTX 5070):
  **eso está desactualizado**, aquí se usa el `.venv`.
- Con poca VRAM: `experiment.num_envs=1024 experiment.env_params.nconmax=13000`. Sin wandb: `WANDB_MODE=disabled`.
- Si el usuario tiene ROS: `unset PYTHONPATH` tras activar el venv.

---

## 4. Acoplamiento entre `seneca_loco` y el fork (crítico)

Muchas funciones están repartidas entre `seneca_loco` y el fork: términos de `MimicReward` (`rootvel_*`, `contact_*`,
`action_rate_w`, `action_jerk_w`, `qacc_w`, `joint_limit_w`, `contact_ref_frac` por pata), logging en vivo a wandb,
checkpoint del mejor agente, reinicio de MJWarp, aleatorizador de pendiente, `SlopeLocomotionReward`,
`UprightTerminalStateHandler`, entorno `SenecaBotRR`. Antes de cambiar comportamiento de entrenamiento revisa
`seneca_loco/simulation/training/train.py` **y** el fork. **Convención de documentación** (respétala):

- Cambio en el fork → comentario `[SENECA LOCAL CHANGE]` + entrada fechada en `loco-mujoco-seneca/SENECA_LOCAL_CHANGES.md`.
- Cambio en `seneca_loco` → entrada fechada en el *Change Log* de `seneca_loco/CLAUDE.md` (más nuevo arriba).
- Cambio en `geometry_opt` → actualizar `geometry_opt/README.md`.
- Términos nuevos de recompensa con default que deja el comportamiento anterior intacto (p. ej. `= 0`).

---

## 5. Cronología del trabajo (sep.–nov. 2026)

Detalle completo en `seneca_loco/CLAUDE.md` (Change Log) y `SENECA_LOCAL_CHANGES.md`.

- **09-26** Caminata scripted arreglada (columnas `*_knee_angle`).
- **09-27** Diagnóstico de microsaltos: la referencia avanzaba a 1.40 m/s (oveja) pero las patas del robot solo
  empujan ~0.2 m/s sin deslizar. Se añadieron `contact_w_sum`, `action_rate_w`, `action_jerk_w`; velocidad de
  referencia sin deslizamiento (`cyclic.no_slip_root_speed`, `+root_speed=no_slip|mocap|<m/s>`); bug de reinicio
  MJWarp arreglado (`mujoco_mjx.py` restaura todo el `Data` por entorno; antes un entorno con NaN terminaba en cada
  paso y hundía la curva de longitud de episodio). Dos agentes de 100 M:
  - **v0218** `artifacts/trained_agents/2026-09-27/07-12-14` (ref. `trajectory_adapted.noslip_0218.npz`), 0.21 m/s, 94 % coincidencia de contacto.
  - **v140** `artifacts/trained_agents/2026-09-27/18-22-14` (ref. `trajectory_adapted.preRootSpeed.bak.npz`, `rootvel_w_exp=4.0`), 1.39 m/s, 93 %.
  - `trajectory_adapted.npz` activo = referencia de 1.40 m/s.
- **09-27** `geometry_opt` completo: masa final 8.77 kg (v0218) / 9.72 kg (v140) en PLA; rodillas delanteras X6-60,
  resto X4-36 / X8-32 / X4-10; tubos ≈Ø15–19 mm, pared 4 mm (gobierna la flexión). Usa dinámica inversa sobre la
  marcha grabada, no re-simulación (las políticas se degradan en robots más pesados).
- **09-29** Pendientes: v140 cae desde +25° de subida y en −35°. Fine-tune por imitación (`conf_finetune_slope.yaml`)
  y luego con recompensa de tarea (`conf_finetune_slope_task.yaml`) → `artifacts/trained_agents/2026-09-29/18-49-47`:
  sin caídas de −35° a +30°, velocidad 1.33–1.46 m/s en todas las pendientes. Usar `PPOJax_final.pkl` (el `saved` es
  casi aleatorio con validación de 1 s). `finetune.py` mapea pesos por nombre de observación.
- **10-06** Microsaltos traseros de v140: vienen de la referencia (apoyo trasero con doble bajada), no del agente.
- **11-03 → 11-04** **Modelo RR** (ver §7). Mejor/elegido: **`artifacts/trained_agents_rr/2026-11-04/17-37-28/PPOJax_final.pkl`**.

---

## 6. Agentes y referencias de referencia rápida

| Nombre | Modelo | Ruta (`seneca_loco/artifacts/...`) | Referencia | Notas |
|---|---|---|---|---|
| Tesis (Nicolás) | RRR | `trained_agents/curated/4_best_try/17-19-49/PPOJax_saved.pkl` | original | speed_ratio 0.985, con microsaltos |
| v0218 | RRR | `trained_agents/2026-09-27/07-12-14/PPOJax_saved.pkl` | `trajectory_adapted.noslip_0218.npz` | 0.21 m/s |
| v140 | RRR | `trained_agents/2026-09-27/18-22-14/PPOJax_saved.pkl` | `trajectory_adapted.preRootSpeed.bak.npz` | 1.39 m/s; base de geometry_opt y pendientes |
| pendiente (tarea) | RRR | `trained_agents/2026-09-29/18-49-47/PPOJax_final.pkl` | v140 | ±30° sin caídas |
| **RR elegido** | RR | `trained_agents_rr/2026-11-04/17-37-28/PPOJax_final.pkl` | `trajectory_adapted_rr_1p40.npz` | 1.156 m/s (82 %), 0 caídas, RMS rodilla/tobillo 9.6° |
| **RR con G(s)** | RR, posición | `trained_agents_rr/2026-11-11/20-50-08/PPOJax_final.pkl` | `trajectory_adapted_rr_1p40.npz` | 1.125 m/s (80 %), 0 caídas, RMS 8.3°; control por posición con la G(s) del MyActuator |
| **A par + G(s), 0.70 m/s** | RR A par, posición | `trained_agents_rr/2026-11-20/02-59-27/PPOJax_final.pkl` | `trajectory_adapted_rr_apar_0p70_df.npz` | 0.654 m/s (93 %), 0 caídas, RMS 7.0°, 0.6 % saturado; modelo `senecabot_loco_rr_apar.xml`, referencia lenta con apoyo largo (ver `seneca_loco/CLAUDE.md` 2026-11-19) |
| **A par, 0.70 m/s, límites X4-36-L** | RR A par, posición + envolvente | `trained_agents_rr/2026-11-20/09-30-53/PPOJax_final.pkl` | `trajectory_adapted_rr_apar_0p70_df.npz` | 0.506 m/s (72 %), 0 caídas, RMS 9.8°, un toque por ciclo; modelo `senecabot_loco_rr_apar_x436.xml` (6.77 kg); RR 1 fuera de la rama de diseño, par RMS > nominal del X4-36-L |
| **A par, 0.70 m/s, X4-36-L, final** | RR A par, posición + envolvente conservadora (≤ 83 rpm), lazos rígidos | `trained_agents_rr/2026-11-23/15-53-56/PPOJax_final.pkl` (antes `2026-11-21/01-28-15`, sin tope de 83 rpm) | `trajectory_adapted_rr_apar_0p70_df.npz` | 0.659 m/s (94 %), 0 caídas, RMS 7.25°; modelo `senecabot_loco_rr_apar_x436_nd_rigid.xml`, paso 0.5 ms; motores a 3–6 N·m RMS (X4-36-L alcanza en simulación) |

Referencias en `seneca_loco/data/processed_data/`; los `*.bak.npz` son versiones anteriores conservadas a propósito
(no borrar: agentes viejos se comparan contra ellas). `trajectory_adapted_rr*.v2_geometry_10-10-34.bak.npz` =
geometría RR anterior.

---

## 7. Frente activo: pata RR

**Idea.** Se elimina el muslo (articulación y motor de cadera). Tibia y metatarso conservan posición y longitud.
Cada pata tiene dos manivelas en el torso: RR 1 (`l1`, `l2`) mueve la tibia, RR 2 (`l3`, `l4`) el metatarso.
Rodilla y tobillo son pasivos, cerrados por igualdades `connect`. 8 actuadores (`<pata>_rr1`, `<pata>_rr2`).

**Pipeline RR:**

```bash
source ../.venv/bin/activate                                # desde simulacion/
python -m geometry_opt.run_pipeline --linkage               # dimensiona el mecanismo (FR y BR; FL/BL espejo) + motores
python -m geometry_opt.make_rr_xml [--policy v140] [--material PLA]   # genera senecabot_loco_rr.xml (¡no editar a mano!)
cd seneca_loco
python -m simulation.mocap.trajectory.trajectory_generation_rr        # ref. sin deslizamiento -> trajectory_adapted_rr.npz
python -m simulation.mocap.trajectory.trajectory_generation_rr --root-speed keep \
       --out data/processed_data/trajectory_adapted_rr_1p40.npz       # ref. 1.40 m/s (la de interés)
python simulation/training/train.py --config-name conf_rr \
       reference=data/processed_data/trajectory_adapted_rr_1p40.npz \
       experiment.env_params.reward_params.rootvel_w_exp=4.0          # 30M desde cero
python simulation/training/train.py --config-name conf_rr_finetune finetune.init_agent=<pkl>   # fine-tune
python simulation/training/eval_rr.py --path <pkl> [--n_envs 32] [--n_steps 1000] [--video] [--reference <npz>]
```

**Piezas:**
- `geometry_opt/linkage.py`: evolución diferencial por cada `(f1, f2)` de `LINKAGE_F_VALUES`; minimiza `l4`, longitudes,
  offsets `dx, dy` y amplificación de torque; exige 100 % del rango de movimiento de la marcha y holgura
  `LINKAGE_CLEARANCE_M` entre barras. `a3` se optimiza (±45° fijo no tiene solución). Todo en `LINKAGE_*` de `config.py`.
- `geometry_opt/make_rr_xml.py`: monta todas las patas dentro del torso (`PIVOT_INSET` 2 mm); pivotes traseros más
  altos (`HIND_EXTRA_RAISE`) para que el tronco vaya nivelado; patas traseras 2.7 cm adelante. Masa total 6.06 kg.
- `trajectory_generation_rr.py`: rodilla RR = cabeceo absoluto de la tibia respecto al torso en la referencia RRR;
  barras por IK; pies en apoyo a 0.027 m; `flatten_double_dip` quita el rebote de la doble bajada trasera
  (`--keep-hind-double-dip` lo conserva).
- Fork: `environments/quadrupeds/senecabot_rr.py` (`SenecaBotRR`: obs = raíz + rodilla/tobillo; acciones = manivelas).
- `conf_rr.yaml`: `joints_for_mimic` = raíz + rodillas + tobillos; `qpos_w_sum 1.1`, `qvel_w_sum 0.65`;
  `action_rate_w/jerk_w 0.1` (desde cero); `joint_torque_coeff 0.0033`; `joint_limit_w 0.5`;
  **terminación temprana `root_height_margin: 0.06`** (imprescindible).
- El 17-37-28 añadió seguimiento de pies (`sites_for_mimic` = base + 4 pies, `rpos_w_sum 0.5 / rpos_w_exp 400`,
  `rvel_w_sum 0.15`), `rootvel_w_exp 20`, y suavidad `action_rate/jerk 0.5`, `qacc_w 0.1` (vía su cadena de fine-tunes).

**Estado del agente RR elegido (17-37-28):** 0 caídas en 32×1000 pasos, 1.156 m/s, ~1.67 toques/s en cada pata,
RMS 9.6°. Problema pendiente: **las patas traseras rebotan ~2 cm tras aterrizar** (pico 34–37 mm, justo bajo el umbral
de contacto de 37 mm); el tronco va 3.5 cm bajo la referencia. Probado sin éxito: subir el tronco
(`root_height_margin 0.03`, agente 18-32-41, peor). Candidato restante: el contacto de pie muy blando
(`solimp 0.015 1 0.022`), **pero el usuario decidió no cambiarlo** (se mantiene como en el modelo original).

---

## 8. Lecciones aprendidas (no repetir los errores)

- **Recompensa recortada a 0**: si los términos positivos máximos quedan por debajo de las penalizaciones de suavidad
  con el std inicial (0.3), la recompensa se recorta a 0 y la entropía explota. Al cambiar pesos, compara recompensa
  máxima vs. penalizaciones al std inicial. Por eso RR desde cero usa `action_rate/jerk 0.1` y sube a 0.5 en el fine-tune.
- **Agacharse no es límite de torque**: los agentes RR caminaban con el tronco a 0.25 m (ref. 0.37) por falta de
  terminación (el margen por defecto 0.3 m nunca termina episodios). Lo arregló `root_height_margin: 0.06`, no pesos
  más altos de `qpos`. Torques estáticos de la referencia: 2–32 N·m vs. límites 32–120 N·m.
- **El balance se aprende**: reproducir la referencia en lazo abierto con PD cae de lado en ~0.7 s tanto en RR como en RRR.
- **Microsaltos que vienen de la referencia**: el apoyo trasero tenía dos mínimos de altura → la etiqueta de contacto
  (`contact_ref_frac 0.3`) premiaba dos apoyos por ciclo. Arreglar la referencia (o `contact_ref_frac` por pata)
  antes de añadir penalizaciones anti-salto, que pelearían contra la imitación.
- **Los pies delanteros de la referencia RRR flotan ~6 cm** (nunca tocan): la referencia es cinemática, no resuelta en contacto.
- **Velocidad**: la referencia a 1.40 m/s es ~7× la velocidad sin deslizamiento; `rootvel_w_exp` debe ajustarse a la
  velocidad de la referencia (100 para 0.218 m/s, 4 para 1.40 m/s, 20 en el fine-tune RR).
- `action_rate_coeff` y `joint_acc_coeff` heredados se aplican al cuadrado / sobre todos los dof → casi no-op; usar
  los términos nuevos (`action_rate_w`, `action_jerk_w`, `qacc_w`).
- `Mean Episode Length` en entrenamiento no mide supervivencia; evaluar con `eval_rr.py` / `debug_agent.py` /
  `agent_diagnostics.py`. MJWarp no es determinista entre corridas.
- Las políticas RRR no se transfieren al modelo RR (otro espacio de acción). Cada cambio de geometría en
  `make_rr_xml.py` invalida los agentes RR anteriores y obliga a regenerar las referencias RR.
- Notebooks abiertos en Jupyter sobrescriben ediciones hechas en disco: cerrarlos/recargarlos antes.
- **Lazos del mecanismo RR blandos** (2026-11-20): con el `solref` por defecto de MuJoCo (0.02) las igualdades `connect` se
  estiran hasta ~2 cm bajo carga y manivela y tibia quedan acopladas elásticamente: los ángulos y pares de manivela
  simulados no son confiables. Generar el XML con `--loop-solref "0.004 1" --loop-solimp "0.95 0.99 0.001"` (< 1 mm).
- **PD de `TFPDControl` inestable** (2026-11-20): el término D es explícito; con kd 25, armature 0.01 y paso 1 ms
  (kd·dt/I = 2.5 > 2) el PD hace vibrar el rotor de la manivela y el par del motor sale inflado ~4×. Usar paso 0.5 ms
  (`timestep 0.0005`, `n_substeps 20`). Bajar kd lo arregla pero deja las patas poco amortiguadas.
- **Pulir un agente ya bueno**: lr 3e-5 y `ent_coef 2e-3`; con lr 1e-4 / `ent_coef 0.01` el fine-tune lo empeoró tres veces.
- **Copiar bien los ángulos no garantiza avanzar** (2026-11-11, fine-tune con G(s)): dos agentes con la capa de salida
  en cero aprendieron rodilla/tobillo con RMS 5.4° y caminaron hacia atrás (−0.34 m/s), con el lazo del pie aplastado
  y el pie apoyado moviéndose hacia adelante. La referencia de 1.40 m/s no tiene apoyo real (el pie toca en un punto
  del lazo), así que no fija el sentido. Medir el sentido del pie apoyado (x del pie − x del tronco) antes de culpar
  a los pesos.
- **Las manivelas RR 1 de 17-37-28 recorren 60–120°** (la referencia, 14–16°) y la izquierda y la derecha usan ramas
  distintas (medianas +1° y −38°), con la rodilla aún en la referencia. Cualquier control por posición de las
  manivelas debe tener un rango que cubra eso; centro ± 1.5× el semirrango de la referencia no basta.

- **El peso lo carga la punta de la cápsula del metatarso, no la esfera del pie** (2026-12-21): 93 % de la normal, con la
  fricción del suelo (1.0). Cambiar `friction` o `solimp` de `*_foot` casi no tiene efecto en el modelo A par rígido.
- **G(s) no dice nada del par ni de la rigidez con carga** (2026-12-21): se identificó sin carga. El PD kp 3200 que la sigue en la
  simulación no es el del motor (0x400: kp ≤ 500, kd ≤ 5); con el lazo real el agente final se cae.
- **MJWarp no libera la GPU entre entornos del mismo proceso**: para barridos, un proceso por condición.

---

## 9. Pendientes conocidos / próximos pasos posibles

- **2026-12-21: robustez del agente final — hecho** (`analisis/robustez/README.md`). Con la inercia identificada en el X4-36-L físico
  (0.026 kg·m²) el motor alcanza. **La tesis llega hasta simulación**; **en curso:** reentrenar por etapas con lazo 0x400 real
  (`conf_rr_apar_lazo0x400.yaml`; sin prefiltro falló, `colab/lazo0x400_t01`; **etapa 1 hecha** el 2026-12-22 con el prefiltro
  de 14.6 ms en el ESP32: `trained_agents_rr/colab/lazo0x400_pre_t01`, 0 caídas, 0.661 m/s, RMS 7.33°, par RMS máx 7.9 N·m).
  **Etapa 2 hecha** (`colab/lazo0x400_ruido_t04`, retardo 3–16 ms y ruido; exige un filtro de estado en el robot): 0.711 m/s, 1/64 caídas con
  ruido bajo. **Etapa 3 hecha** (`conf_rr_apar_lazo0x400_empujones.yaml`: empujones, fricción, centro de masa): agente
  **`trained_agents_rr/colab/lazo0x400_empujones_t01`**, 0 caídas, 0.687 m/s, RMS 7.86°; ≤ 1/64 caídas con empujones de 0.3 m/s, fricción 0.3,
  ruido bajo, retardo 15 ms y centro de masa ±3 cm. En Colab (`colab/`). Usar lr 3e-5: 1e-4 borra la marcha.
- Rebote trasero de ~2 cm en el agente RR (ver §7); velocidad al 82 % de la referencia; tobillos delanteros con RMS alto.
- `geometry_opt` con el mecanismo **no cierra el lazo dinámico**: los motores no se mueven al torso ni se suma la masa
  de las barras; los torques usan la marcha RRR (`LINKAGE_XML = XML_PATH`). Ya existe un agente RR, así que se podría
  grabar su marcha y pasar `LINKAGE_XML` a `XML_RR_PATH`.
- FL/BL se copian de FR/BR (espejo), no se dimensionan.
- **2026-11-11: fine-tune RR con la G(s) del MyActuator — hecho.** `seneca_loco/simulation/training/conf_rr_finetune_tf.yaml`,
  `TFPDControl` en el fork: la red comanda ángulos de manivela → G(s) (modo 0x400) → PD kp 3200 / kd 25 saturado al
  par del motor. Agente **`trained_agents_rr/2026-11-11/20-50-08/PPOJax_final.pkl`**: 1.125 m/s, 0 caídas, RMS 8.3°.
  Necesitó la capa de salida ajustada a la marcha de 17-37-28 (`finetune.actor_head_from_init`) y un rango de
  acción amplio; con la capa en cero caminaba hacia atrás (ver §8). Análisis de par/energía: `analisis/energia_rr/`.
- **2026-11-23: envolvente conservadora del X4-36-L — hecho.** La recta de la simulación (vacío 111 rpm de catálogo)
  dejaba girar las manivelas a 83–101 rpm, donde la curva medida del fabricante solo llega a 83 rpm. Fine-tune de 01-28-15
  con tope de 83 rpm (`TFPDControl` `motor_max_rpm`, `conf_rr_apar_tf_half_df_x436_83rpm.yaml`) →
  **`trained_agents_rr/2026-11-23/15-53-56`**: 0 caídas, 0.659 m/s, RMS 7.25°, par RMS 4.6 N·m, ≤ 89 rpm, fuera de la
  envolvente conservadora 0.95 % del tiempo. La conclusión ya no depende del tramo no medido de la curva.
- **2026-11-21: agente A par a media velocidad con el X4-36-L — hecho.** `trained_agents_rr/2026-11-21/01-28-15` (cadena de
  fine-tunes del 11-20: masas de la selección, límites del motor, topes y amortiguamiento de manivelas probados, lazos
  rígidos, PD estable, pulido; ver `seneca_loco/CLAUDE.md`). En simulación los 8 X4-36-L sostienen la marcha (par RMS 3–6
  N·m, ≤ 100 rpm), justos en pico en la RR 1 trasera. Pendiente: FL/BR levantan el pie una vez de más por ciclo; validar
  el armature (inercia del rotor reflejada, 0.01 kg·m² supuesto) y el modelo en hardware.
- **2026-11-20: agente A par + G(s) a media velocidad — hecho.** `trained_agents_rr/2026-11-20/02-59-27` (cadena de fine-tunes desde 20-50-08: `conf_rr_apar_tf_1p40` → `conf_rr_apar_tf_half` → `conf_rr_apar_tf_half_range` (rango de acción ancho, `finetune.remap_action_range`) → `conf_rr_apar_tf_half_df`). Referencias nuevas: `--time-scale` y `--swing-scale` de `trajectory_generation_rr` (`analisis/referencia_media_velocidad/`). Pendiente: joroba del apoyo trasero en la referencia (BL levanta el pie dos veces por ciclo) y par/energía con este agente. **Motores con su marcha** (`analisis/mecanismos_rr/agente_apar.py`): ya no alcanza 8 × X4-36-L (estimación de la comparación, marcha de 20-50-08 con velocidades × 0.5): con 6.8 kg las RR 2 giran a 130–147 rpm (X4-36-L: 111) y el lazo de masas converge a 12.3 kg (X6-50-L / X8-150) por la rama de diseño; con las manivelas como las mueve la política (fuera de la rama de diseño, hasta 400 rpm y 120 N·m en RR 1 delantera) ningún motor sirve. El agente de la referencia estirada (02-12-39) pide aún más (RR 2 hasta 188 rpm, 11.2 kg).
- **Par/energía del agente con G(s)** (`analisis/energia_rr/energia_rr.ipynb`): 8 × X4-36 no alcanza; con
  `geometry_opt` no hay motor para las RR 1 (200–316 rpm con 65–78 N·m); motores 7.9 kg y el agente se cae con esa
  masa. Pendiente: penalizar velocidad/potencia de manivelas, revisar el amortiguamiento de manivelas del XML (1.5
  N·m·s/rad + 0.2 N·m de fricción heredados, 61 % de la potencia; con G(s) es fricción interna del motor) y
  reentrenar con la masa de los motores. Los datos se regeneran con `preparar_datos.py` (GPU, ~5 min).
- **2026-11-10: el catálogo MyActuator ganó 6 motores (X4-10-L, X4-36-L, X6-50-L, X8-150, X10-200, X15-450) y
  `X8-102` pasó a `X8-120`.** Con él, `run_pipeline` elige X6-50-L y X4-10-L en algunas articulaciones (8.73 / 9.68 kg
  en vez de 8.77 / 9.72 kg, PLA). `geometry_opt/results_summary.md` regenerado el 2026-12-21 (32 motores vigentes); la
  variante `--symmetric` no. `results/structure_v140_PLA_modelo_rr.csv` es la copia congelada de los tubos de septiembre
  que usan `make_rr_xml --pla-legs` y `dimensionar_rr.py`: no borrar ni regenerar (define las masas del modelo final).
- Todo el frente RR (código, referencias, agentes, `analisis/pata_rr/`, grabaciones) está commiteado. El usuario
  commitea directamente en `main` e incluye agentes y grabaciones; haz commit/push solo si lo pide.
- `__pycache__/` está en `.gitignore` (los que se habían versionado por error se quitaron el 2026-11-10).

---

## 10. Comandos frecuentes (RRR)

```bash
cd seneca_loco && python main.py                             # menú interactivo
python simulation/training/train.py [experiment.total_timesteps=100e6]
python simulation/training/eval.py --path <pkl> [--use_mujoco] [--camera follow]
python simulation/analysis/debug_agent.py --path <pkl> [--video]
python simulation/analysis/agent_diagnostics.py --path <pkl>
cd .. && python -m geometry_opt.run_pipeline [--models v140] [--materials PLA] [--symmetric] [--no-cache]
```

Tests solo en el fork: `cd loco-mujoco-seneca && pytest --ignore=tests/test_task_factories.py`.
