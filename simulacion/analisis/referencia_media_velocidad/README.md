# Referencia a media velocidad: estirada ×2 vs. apoyo largo

Pregunta: ¿por qué los agentes A par a 0.70 m/s meten 1–2 pasitos extra por ciclo, y cómo se ve una referencia
lenta con más tiempo de apoyo?

Las dos referencias tienen la misma raíz (0.70 m/s), el mismo ciclo (1.27 s) y las mismas trayectorias articulares;
solo cambia el reparto del ciclo entre apoyo y balanceo:

| | estirada ×2 (`trajectory_adapted_rr_apar_0p70.npz`) | apoyo largo (`trajectory_adapted_rr_apar_0p70_df.npz`) |
|---|---|---|
| Generación | `--time-scale 2` | `--time-scale 2 --swing-scale 1.25` |
| Apoyo por pata (FR / FL / BR / BL) | 35 / 33 / 43 / 48 % | 53 / 50 / 56 / 62 % |
| Tiempo con 1 sola pata apoyada | 41 % (0.52 s por ciclo) | 1 % (0.01 s) |
| Tiempo con 2 / 3 patas apoyadas | 59 / 0 % | 76 / 22 % |

Apoyo = pie en el 30 % más bajo de su rango de altura (la etiqueta de la recompensa de contacto). En la estirada,
el balanceo dura el doble que a 1.40 m/s; en la de apoyo largo dura 1.25× y el apoyo se queda con el resto, como al
caminar más despacio (ver `_leg_time_warp` en `seneca_loco/simulation/mocap/trajectory/trajectory_generation_rr.py`).

- `ref_estirada_vs_apoyo_largo.png`: altura del pie (sombra = apoyo; punteada = 37 mm, umbral de contacto del
  agente), rodilla y tobillo de cada pata, dos ciclos.
- `pisadas_estirada_vs_apoyo_largo.png`: diagrama de pisadas.

```bash
cd simulacion/seneca_loco
JAX_PLATFORMS=cpu python ../analisis/referencia_media_velocidad/comparar_referencias.py
```

Contexto y agentes entrenados con cada una: `seneca_loco/CLAUDE.md`, Change Log 2026-11-19.
