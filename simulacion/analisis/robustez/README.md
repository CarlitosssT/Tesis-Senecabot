# Robustez del agente final

¿Aguanta el agente final (A par, 8 × X4-36-L, 0.70 m/s, `2026-11-23/15-53-56`) cuando el robot no es exactamente el modelo
con el que se entrenó? Solo evaluación, sin entrenar. 64 robots × 5 s por condición, cambiando una cosa a la vez.

![Resumen](robustez.png)

Tabla completa: [`resultados.md`](resultados.md). Datos: `datos/2026-11-23_15-53-56.json`.

## Conclusiones (2026-12-21)

**Aguanta bien** (≤ 1 caída de 64): hasta +3 kg en el torso, fricción seca del motor hasta 1 N·m, 20 % menos de velocidad de
motor (batería baja), fricción del suelo ≥ 0.6 y ruido en los encoders de rodilla y tobillo.

**No aguanta:**

| Cambio | Caídos | Qué implica |
|---|---|---|
| Lazo del modo 0x400 en vez de G(s) + PD rígido | 64/64 (kp 20, kd 1) y 57/64 (kp 500, kd 5) | G(s) se identificó sin carga; el PD que la sigue en la simulación (kp 3200) es mucho más rígido que el motor |
| Motor más lento: τ ×2 / ×3, retardo 20 ms | 23, 63 y 50 | El modo 0xA4 (τ ≈ 49 ms) no sirve; el retardo total debe quedar cerca de 10 ms o menos |
| Ruido en altura y orientación (1 cm, 1°) | 30/64 | Hace falta un estimador de estado o entrenar con ruido. Es ruido blanco a 100 Hz: más duro que una IMU filtrada |
| Ruido en la velocidad del tronco (0.1 m/s, 0.1 rad/s) | 14/64 | Ídem |
| Empujones de 0.3 / 0.6 m/s cada 2 s | 13 y 33 | Nunca se entrenó con perturbaciones |
| Fricción 0.4 / 0.3 | 9 y 23 | La marcha usa fuerza tangencial ≈ 0.6 de la normal |
| Centro de masa ±3 cm | 6 (atrás) y 3 (adelante) | Ubicar batería y electrónica cerca del centro de masa del modelo |
| Inercia del rotor 0.106 kg·m² | 12/64 | Ver abajo |

**Inercia del rotor.** El modelo supone 0.01 kg·m² a la salida. G(s) incluye el efecto de la inercia en el *movimiento*, pero
no el *par* que el motor gasta en acelerar su rotor. **Con 0.026 kg·m², el valor identificado en el X4-36-L físico, el motor
alcanza:** 0 caídas de 64, par RMS del peor motor 7.4 N·m (nominal 10.5; margen 1.4), en el pico el 1.7 % del tiempo. El par
RMS pasa el nominal entre 0.039 (8.9) y 0.07 (13.6).

De dónde sale el 0.026 (`hardware/myactuator_esp32/sysid/identificar_inercia.py`): registros sin carga del X4-36-L (motor
confirmado por Carlos el 2026-12-21). Los CSV no guardan las ganancias; se toman kp 20 y kd 1, los valores por defecto de la GUI,
que Carlos cree haber usado. Los registros solo fijan la razón kp/kd (sale 19.4), así que otra pareja con la misma razón daría otra
inercia. A favor de 20/1: la fricción que resulta es 0.3 N·m, cercana a los 0.2 N·m de par de retroceso (*backdrive*) de la ficha.
En contra: la ficha da 8.2·10⁻⁵ kg·m², que serían ≈ 0.106 a la salida si es la inercia del rotor (no lo aclara), y con ese valor
**no** alcanza. Pero haría falta kp 80 y kd 4, y la fricción saldría de 1.2 N·m, seis veces la de la ficha.

**Contacto.** El 93 % del peso lo carga la punta de la cápsula del metatarso, no la esfera `*_foot`: la fricción efectiva es la
del suelo (1.0), y los parámetros blandos del pie (`solimp`, 0.8) casi no intervienen. El robot sí se impulsa (frenado a 0
recupera 0.61 m/s en 0.5 s), pero arrastra el pie: el contacto se mueve a 0.11 m/s de mediana y 0.28 de media ponderada por
carga, con el tronco a 0.67 m/s.

## Reentrenado para aguantarlo (2026-12-22)

Tres etapas de fine-tune con la misma recompensa. El agente final, `colab/lazo0x400_empujones_t01`, usa el lazo 0x400 real, el prefiltro
de comandos y un filtro de estado, que el robot debe tener. Caídas de 64:

| Prueba | Etapa 1 (lazo real, sin filtro de estado) | Etapa 3 (final) |
|---|---|---|
| Ruido bajo / alto | 49 / 64 | **0** / 24 |
| Retardo 10 / 15 / 20 ms | 0 / – / 42 | 0 / **1** / 9 |
| Empujones 0.3 / 0.6 m/s | 12 / 29 | **1** / 22 |
| Fricción 0.3 / 0.4 | 38 / 0 | **1** / 0 |
| Centro de masa −3 / +3 cm | 11 / 0 | **0** / 0 |
| Empujón 0.3 m/s + retardo 10 ms + ruido bajo | – | 5 |
| Inercia 0.02–0.07 / 0.106 kg·m² | 0 / 27 | 0 / 22 |

Con el centro de masa 3 cm atrás no se cae, pero baja a 0.54 m/s. Las perturbaciones se probaron dentro del rango entrenado, salvo ruido
alto y 20 ms, con una sola semilla de entrenamiento.

## Límites de la prueba

- "Caída" es el estado absorbente del entrenamiento (tronco 6 cm bajo la referencia o inclinado > 30°). La mayoría son vuelcos,
  pero el caso nominal ya pasa a ~6 mm del umbral de altura.
- Una condición a la vez: no mide combinaciones. En 5 s y 64 robots, 1 caída no distingue de 0 (`torso +1 kg` dio 1 en 5 s y 0 en 10 s).
- Subir la inercia del modelo cuenta en parte dos veces su efecto en el movimiento (ya está en G(s)); el par sí es el correcto.
- El lazo 0x400 interpola la trayectoria entre comandos, lo que añade ~10 ms; parte de sus caídas viene de ahí.

## Archivos

| Archivo | Qué hace |
|---|---|
| `robustez.py` | Corre las condiciones (GPU, un proceso cada una, ~1.5 min por condición) |
| `resumen.py` | Tabla y figura (CPU) |
| `frenado.py` | Graba una marcha con el tronco frenado a 0 (GPU) |
| `contactos.py` | Qué pieza carga el peso y cuánto desliza, sobre esa grabación (CPU) |
