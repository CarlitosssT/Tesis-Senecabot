# Entrenar en Google Colab

Para reentrenar sin usar la GPU del portátil. Comprobado el 2026-12-21: con Google AI Pro, Colab da una L4 (24 GB, driver 580)
que gasta unas 2.7 unidades por hora de las 200 del plan. El cluster Hypatia no sirve por ahora: su driver (520.61.05) es anterior
al que piden JAX y Warp con CUDA 12 (525 o superior), y los paquetes `cuda-compat` 12.0 a 12.9 fallan con el error 803.

| Archivo | Qué es |
|---|---|
| `empaquetar.sh` | Arma `senecabot_colab.tar.gz` (~31 MB, no se versiona) con el código tal como está en el disco, la referencia y el agente inicial |
| `entrenar_colab.ipynb` | Instala el entorno, hace una prueba corta, entrena por tramos, evalúa y guarda todo en Google Drive |
| `trabajador.ipynb`, `trabajador.py` | Ejecuta en Colab los trabajos que deja `cola.py` en Drive (ver abajo) |
| `cola.py` | Desde el portátil: sube el paquete, encola, vigila, cancela y trae resultados |
| `instalar_colab.sh` | Instalación común de los dos cuadernos |

## Trabajador (recomendado): Claude lanza y vigila desde el portátil

`trabajador.ipynb` se abre una vez en Colab (*Runtime → Run all*, pestaña abierta) y ejecuta los trabajos que aparecen en
`senecabot/cola/` de Drive; escribe ahí el registro en vivo (`t_<id>.log`), un latido (`estado.json`) y el resultado
(`t_<id>.fin.json`), y copia los agentes a `senecabot/agentes/colab/`. Desde WSL, Drive está en `G:\My Drive` y se usa con
`powershell.exe`, que es lo que hace `cola.py`:

```bash
python colab/cola.py entrenar lazo0x400_pre_t01 --init 2026-11-23/15-53-56 --lr 3e-5 --robustez nominal inercia actuador
python colab/cola.py estado            # ¿vivo?, trabajos, final del registro
python colab/cola.py esperar <id>      # termina cuando acaba (o si se pierde el latido)
python colab/cola.py cancelar <id>
python colab/cola.py traer lazo0x400_pre_t01
```

`entrenar` y `robustez` rehacen el paquete y lo suben si cambió; el trabajador lo descomprime antes del siguiente
trabajo (y reinstala si cambió `requirements.txt`). Si Colab corta la sesión se pierde el trabajo en curso: hay que volver
a abrir el cuaderno y el trabajo pendiente se retoma desde el principio. Probado localmente con una carpeta en vez de
Drive (pasos en orden, fallo, cancelación, espera del paquete, copias).

## Cuaderno manual (entrenar_colab.ipynb)

1. `bash colab/empaquetar.sh` (desde `simulacion/`). Repetir cada vez que cambie el código.
2. En Google Drive, crear la carpeta `senecabot` y subir ahí el `.tar.gz`.
3. En [Colab](https://colab.research.google.com): *File → Upload notebook* → `entrenar_colab.ipynb`; *Runtime → Change runtime type → L4*.
4. Ejecutar las celdas en orden, con la pestaña abierta. Al terminar, *Runtime → Disconnect and delete runtime*.

Si Colab se desconecta se pierde solo el tramo en curso: al volver a ejecutar las celdas, sigue desde el último guardado en Drive.

## Traer el agente

Descargar de Drive `senecabot/agentes/colab/<tramo>/` a `seneca_loco/artifacts/trained_agents_rr/colab/<tramo>/` y evaluar:

```bash
cd seneca_loco
python simulation/training/eval_rr.py --path artifacts/trained_agents_rr/colab/lazo0x400_pre_t01/PPOJax_final.pkl --video
cd .. && python analisis/robustez/robustez.py --agent colab/lazo0x400_pre_t01
```

## Etapas previstas

1. **Lazo real del motor** (`conf_rr_apar_lazo0x400.yaml`): kp 500, kd 5 e inercia 0.026 kg·m² en vez de G(s) + PD rígido, con un prefiltro de
   14.6 ms en la ESP32. Sin el prefiltro el entrenamiento falló (`lazo0x400_t01`, 32/32 caídos: los motores vibran). Con él, el agente actual
   ya camina sin reentrenar (CPU, 8 de 8); falta el pulido en Colab (`lazo0x400_pre_t01`).
2. Retardo variable y ruido en la medición del tronco. Sin programar.
3. Empujones y fricción variable. Sin programar.
