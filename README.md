# VpC2-Grupo8

Este repositorio contiene todo lo relacionado con el trabajo práctico correspondiente a la asignatura "Visión por Computadora 2" de la CEIA.

## Detección de espacios libres en estacionamientos

Sistema que, a partir de la imagen completa de un estacionamiento, detecta las plazas **libres** y **ocupadas**
con un modelo de detección de objetos y calcula el **porcentaje de ocupación**.

**Alcance del TP**

- Comparar al menos dos arquitecturas de Deep Learning para detección (por ejemplo, YOLO vs Faster R-CNN / RT-DETR).
- Métricas: precision, recall, F1, mAP@0.5, mAP@0.5:0.95 y tiempo de inferencia.
- Cálculo automático del porcentaje de ocupación.
- Demo final: inferencia sobre un video corto de un estacionamiento, mostrando cómo se actualiza la disponibilidad.

## Paper

**[paper/main.pdf](paper/main.pdf)**: *Detección de plazas libres y estimación de la ocupación en estacionamientos con YOLO11 y RT-DETR:
el efecto de la partición temporal de los datos* (formato de conferencia IEEE, 5 páginas). Fuentes LaTeX y cómo compilarlas en [paper/](paper/README.md).

## Dataset

[PKLot](https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset) (export de Roboflow *PKLot v2 640*, licencia CC BY 4.0):
12.416 imágenes de 640×640 de 3 cámaras fijas (PUCPR, UFPR04, UFPR05), anotadas en COCO con 2 clases:
`space-empty` y `space-occupied`.

> Almeida, P., Oliveira, L. S., Silva Jr, E., Britto Jr, A., Koerich, A., *PKLot – A robust dataset for parking lot classification*,
> Expert Systems with Applications, 42(11):4937-4949, 2015.

El dataset **no se versiona**. Descargarlo de Kaggle y descomprimirlo en `archive/` en la raíz del repo:

```
archive/
├── train/   (*.jpg + _annotations.coco.json)
├── valid/
└── test/
```

## Entorno

Se usa [uv](https://docs.astral.sh/uv/) con Python 3.12 (definido en `.python-version`).

```bash
uv sync                 # crea .venv e instala dependencias (incluye el grupo dev: jupyter, ipykernel)
uv run jupyter lab      # o abrir los notebooks en VS Code eligiendo el kernel de .venv
```

Si `uv sync` falla con `invalid peer certificate: UnknownIssuer` (proxy/antivirus que intercepta TLS), usar
los certificados del sistema: `uv sync --native-tls` (o la variable de entorno `UV_NATIVE_TLS=1`).

Para agregar dependencias: `uv add <paquete>` (y commitear `pyproject.toml` + `uv.lock`).

Los notebooks 01, 02, 04 y 05 y la demo corren en local con este entorno (sin GPU NVIDIA; el 05 y la demo usan la GPU del Mac o CPU).
El 03 (entrenamiento) y la sección 7 del 04 necesitan una GPU, por lo que están pensados para Google Colab (ver más abajo).

## Estructura

```
notebooks/
├── 01_exploracion_pklot.ipynb      # EDA del dataset
├── 02_preparacion.ipynb            # limpieza, conversión COCO a YOLO y estrategias de split
├── 03_entrenamiento_yolo.ipynb     # entrenamiento y evaluación de YOLO / RT-DETR (pensado para Colab)
├── 04_comparativa.ipynb            # comparativa de modelos y estrategias (lee los CSV de results/)
└── 05_ocupacion.ipynb              # % de ocupación por imagen, ROI y análisis de errores
src/
├── ocupacion.py                    # % de ocupación, ROI, métricas de error y suavizado temporal
└── demo.py                         # demo: timelapse con plazas y % de ocupación (MP4 + GIF)
tests/test_ocupacion.py             # pruebas con cajas sintéticas
results/                            # CSV de métricas y de ocupación (versionados; ver results/README.md)
docs/demo_ocupacion.gif             # GIF de la demo (PUCPR)
docs/demo_UFPR05_2013-03-20.gif     # GIF de la segunda demo (UFPR05)
paper/                             # paper IEEE (LaTeX y PDF); tablas y figuras generadas desde results/
```

Lo que generan los notebooks **no se versiona** (debe estar en el `.gitignore`): `archive/`, `datasets/`, `runs/`, `outputs/`, `*.pt`, `*.zip` y `*.mp4`.

## Resultados

Cifras sobre el **test** de cada estrategia, con `DATASET_ID = e60503c5` (detalle y gráficos en los notebooks 04 y 05).

![Demo](docs/demo_ocupacion.gif)

*Demo: PUCPR, 2012-09-17 (día del test de `por_dia`, que el modelo no vio al entrenar). Cada frame es una imagen real, tomada cada ~5 min.*

![Demo UFPR05](docs/demo_UFPR05_2013-03-20.gif)

*Segunda demo: UFPR05, 2013-03-20 (también un día del test de `por_dia`). Otra perspectiva y plazas ~2,6 veces más grandes que en PUCPR; la ocupación va de 2 % a 100 %. El modelo es el mismo `yolo11m_por_dia`, entrenado con las tres cámaras: lo que no vio es ese día, no la cámara.*

**Detección: mAP@0.5:0.95**

| Modelo | Estrategia | Épocas | Global | PUCPR | UFPR04 | UFPR05 |
|---|---|---|---|---|---|---|
| YOLO11m | `oficial` | 30 | 0,990 | 0,989 | 0,994 | 0,986 |
| YOLO11m | `por_dia` | 18 | **0,924** | 0,855 | 0,971 | 0,979 |
| RT-DETR-l | `por_dia` | 27 | 0,856 | 0,796 | 0,924 | 0,976 |
| YOLO11m | `por_camara_<CAM>` (test = esa cámara) | 30 / 20 / 20 | – | 0,000 | 0,068 | 0,056 |

- A umbral de confianza fijo (0,25), el F1 global de `por_dia` es casi igual: 0,924 (YOLO11m) y 0,926 (RT-DETR-l). La diferencia está en qué tan ajustadas quedan las cajas.
- **Velocidad** (T4, FP16, batch 1, mediana de 200 imágenes): YOLO11m 13,6 ms (≈ 74 FPS) y RT-DETR-l 25,8 ms (≈ 39 FPS), unas 1,9 veces más lento.
  Se mide en una misma sesión (`results/latencia_misma_sesion.csv`); las latencias de los `metricas_*.csv` vienen de sesiones distintas.

**Porcentaje de ocupación** (`yolo11m_por_dia`, 1805 imágenes de test, conf 0,25; error en puntos porcentuales, pp)

| | MAE | Correlación |
|---|---|---|
| UFPR04 / UFPR05 | 0,02 / 0,16 pp | 1,000 |
| PUCPR | 12,6 pp (0,81 pp sin el día 2012-11-06) | 0,543 (0,997) |
| Global | 4,7 pp (**0,34 pp** sin ese día) | 0,886 (0,999) |

**Conclusiones**

1. **`oficial` infla la métrica** por *leakage* temporal: 0,990 contra 0,924 con `por_dia` (la caída se concentra en PUCPR).
2. **YOLO11m supera a RT-DETR-l** en precisión de cajas y es casi el doble de rápido; es el modelo de la demo y del cálculo de ocupación.
3. **No hay generalización a una cámara nueva:** con `por_camara_*` el mAP cae a 0,00–0,07. Para un estacionamiento nuevo hace falta *fine-tuning* con imágenes de ese lugar.
4. **Casi todo el error de PUCPR viene de un día (2012-11-06) con ground truth anómalo:** las etiquetas marcan ≈ 1 % de ocupación y las imágenes muestran el estacionamiento lleno
   (confirmado visualmente en una muestra aleatoria de 15 imágenes). Es un **análisis de sensibilidad**: las cifras oficiales son las del test completo. Sin ese día, el mAP@0.5:0.95
   de PUCPR pasa de 0,846 a 0,946 y el global de 0,921 a 0,962 (calculado en local, puede diferir en el segundo decimal de la tabla de arriba, medida en Colab).


## Cómo reproducir el flujo

### 1. Preparar los datos (`02_preparacion.ipynb`)

1. Dejar el dataset en `archive/` (ver sección Dataset) y abrir el notebook con el kernel de `.venv`.
2. Ejecutarlo completo (no necesita GPU). Genera `datasets/pklot_yolo/` con:

   | Archivo | Contenido |
   |---|---|
   | `images/all/`, `labels/all/` | imágenes limpias y etiquetas YOLO |
   | `annotations_clean.coco.json` | COCO limpio (ids 1 = `space-empty`, 2 = `space-occupied`) para torchvision |
   | `metadata.csv` | cámara, fecha, hora, ocupación y split de cada imagen en cada estrategia |
   | `<estrategia>_{train,valid,test}.txt` y `data_<estrategia>.yaml` | listas de archivos y configuración para Ultralytics |

3. Estrategias de split disponibles:

   | Estrategia | Qué mide |
   |---|---|
   | `oficial` | split de Roboflow (aleatorio por imagen, con *leakage* temporal; sirve para comparar con otros trabajos) |
   | `por_dia` | cada día completo cae en un único split: generalización a días nuevos |
   | `por_camara_PUCPR`, `por_camara_UFPR04`, `por_camara_UFPR05` | test = una cámara completa nunca vista: generalización a un estacionamiento nuevo |

4. Para entrenar en Colab, comprimir la carpeta de salida de modo que **dentro del zip quede `pklot_yolo/` en la raíz**:

   ```bash
   uv run python -c "import shutil; shutil.make_archive('datasets/pklot_yolo', 'zip', 'datasets', 'pklot_yolo')"
   ```

   Se ejecuta desde la raíz del repo y funciona igual en macOS y Windows (tarda unos minutos y genera ~1 GB).
   En Windows **no usar `Compress-Archive`**: guarda las rutas con `\` y en Colab no se descomprimen como carpetas.
   Antes de subirlo a Drive, conviene verificar que el zip no haya quedado vacío o cortado.
   Para que los resultados sean comparables entre integrantes,
   **todos deben usar el mismo zip**. El 03 imprime una huella de los splits (`DATASET_ID`) y la guarda en cada CSV de métricas:
   con el 02 actual tiene que dar `e60503c5`. Si da otro valor, el zip se generó con una versión anterior del 02.

### 2. Entrenar y evaluar (`03_entrenamiento_yolo.ipynb`)

**Opción A: Google Colab (recomendada)**

1. Subir `pklot_yolo.zip` a Google Drive en `Mi unidad/vpc2/pklot_yolo.zip` (la carpeta `vpc2` se crea a mano).
   Si el zip se comparte desde la unidad de otra persona, agregar un acceso directo a la propia unidad o cambiar `DRIVE_BASE` en el notebook.
2. Abrir el notebook en Colab: *Archivo, Abrir cuaderno, pestaña GitHub* (si el repo es privado, Colab pide autorización), o subir el `.ipynb` a mano.
3. *Entorno de ejecución, Cambiar tipo de entorno de ejecución, GPU (T4)*.
4. En la celda de configuración elegir `STRATEGY` y `MODEL` y ejecutar de arriba hacia abajo. Colab pide autorizar el acceso a Drive.
   El notebook descomprime el zip en el disco local de Colab (no se entrena leyendo desde Drive).

**Opción B: máquina local con GPU NVIDIA**

`uv sync` ya instala `torch` y `ultralytics` (para PyTorch con CUDA en Windows ver el comentario de `pyproject.toml`) y ejecutar el notebook:
detecta que no está en Colab y usa `datasets/pklot_yolo/` y `runs/` dentro del repo.

**Parámetros** (primera celda del notebook)

| Parámetro | Valor actual | Para qué sirve |
|---|---|---|
| `STRATEGY` | `por_dia` | estrategia de split (ver tabla de arriba) |
| `MODEL` | `yolo11m.pt` | pesos preentrenados en COCO; también `yolo11s.pt`, `rtdetr-l.pt`, etc. |
| `EPOCHS` / `PATIENCE` | 30 / 10 | máximo de épocas y *early stopping* sobre el mAP de validación |
| `FRACTION` | 1.0 | fracción del train a usar; bajarla sólo para pruebas rápidas |

Para comparar modelos o estrategias entre sí conviene **no cambiar** `EPOCHS`, `PATIENCE`, `IMGSZ` ni `BATCH`.

**Resultados** (en Drive, `Mi unidad/vpc2/runs/`)

- `<modelo>_<estrategia>/weights/best.pt` y `last.pt`, curvas y `results.csv`.
- `metricas_<modelo>_<estrategia>.csv`: precision, recall, F1, mAP@0.5, mAP@0.5:0.95 y milisegundos de inferencia, global, por clase y por cámara,
  junto con el `dataset_id` del zip usado.

**Subir los resultados al repo**

1. Descargar de Drive los `metricas_<modelo>_<estrategia>.csv` de `Mi unidad/vpc2/runs/` y copiarlos a `results/`.
2. Verificar que el `dataset_id` sea `e60503c5` en todos, commitear los CSV y pushear.
3. Los `best.pt` no se suben al repo (están en el `.gitignore`): quedan en Drive.

**Checklist de corridas** (misma configuración en todas; cambiar solo `STRATEGY` y `MODEL`)

| # | `MODEL` | `STRATEGY` | CSV esperado | Estado |
|---|---|---|---|---|
| # | `MODEL` | `STRATEGY` | CSV | Estado |
|---|---|---|---|---|
| 0 | `yolo11m.pt` | `por_dia` | `metricas_yolo11m_por_dia.csv` | [x] 18 épocas (early stopping) |
| 1 | `yolo11m.pt` | `oficial` | `metricas_yolo11m_oficial.csv` | [x] 30 épocas |
| 2 | `rtdetr-l.pt` | `por_dia` | `metricas_rtdetr-l_por_dia.csv` | [x] 27 épocas (early stopping) |
| 3 | `yolo11m.pt` | `por_camara_PUCPR` | `metricas_yolo11m_por_camara_PUCPR.csv` | [x] 30 épocas |
| 3 | `yolo11m.pt` | `por_camara_UFPR04` | `metricas_yolo11m_por_camara_UFPR04.csv` | [x] 20 épocas (cortó la cuota de Colab; mejor checkpoint en la época 13) |
| 3 | `yolo11m.pt` | `por_camara_UFPR05` | `metricas_yolo11m_por_camara_UFPR05.csv` | [x] 20 épocas (`EPOCHS = 20` por la cuota de Colab) |
| 4 | `rtdetr-l.pt` | `por_camara_PUCPR` | `metricas_rtdetr-l_por_camara_PUCPR.csv` | [ ] no realizada (opcional) |

Notas para RT-DETR-l:

- El notebook elige la clase `RTDETR` solo cuando `MODEL` contiene `rtdetr`.
- Pesa más que YOLO11m: medir la 1ª época antes de dejarlo correr. Si da CUDA OOM, bajar `BATCH` a 8 y anotarlo en el CSV/informe.
- Para latencia comparar `ms_total` (preproceso + inferencia + postproceso), porque YOLO paga NMS en el postproceso y RT-DETR no.
  Los CSV de `yolo11m_por_dia` y `yolo11m_por_camara_UFPR04/UFPR05` no tienen esas columnas (se evaluaron con una versión anterior de la celda de evaluación):
  la latencia comparable está en `results/latencia_misma_sesion.csv`.
- Para comparar latencia, correr todo en el mismo tipo de GPU (T4).

**Si Colab se corta durante el entrenamiento**

1. Reconectar y ejecutar en orden: configuración, sección 1 (monta Drive y descomprime el zip) y sección 2 (define `meta`).
2. **No ejecutar la celda de entrenamiento original**: reentrena desde cero y pisa los resultados guardados en Drive.
3. En la celda de reanudación poner `RESUME = True`, ejecutarla y luego continuar con las secciones 4 y 5.
   Con `RESUME = False` (valor por defecto) la celda no hace nada, así que se puede usar "Ejecutar todo" sin riesgo.

### 3. Comparativa (`04_comparativa.ipynb`)

No necesita GPU ni el dataset: junta los CSV de `results/` (solo acepta los que tienen `dataset_id = e60503c5`) y arma las tablas y gráficos.
Ejecutar las secciones 0 a 6 en local. La **sección 7** (umbral de confianza fijo, latencia en una misma sesión y figuras de PUCPR) es la única que necesita GPU:
se corre en Colab con `RUN_UMBRAL = True`, con el zip y los `best.pt` en Drive, y genera `umbral_*.csv` y `latencia_misma_sesion.csv` en `Mi unidad/vpc2/runs/`, que se copian a `results/`.

### 4. Porcentaje de ocupación (`05_ocupacion.ipynb`)

Corre en local. Necesita `datasets/pklot_yolo/` y el `best.pt` de `yolo11m_por_dia` en `runs/yolo11m_por_dia/weights/` (no está en el repo; se baja de Drive).
Si ya existe `results/ocupacion_por_dia.csv`, reutiliza la inferencia guardada y no necesita ni los pesos ni GPU (solo las figuras de la sección 6 usan el modelo).
La lógica está en `src/ocupacion.py` y se prueba con cajas sintéticas:

```bash
uv run python tests/test_ocupacion.py
```

### 5. Demo (`src/demo.py`)

Genera un timelapse de un día de una cámara, con las plazas en verde (libres) y rojo (ocupadas) y el % de ocupación actualizándose frame a frame:

```bash
uv run python src/demo.py --camara PUCPR --fecha 2012-09-17
```

Escribe `outputs/demo_PUCPR_2012-09-17.mp4` (no se versiona) y `docs/demo_ocupacion.gif`. Opciones: `--alpha` (suavizado del %, 1 = sin suavizar), `--conf`, `--fps`, `--gif-ancho`, `--gif-paso`.
Para una demo honesta conviene un día del test de `por_dia` (el script avisa si no lo es).

La segunda demo (UFPR05) se generó con:

```bash
uv run python src/demo.py --camara UFPR05 --fecha 2013-03-20 --gif docs/demo_UFPR05_2013-03-20.gif
```

## Hallazgos principales de la exploración

- Clases balanceadas (~53% libres / 47% ocupadas). La categoría `spaces` (id 0) no se usa.
- La cámara no viene en los metadatos, pero se recupera por la cantidad de plazas anotadas: PUCPR = 100, UFPR05 = 40, UFPR04 = 28.
- 274 imágenes sin anotaciones (UFPR04 vacío, error de etiquetado) → se descartan (quedan 12.142 imágenes).
- Solo un subconjunto de las plazas visibles está anotado, siempre el mismo por cámara (UFPR04 tiene dos disposiciones, porque cambió la vista): esa es la **ROI**, que `src/ocupacion.py` usa para contar solo las plazas con ground truth.
- Fuerte *leakage* temporal entre splits (frames a ~5 min de distancia) → se evalúa también con split por día y por cámara.

## Estado y próximos pasos

- [x] EDA (01)
- [x] Preparación de datos y estrategias de split (02)
- [x] Entrenamiento y evaluación de YOLO11m con `oficial`, `por_dia` y `por_camara_*` (03)
- [x] Segunda arquitectura (RT-DETR-l) con la misma configuración, sobre `por_dia`
- [x] Comparativa de métricas y tiempos de inferencia, con umbral fijo y latencia en una misma sesión (04)
- [x] Porcentaje de ocupación por imagen y definición de la ROI (05)
- [x] Demo: timelapse de un día de PUCPR con el % de ocupación (MP4 y GIF)
- [x] Paper en formato IEEE (`paper/main.pdf`)
