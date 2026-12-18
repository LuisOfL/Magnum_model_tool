# Magnum Freezer Audit

Sistema de visión por computadora para auditoría automatizada de congeladores comerciales (Holanda / Magnum). A partir de una **foto o video** del congelador, estima el **inventario apilado** mediante profundidad monocular y verifica el **cumplimiento de planograma por conjunto/familia** contra plantillas diseñadas con rejillas físicas.

![Arquitectura Serverless AWS](images_readme/arquitectura_aws_serverless.jpg)

---

## Flujo general del sistema

1. **Diseño de plantillas (`planogram_builder/`)**
   - El usuario elige la distribución física de rejillas del congelador (`3×1` a `5×3` y `4×4`).
   - Pinta zonas o sub-zonas detalladas (con sub-cuadrícula configurable `1×1` a `6×6` por espacio y soporte Deshacer/Rehacer) asignando la familia esperada (`MAGNUM`, `MORDISKO`, `PALETA`, `CORNETTO`, `BOTE`, `SOLERO`, `FRUTTARE`, `KIDS`).
   - Exporta un **PNG** de alto contraste (o lo envía directo al backend) a `MVP/backend/static/planograms/referencias/`.

2. **Extracción automática de referencias (`schematic_planogram.py`)**
   - Al consultar `/planograms` o auditar una foto, `sincronizar_carpeta_referencias` detecta imágenes nuevas o modificadas en `referencias/`.
   - Extrae las líneas divisorias físicas (rejillas) y lee cada bloque/sub-zona con `RapidOCR` + expansión de color en espacio CIE-Lab, guardando el mapa normalizado `[0, 1] × [0, 1]` en `static/planograms/planogram_<nombre>.json`.

3. **Auditoría por visión computacional (`POST /predict`)**
   - **Detección de productos (`best.pt`, YOLOv8n-OBB):** identifica los SKUs visibles en la capa superior (`conf=0.40`). Las clases se leen directamente de los metadatos embebidos en `best.pt`, y cada detección recibe su conjunto del planograma (`familia` y `subfamilia` opcional) mediante `resolver_conjunto_planograma`.
   - **Segmentación de rejillas (`segmentation.pt`, YOLOv8n-Seg):** segmenta los barrotes y divisores estructurales de las canastillas (`conf=0.10`).
   - **Profundidad monocular (`Depth-Anything-V2-Small-hf`):** calcula en lote el mapa de profundidad de la imagen original y de los polígonos de canastilla, ajustando un plano 3D robusto sobre las rejillas para calibrar la altura de referencia (`depth_utils.py`).
   - **Estimación de inventario (`inference_utils.py`):** compara la profundidad de cada SKU contra la rejilla más cercana (`cKDTree`, `k=3`) y calcula piezas faltantes y stock estimado usando capacidad máxima y paso de profundidad por serie (`config.py`, `rules.py`).
   - **Evaluación de planograma (`planogram_utils.py`):** detecta la cuadrícula real de rejillas (incluso inclinadas por perspectiva), selecciona automáticamente la plantilla más parecida y evalúa cada zona (`bien_acomodado`, `mal_acomodado`, `hueco`), considerando subconjuntos (`SOLERO`, `KIDS`, `FRUTTARE`) dentro de `PALETA`.

4. **Visualización y exportación (`MVP/index.html`)**
   - Muestra KPIs de inventario, las capas visuales (Detección, Segmentación, Profundidad SKUs, Plano de Rejilla), el mapa de cumplimiento de planograma, tablas filtrables y exportación a CSV.

---

## Estructura del repositorio

| Ruta | Propósito | Documentación |
| :--- | :--- | :--- |
| `MVP/` | Interfaz web del auditor (`index.html`), cliente Flet (`app.py`) y lanzador Databricks | [MVP/README.md](MVP/README.md) |
| `MVP/backend/` | API FastAPI, inferencia YOLO/Depth Anything, extractor OCR y motor de planogramas | [MVP/backend/README.md](MVP/backend/README.md) |
| `MVP/backend/static/planograms/referencias/` | Imágenes PNG de referencia de planogramas (una por plantilla) | — |
| `planogram_builder/` | Editor HTML interactivo de cuadrícula detallada y rejillas físicas | [planogram_builder/README.md](planogram_builder/README.md) |
| `YOLO_detection_train/` | Dataset, auto-etiquetador, app de revisión y entrenamiento de `YOLOv8-OBB` | [YOLO_detection_train/README.md](YOLO_detection_train/README.md) |
| `segmentation_train/` | Dataset y entrenamiento del segmentador de rejillas (`YOLOv8-Seg`) | [segmentation_train/readme.md](segmentation_train/readme.md) |
| `images_readme/` | Diagramas de arquitectura | — |
| `presentacion.html` | Presentación ejecutiva del proyecto | — |

---

## Inicio rápido

```powershell
cd MVP\backend
.\.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000
```

- **Aplicación web (MVP):** `http://localhost:8000`
- **Documentación OpenAPI:** `http://localhost:8000/docs`
- **Health check:** `http://localhost:8000/health`
- **Editor de planogramas:** abrir `planogram_builder/index.html` en el navegador.
