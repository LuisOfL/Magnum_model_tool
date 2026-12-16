# Magnum Freezer Audit

Sistema de visión por computadora para auditoría de congeladores comerciales: estima inventario apilado mediante profundidad monocular y verifica el cumplimiento de planograma por familia/categoría.

![Arquitectura Serverless AWS](images_readme/arquitectura_aws_serverless.jpg)

## Estructura del repositorio

| Carpeta | Propósito | Documentación |
| :--- | :--- | :--- |
| `MVP/` | Aplicación web y backend FastAPI en producción/local | [MVP/README.md](MVP/README.md) |
| `MVP/backend/` | API REST, inferencia YOLO/Depth Anything y motor de planogramas | [MVP/backend/README.md](MVP/backend/README.md) |
| `planogram_builder/` | Editor HTML interactivo para diseñar plantillas de planograma (`3×1` a `5×3`) | [planogram_builder/README.md](planogram_builder/README.md) |
| `YOLO_detection_train/` | Entrenamiento del detector de productos (`YOLOv8-OBB`) y auto-etiquetador | [YOLO_detection_train/README.md](YOLO_detection_train/README.md) |
| `segmentation_train/` | Dataset y entrenamiento del segmentador de rejillas (`YOLOv8-Seg`) | [segmentation_train/README.md](segmentation_train/README.md) |
| `presentation/` | Material de presentación y recursos gráficos | [presentation/README.md](presentation/README.md) |
| `images_readme/` | Diagramas de arquitectura usados en documentación | — |

## Pipeline de auditoría

1. **Detección de productos (`best.pt`, YOLOv8n-OBB):** identifica los SKUs visibles en la capa superior (`conf=0.40`).
2. **Segmentación de rejillas (`segmentation.pt`, YOLOv8n-Seg):** segmenta barrotes y divisores estructurales de las canastillas (`conf=0.10`).
3. **Profundidad monocular (`Depth-Anything-V2-Small-hf`):** genera dos mapas en lote (imagen original y polígonos de canastilla) y ajusta un plano 3D coplanar robusto sobre los barrotes (`percentil 15`) para calibrar la altura de referencia.
4. **Estimación de inventario (`cKDTree` k-NN, `k=3`):** compara la profundidad de cada producto contra la referencia de rejilla más cercana (`max(0, prof_sku - prof_rejilla)`) y aplica las reglas de capacidad/paso por serie (`config.py`).
5. **Cumplimiento de planograma:** detecta la cuadrícula real de rejillas inclinadas (`x = m·y + b`), selecciona automáticamente la plantilla más parecida en `MVP/backend/static/planograms/referencias/` y evalúa el acomodo por familia (`MAGNUM`, `MORDISKO`, `PALETA`, `CORNETTO`, `BOTE`).

## Inicio rápido

```powershell
cd MVP\backend
.\.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000
```

- **Interfaz web:** `http://localhost:8000`
- **Documentación OpenAPI:** `http://localhost:8000/docs`
- **Health check:** `http://localhost:8000/health`
