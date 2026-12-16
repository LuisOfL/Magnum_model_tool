# MVP Backend (FastAPI)

API de inferencia para estimación volumétrica de stock y validación de planograma.

## Arquitectura de módulos

| Archivo | Responsabilidad |
| :--- | :--- |
| `main.py` | Definición de rutas FastAPI, orquestación del pipeline de imágenes/videos y gestión de planogramas. |
| `models.py` | Carga única al arranque de `best.pt` (YOLO-OBB), `segmentation.pt` (YOLO-Seg) con fusión Conv+BN y `Depth-Anything-V2-Small-hf`. |
| `inference_utils.py` | Helpers compartidos entre imágenes y video: extracción de productos/rejillas YOLO, cálculo de stock, mapa de calor `INFERNO` y codificación JPEG base64. |
| `depth_utils.py` | Inferencia por lote de profundidad en cm, construcción de polígonos de canastillas, calibración de plano 3D global robusto y consultas espaciales `cKDTree` (`k=3`). |
| `video_utils.py` | Muestreo adaptativo de video con `cap.grab()`, generación de los 3 videos anotados (`.mp4`) y consolidación de máximos por SKU. |
| `planogram_utils.py` | Sincronización de `static/planograms/referencias/`, detección de cuadrícula con rectas inclinadas (`x = m·y + b`), selección automática de plantilla y evaluación por familia (`Modo 2`, con soporte muchos-a-uno para bloques macro). |
| `schematic_planogram.py` | Extractor determinista sin YOLO (RapidOCR + agrupación por marca padre + expansión de color en espacio Lab) para convertir esquemas PNG en mapas normalizados `[0, 1] × [0, 1]`. |
| `config.py` | Rutas de pesos y tablas de capacidad máxima / paso de profundidad (cm) por número de serie. |
| `rules.py` | Resolución con caché `lru_cache` de capacidad y paso de profundidad por SKU y serie. |
| `requirements.txt` | Dependencias Python del entorno virtual `.venv`. |
| `app.yaml` | Definición de comando de arranque para despliegue administrado. |

## Carpeta `static/`

- `static/planograms/referencias/`: imágenes PNG de referencia (`planograma_3x1.png`, `4x1`, `5x1`, `3x2`, `4x2`, `5x2`, `3x3`, `4x3`, `5x3`, `4x4`). Al detectar archivos nuevos o modificados, el backend regenera automáticamente su caché JSON en `static/planograms/planogram_<nombre>.json`.
- `static/videos/`: almacenamiento temporal de videos procesados servidos en `/videos/{filename}`.

## Endpoints principales

| Método | Ruta | Descripción |
| :--- | :--- | :--- |
| `GET` | `/` | Sirve `MVP/index.html`. |
| `GET` | `/health` | Verificación de salud (`{"status": "ok"}`). |
| `POST` | `/predict` | Recibe `file` (imagen o video) y `numero_serie`. Devuelve stock, desglose por detección, capas base64 y cumplimiento de planograma. |
| `GET` | `/planograms` | Sincroniza y lista todas las plantillas de referencia activas. |
| `GET` | `/planogram/{numero_serie}` | Consulta la plantilla asociada a una serie. |
| `POST` | `/planogram/reference` | Registra una nueva referencia (`modo_extraccion`: `esquematico` o `foto_yolo`). |
| `DELETE` | `/planogram/{numero_serie}` | Elimina una plantilla y su imagen de referencia. |

## Ejecución local

```powershell
cd MVP\backend
.\.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000
```
