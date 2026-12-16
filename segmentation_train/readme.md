# Segmentation Train

Dataset y script de entrenamiento del modelo de segmentación de rejillas (`segmentation.pt`, basado en `YOLOv8n-seg`).

## Contenido

- `main.py`: genera `data.yaml` a partir de `classes.txt` y entrena `yolov8n-seg.pt` a `1024px` (`overlap_mask=False`, sin mosaic/mixup) para preservar varillas metálicas delgadas.
- `classes.txt`: lista de clases del segmentador (`rejilla`).
- `data.yaml`: configuración de dataset para Ultralytics.
- `images/` y `labels/`: imágenes anotadas y polígonos de segmentación en formato YOLO-Seg.
- `notes.json`: metadatos de exportación del etiquetado.

## Entrenamiento

```powershell
cd segmentation_train
..\MVP\backend\.venv\Scripts\python.exe main.py
```

Al finalizar, copiar `entrenamiento_rejilla/yolo_segmentation_rejilla_finas/weights/best.pt` a `MVP/backend/segmentation.pt`.
