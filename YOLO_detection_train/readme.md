# YOLO Detection Train

Pipeline de entrenamiento y herramientas de auto-etiquetado para el modelo de detección de productos (`best.pt`).

## Contenido

- `entrenar.py`: script de entrenamiento YOLOv8 con generación de splits `train.txt`/`val.txt`, `dataset.yaml` y data augmentation.
- `wrapper.py`: envoltorio auxiliar de inferencia/pruebas sobre pesos entrenados.
- `auto_labeler/`:
  - `auto_label_100.py`: auto-etiquetador por lotes usando **TTA en 4 rotaciones (`0°/90°/180°/270°`)** con `best.pt` + **YOLO-World** para detectar clases faltantes (`Cornetto`, `Bote / Pint`, `Producto sin clasificar`). Exporta `.txt` en formato YOLO-OBB y `review_state.json`.
  - `review_app.py` y `review_ui.html`: visor web interactivo (FastAPI en puerto `8001`) para revisar, corregir, aceptar o rechazar cada imagen y exportar el dataset validado en `dataset_aprobado/`.
- `auto_labeled_100/`: salida del lote de prueba de 100 imágenes (`labels/*.txt`, `classes.txt`, `review_state.json`).

## Uso del visor de revisión

```powershell
cd MVP\backend
.\.venv\Scripts\python.exe ..\..\YOLO_detection_train\auto_labeler\review_app.py
```

Abrir `http://localhost:8001` en el navegador.
