from typing import Dict
import torch

# Parche de compatibilidad para Transformers y versiones de PyTorch < 2.6
if not hasattr(torch, "accelerator"):
    class _MockAccelerator:
        @staticmethod
        def current_accelerator():
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.accelerator = _MockAccelerator()

from ultralytics import YOLO
from transformers import pipeline
from config import MODEL_PATH, SEG_MODEL_PATH, CLASSES_PATH

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"No se encontró el modelo de detección: {MODEL_PATH}")

if not SEG_MODEL_PATH.exists():
    raise FileNotFoundError(f"No se encontró el modelo de segmentación: {SEG_MODEL_PATH}")

USE_CUDA = torch.cuda.is_available()
PIPELINE_DEVICE = 0 if USE_CUDA else -1
YOLO_DEVICE = 0 if USE_CUDA else "cpu"

if USE_CUDA:
    torch.backends.cudnn.benchmark = True

model = YOLO(str(MODEL_PATH))
seg_model = YOLO(str(SEG_MODEL_PATH))

# Fusionar capas Conv+BN de YOLO en arranque para acelerar la inferencia sin alterar resultados
try:
    model.fuse()
except Exception:
    pass
try:
    seg_model.fuse()
except Exception:
    pass

depth_estimator = pipeline(
    task="depth-estimation",
    model="depth-anything/Depth-Anything-V2-Small-hf",
    device=PIPELINE_DEVICE,
)
depth_model = depth_estimator.model.eval()
depth_processor = depth_estimator.image_processor
DEPTH_DEVICE = depth_model.device

CLASS_NAMES: Dict[int, str] = {}
if CLASSES_PATH.exists():
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        CLASS_NAMES = {i: line.strip() for i, line in enumerate(f) if line.strip()}