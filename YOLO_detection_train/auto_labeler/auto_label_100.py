"""
Auto-etiquetador Opción B (primeras 100 imágenes):
1. TTA multi-rotación (0°, 90°, 180°, 270°) con tu modelo YOLOv8n-OBB (best.pt, 26 clases)
   para recuperar paletas/sándwiches acostados o inclinados.
2. YOLO-World (open-vocabulary) para complementar con:
   - 26: Cornetto
   - 27: Bote / Pint
   - 28: Producto sin clasificar (cajas faltantes para reasignar SKU en 1 clic)
Genera etiquetas YOLO-OBB (.txt) y review_state.json para la interfaz gráfica de revisión.
"""

import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO, YOLOWorld

SOURCE_DIR = Path(r"C:\Users\dream\Desktop\imagenes_descargadas\imagenes_descargadas")
REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = REPO_ROOT / "MVP" / "backend" / "best.pt"
YW_PATH = REPO_ROOT / "MVP" / "backend" / "yolov8s-worldv2.pt"
OUTPUT_DIR = REPO_ROOT / "YOLO_detection_train" / "auto_labeled_100"
LABELS_DIR = OUTPUT_DIR / "labels"
STATE_PATH = OUTPUT_DIR / "review_state.json"

LIMIT = 100
OBB_CONF = 0.18
OBB_IOU = 0.45
OBB_IMGSZ = 640
FUSE_IOU = 0.42

YW_CONF = 0.04
YW_IOU = 0.45
YW_IMGSZ = 960
YW_OVERLAP_REJECT = 0.25

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Prompts para YOLO-World y su mapeo a las 3 clases nuevas (26, 27, 28)
YW_PROMPTS = [
    "ice cream cone", "cone",
    "cup", "bowl", "lid", "tub",
    "snack", "candy", "packet", "food",
]
YW_PROMPT_TO_CLS = {
    0: 26, 1: 26,          # Cornetto
    2: 27, 3: 27, 4: 27, 5: 27,  # Bote / Pint
    6: 28, 7: 28, 8: 28, 9: 28,  # Producto sin clasificar
}
EXTRA_CLASSES = {
    26: "Cornetto",
    27: "Bote / Pint",
    28: "Producto sin clasificar",
}


def natural_sort_key(path: Path):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def unrotate_points(pts: np.ndarray, angle_cw: int) -> np.ndarray:
    """Convierte coordenadas normalizadas [0,1] de una imagen rotada CW de vuelta a 0°."""
    x = pts[:, 0]
    y = pts[:, 1]
    if angle_cw == 0:
        return pts
    if angle_cw == 90:
        # Imagen rotada 90° en sentido horario (PIL ROTATE_270)
        return np.column_stack((y, 1.0 - x))
    if angle_cw == 180:
        return np.column_stack((1.0 - x, 1.0 - y))
    if angle_cw == 270:
        # Imagen rotada 270° en sentido horario (PIL ROTATE_90)
        return np.column_stack((1.0 - y, x))
    return pts


def poly_bbox(pts: np.ndarray):
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def bbox_iou(b1, b2) -> float:
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    a1 = max(0.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(0.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / max(a1 + a2 - inter, 1e-9)


def poly_iou(pts1: np.ndarray, pts2: np.ndarray) -> float:
    # Filtro rápido por AABB antes de calcular intersección exacta de polígonos
    b1 = poly_bbox(pts1)
    b2 = poly_bbox(pts2)
    if b1[2] <= b2[0] or b2[2] <= b1[0] or b1[3] <= b2[1] or b2[3] <= b1[1]:
        return 0.0
    p1 = (pts1 * 1000.0).astype(np.float32)
    p2 = (pts2 * 1000.0).astype(np.float32)
    area1 = float(cv2.contourArea(p1))
    area2 = float(cv2.contourArea(p2))
    if area1 <= 1e-6 or area2 <= 1e-6:
        return 0.0
    inter_area, _ = cv2.intersectConvexConvex(p1, p2)
    if inter_area <= 0.0:
        return 0.0
    return float(inter_area / max(area1 + area2 - inter_area, 1e-6))


def fuse_obb_detections(cands: list[dict], iou_thresh: float = FUSE_IOU) -> list[dict]:
    """NMS poligonal agnóstico de clase: conserva la caja de mayor confianza por producto."""
    cands.sort(key=lambda d: d["conf"], reverse=True)
    kept = []
    for c in cands:
        pts_c = c["_pts_np"]
        duplicate = False
        for k in kept:
            if poly_iou(pts_c, k["_pts_np"]) > iou_thresh:
                duplicate = True
                break
        if not duplicate:
            kept.append(c)
    return kept


def write_yolo_obb_txt(txt_path: Path, boxes: list[dict]) -> None:
    lines = []
    for b in boxes:
        pts = b["points"]
        coords = " ".join(f"{min(max(x, 0.0), 1.0):.6f} {min(max(y, 0.0), 1.0):.6f}" for x, y in pts)
        lines.append(f"{int(b['cls'])} {coords}")
    txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(f"No existe la carpeta de imágenes: {SOURCE_DIR}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"No existe el modelo: {MODEL_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)

    all_images = sorted(
        [p for p in SOURCE_DIR.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS],
        key=natural_sort_key,
    )
    selected = all_images[:LIMIT]
    print(f"Imágenes encontradas: {len(all_images)} | Procesando primeras: {len(selected)} (Opción B: TTA 4x + YOLO-World)")

    device = 0 if torch.cuda.is_available() else "cpu"
    obb_model = YOLO(str(MODEL_PATH))
    try:
        obb_model.fuse()
    except Exception:
        pass

    yw_model = YOLOWorld(str(YW_PATH) if YW_PATH.exists() else "yolov8s-worldv2.pt")
    yw_model.set_classes(YW_PROMPTS)

    class_names = {int(k): str(v) for k, v in obb_model.names.items()}
    class_names.update(EXTRA_CLASSES)

    (OUTPUT_DIR / "classes.txt").write_text(
        "\n".join(class_names[i] for i in sorted(class_names)) + "\n",
        encoding="utf-8",
    )

    items = []
    total_obb = 0
    total_yw = 0
    t0 = time.perf_counter()

    rotations = [
        (0, None),
        (90, Image.Transpose.ROTATE_270),
        (180, Image.Transpose.ROTATE_180),
        (270, Image.Transpose.ROTATE_90),
    ]

    with torch.inference_mode():
        for idx, img_path in enumerate(selected, start=1):
            with Image.open(img_path) as raw_im:
                pil_img = ImageOps.exif_transpose(raw_im).convert("RGB")
                width, height = pil_img.size

            # 1. TTA multi-rotación con best.pt (RGB via PIL)
            tta_cands = []
            for angle_cw, transpose_op in rotations:
                rot_img = pil_img if transpose_op is None else pil_img.transpose(transpose_op)
                res = obb_model(
                    rot_img,
                    conf=OBB_CONF,
                    iou=OBB_IOU,
                    agnostic_nms=True,
                    imgsz=OBB_IMGSZ,
                    device=device,
                    verbose=False,
                )[0]

                if res.obb is not None and len(res.obb) > 0:
                    cls_ids = res.obb.cls.cpu().numpy().astype(int)
                    confs = res.obb.conf.cpu().numpy()
                    polys_norm = res.obb.xyxyxyxyn.cpu().numpy()

                    for j in range(len(cls_ids)):
                        pts_orig = unrotate_points(polys_norm[j], angle_cw)
                        pts_orig = np.clip(pts_orig, 0.0, 1.0)
                        cid = int(cls_ids[j])
                        # Ligera preferencia por la orientación original (0°) en empates
                        score_bonus = 0.02 if angle_cw == 0 else 0.0
                        tta_cands.append({
                            "cls": cid,
                            "label": class_names.get(cid, f"Clase_{cid}"),
                            "conf": float(confs[j]) + score_bonus,
                            "conf_raw": round(float(confs[j]), 4),
                            "_pts_np": pts_orig,
                            "source": "best_pt",
                        })

            kept_obb = fuse_obb_detections(tta_cands, iou_thresh=FUSE_IOU)
            total_obb += len(kept_obb)

            # 2. YOLO-World (open-vocabulary) para Cornetto, Bote/Pint y productos faltantes
            yw_res = yw_model(
                pil_img,
                conf=YW_CONF,
                iou=YW_IOU,
                agnostic_nms=True,
                imgsz=YW_IMGSZ,
                device=device,
                verbose=False,
            )[0]

            kept_yw = []
            if yw_res.boxes is not None and len(yw_res.boxes) > 0:
                yw_cls = yw_res.boxes.cls.cpu().numpy().astype(int)
                yw_confs = yw_res.boxes.conf.cpu().numpy()
                yw_xyxyn = yw_res.boxes.xyxyn.cpu().numpy()

                for j in range(len(yw_cls)):
                    x1, y1, x2, y2 = map(float, yw_xyxyn[j])
                    area = max(0.0, (x2 - x1) * (y2 - y1))
                    # Descartar cajas gigantes (rejilla/congelador) o ruido diminuto
                    if area < 0.0025 or area > 0.16:
                        continue

                    pts_yw = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
                    # Solo agregar si NO traslapa con una detección ya cubierta por best.pt
                    overlaps = False
                    for k in kept_obb:
                        if poly_iou(pts_yw, k["_pts_np"]) > YW_OVERLAP_REJECT:
                            overlaps = True
                            break
                    if overlaps:
                        continue

                    mapped_cls = YW_PROMPT_TO_CLS.get(int(yw_cls[j]), 28)
                    kept_yw.append({
                        "cls": mapped_cls,
                        "label": class_names[mapped_cls],
                        "conf": float(yw_confs[j]),
                        "conf_raw": round(float(yw_confs[j]), 4),
                        "_pts_np": pts_yw,
                        "source": "yolo_world",
                    })

            kept_yw = fuse_obb_detections(kept_yw, iou_thresh=0.45)
            total_yw += len(kept_yw)

            all_boxes = []
            for j, b in enumerate(kept_obb + kept_yw, start=1):
                pts = [[round(float(x), 6), round(float(y), 6)] for x, y in b["_pts_np"]]
                all_boxes.append({
                    "id": f"b_{j}",
                    "cls": b["cls"],
                    "label": b["label"],
                    "conf": b["conf_raw"],
                    "points": pts,
                })

            write_yolo_obb_txt(LABELS_DIR / f"{img_path.stem}.txt", all_boxes)

            items.append({
                "index": idx - 1,
                "filename": img_path.name,
                "stem": img_path.stem,
                "path": str(img_path),
                "width": width,
                "height": height,
                "status": "pending",
                "boxes": all_boxes,
            })

            if idx % 10 == 0 or idx == len(selected):
                elapsed = time.perf_counter() - t0
                print(f"[{idx:3d}/{len(selected)}] {elapsed:.1f}s | best.pt(TTA): {total_obb} | YOLO-World: {total_yw}")

    state = {
        "source_dir": str(SOURCE_DIR),
        "output_dir": str(OUTPUT_DIR),
        "model_path": str(MODEL_PATH),
        "task": "obb",
        "mode": "option_b_tta4_yoloworld",
        "conf_thresh": OBB_CONF,
        "iou_thresh": OBB_IOU,
        "classes": class_names,
        "items": items,
    }
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(f"\nCompletado en {elapsed:.2f}s — {len(items)} imágenes | best.pt(TTA): {total_obb} + YOLO-World: {total_yw} = {total_obb + total_yw} cajas.")


if __name__ == "__main__":
    main()
