"""
Interfaz gráfica web para revisar, editar, aceptar o rechazar las etiquetas YOLO-OBB
generadas por auto_label_100.py y exportar el dataset aprobado listo para entrenar.
"""

import io
import json
import shutil
import threading
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "YOLO_detection_train" / "auto_labeled_100"
LABELS_DIR = DATA_DIR / "labels"
STATE_PATH = DATA_DIR / "review_state.json"
EXPORT_DIR = REPO_ROOT / "YOLO_detection_train" / "dataset_aprobado"
UI_HTML = Path(__file__).resolve().parent / "review_ui.html"

_LOCK = threading.Lock()

app = FastAPI(title="Magnum OBB Label Review Studio")


class BoxModel(BaseModel):
    id: str
    cls: int
    label: str
    conf: float = 1.0
    points: List[List[float]]  # 4 x [x, y] normalizados [0, 1]


class ItemUpdate(BaseModel):
    status: Optional[Literal["pending", "accepted", "rejected"]] = None
    boxes: Optional[List[BoxModel]] = None


def _load_state() -> dict:
    if not STATE_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No se encontró {STATE_PATH}. Ejecuta primero auto_label_100.py.",
        )
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def _save_state(state: dict) -> None:
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATE_PATH)


def _write_yolo_obb_txt(txt_path: Path, boxes: list[dict]) -> None:
    lines = []
    for b in boxes:
        pts = b["points"]
        coords = " ".join(f"{min(max(float(x), 0.0), 1.0):.6f} {min(max(float(y), 0.0), 1.0):.6f}" for x, y in pts)
        lines.append(f"{int(b['cls'])} {coords}")
    txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(UI_HTML, media_type="text/html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/state")
def get_state():
    with _LOCK:
        return _load_state()


@app.get("/api/image/{idx}")
def get_image(idx: int):
    with _LOCK:
        state = _load_state()
    items = state["items"]
    if idx < 0 or idx >= len(items):
        raise HTTPException(status_code=404, detail="Índice fuera de rango")
    img_path = Path(items[idx]["path"])
    if not img_path.exists():
        raise HTTPException(status_code=404, detail=f"Imagen no encontrada: {img_path}")

    # Aplicar EXIF transpose para coincidir 100% con las coordenadas guardadas
    with Image.open(img_path) as raw_im:
        pil_img = ImageOps.exif_transpose(raw_im).convert("RGB")
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=90)
    return Response(content=buf.getvalue(), media_type="image/jpeg")


@app.put("/api/item/{idx}")
def update_item(idx: int, payload: ItemUpdate):
    with _LOCK:
        state = _load_state()
        items = state["items"]
        if idx < 0 or idx >= len(items):
            raise HTTPException(status_code=404, detail="Índice fuera de rango")

        item = items[idx]
        classes = state["classes"]

        if payload.status is not None:
            item["status"] = payload.status

        if payload.boxes is not None:
            normalized_boxes = []
            for b in payload.boxes:
                d = b.model_dump()
                d["label"] = classes.get(str(d["cls"]), classes.get(d["cls"], d["label"]))
                normalized_boxes.append(d)
            item["boxes"] = normalized_boxes
            LABELS_DIR.mkdir(parents=True, exist_ok=True)
            _write_yolo_obb_txt(LABELS_DIR / f"{item['stem']}.txt", normalized_boxes)

        _save_state(state)
        return item


@app.post("/api/export")
def export_approved():
    with _LOCK:
        state = _load_state()

    accepted = [it for it in state["items"] if it["status"] == "accepted"]
    if not accepted:
        raise HTTPException(status_code=400, detail="No hay imágenes aceptadas todavía para exportar.")

    img_out = EXPORT_DIR / "images"
    lbl_out = EXPORT_DIR / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    total_boxes = 0
    for it in accepted:
        src_img = Path(it["path"])
        dst_img = img_out / it["filename"]
        if src_img.exists() and not dst_img.exists():
            shutil.copy2(src_img, dst_img)
        _write_yolo_obb_txt(lbl_out / f"{it['stem']}.txt", it["boxes"])
        total_boxes += len(it["boxes"])

    classes = state["classes"]
    ordered_ids = sorted((int(k), v) for k, v in classes.items())
    (EXPORT_DIR / "classes.txt").write_text(
        "\n".join(name for _, name in ordered_ids) + "\n",
        encoding="utf-8",
    )

    yaml_lines = [
        f"path: {EXPORT_DIR.as_posix()}",
        "train: images",
        "val: images",
        f"nc: {len(ordered_ids)}",
        "names:",
    ]
    for cid, name in ordered_ids:
        yaml_lines.append(f"  {cid}: '{name}'")
    (EXPORT_DIR / "dataset.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    return {
        "status": "ok",
        "export_dir": str(EXPORT_DIR),
        "accepted_images": len(accepted),
        "total_boxes": total_boxes,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001, reload=False)
