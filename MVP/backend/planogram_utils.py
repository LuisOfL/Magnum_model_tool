"""
Motor de Planograma — Cumplimiento por Familia / Categoría (Modo 2):
(MAGNUM, MORDISKO, PALETA, CORNETTO, BOTE, etc.)

Incluye:
- Indexación automática de una carpeta de imágenes de referencia (una por plantilla)
- Detección de la forma de la cuadrícula de rejillas en la foto auditada
- Selección automática de la plantilla de referencia más parecida por sus rejillas
- Evaluación de cumplimiento por Familia / Categoría zona por zona
"""

import json
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

FAMILIA_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "MAGNUM": (45, 90, 165),       # Bronce / espresso cálido
    "MORDISKO": (180, 110, 40),    # Azul acero
    "PALETA": (60, 155, 85),       # Verde bosque
    "CORNETTO": (50, 130, 220),    # Naranja cálido
    "BOTE": (150, 65, 160),        # Ciruela
    "SOLERO": (22, 184, 116),      # Verde lima
    "FRUTTARE": (0, 184, 230),     # Amarillo mango
    "KIDS": (108, 51, 214),        # Rosa / magenta
    "SIN_ASIGNAR": (140, 135, 125),
    "OTRO": (110, 110, 110),
}

# Mapa explícito de clases YOLO (best.pt) -> (conjunto_macro_planograma, subconjunto_opcional)
SKU_EXACTO_A_CONJUNTO: Dict[str, Tuple[str, Optional[str]]] = {
    "HOLANDA CHEMISSE PINA COCO 30X65ML": ("PALETA", None),
    "HOLANDA CHOCO CREM CHOCOLATE 30X78ML": ("PALETA", None),
    "HOLANDA CHOCO CREM FRESA 30X78ML": ("PALETA", None),
    "HOLANDA CONEJO PALETA 25X70ML": ("PALETA", "KIDS"),
    "HOLANDA FLAMIN HOT MPK 8X4X65ML": ("PALETA", "KIDS"),
    "HOLANDA HEL MORDISKO CAFE 24X105ML": ("MORDISKO", None),
    "HOLANDA HEL MORDISKO CLAS VAIN 24X105ML": ("MORDISKO", None),
    "HOLANDA HELADO MORDISKO CAJETA 24X105ML": ("MORDISKO", None),
    "HOLANDA MAGNUM ALMENDRAS 25X90ML": ("MAGNUM", None),
    "HOLANDA MAGNUM AVELLANAS CARAM 25X90ML": ("MAGNUM", None),
    "HOLANDA MAGNUM BLANCO ALMENDRAS 25X90ML": ("MAGNUM", None),
    "HOLANDA MAGNUM CH COOKIE REMIX 25X85ML": ("MAGNUM", None),
    "HOLANDA MAGNUM CHOC PRALINE": ("MAGNUM", None),
    "HOLANDA MAGNUM CLASICA 25X90ML": ("MAGNUM", None),
    "HOLANDA MAGNUM DOUBLE RASPBERRY 25X93ML": ("MAGNUM", None),
    "HOLANDA MAGNUM EUPHORIA CAFE VAI 25X90ML": ("MAGNUM", None),
    "HOLANDA MORDISKO HEL CHOCOAVELL 24X105ML": ("MORDISKO", None),
    "HOLANDA MORDISKO HEL OREO MPK 16X8X105ML": ("MORDISKO", None),
    "HOLANDA PLTA TWISTER CH 24X70ML": ("PALETA", "KIDS"),
    "HOLANDA SOLERO FRESA 30X65ML": ("PALETA", "SOLERO"),
    "HOLANDA SOLERO LIMON CITRUS MPK 8X4X65ML": ("PALETA", "SOLERO"),
    "HOLANDA SOLERO MOUSSE LIMON 25X75ML": ("PALETA", "SOLERO"),
    "HOLANDA SOLERO P FRUTOS ROJOS 25X94ML": ("PALETA", "SOLERO"),
    "KOLORIX SORPRESA": ("PALETA", "KIDS"),
    "Oreo Mordizco": ("MORDISKO", None),
    "Magnum clasica": ("MAGNUM", None),
    "Cornetto": ("CORNETTO", None),
    "Bote / Pint": ("BOTE", None),
}

_SKU_EXACTO_NORM: Dict[str, Tuple[str, Optional[str]]] = {
    k.strip().upper(): v for k, v in SKU_EXACTO_A_CONJUNTO.items()
}

COLOR_OK_BGR = (68, 155, 45)       # Verde
COLOR_BAD_BGR = (48, 48, 210)      # Rojo
COLOR_EMPTY_BGR = (25, 165, 235)   # Ámbar
COLOR_INFO_BGR = (165, 125, 60)    # Azul grisáceo (plantilla sin familia asignada)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def resolver_conjunto_planograma(sku: str) -> Tuple[str, Optional[str]]:
    """
    Devuelve (conjunto_macro, subconjunto_opcional) para cualquier SKU de YOLO o texto de planograma.
    Ejemplo: 'HOLANDA SOLERO FRESA 30X65ML' -> ('PALETA', 'SOLERO').
    Así coincide tanto con zonas 'PALETA' como con zonas específicas 'SOLERO'.
    """
    raw = (sku or "").strip()
    exact = _SKU_EXACTO_NORM.get(raw.upper())
    if exact is not None:
        return exact

    s = raw.lower()
    if "magnum" in s:
        return "MAGNUM", None
    if "cornetto" in s or "corneto" in s or "cono" in s:
        return "CORNETTO", None
    if "mordisko" in s or "mordizco" in s or "eskibon" in s or (
        "oreo" in s and "cornetto" not in s and "bote" not in s and "pint" not in s
    ):
        return "MORDISKO", None
    if "bote" in s or "pint" in s or "litro" in s or "viennetta" in s or "tapa" in s:
        return "BOTE", None
    if "solero" in s:
        return "PALETA", "SOLERO"
    if "fruttare" in s:
        return "PALETA", "FRUTTARE"
    if "kids" in s or any(k in s for k in ("kolorix", "twister", "conejo", "flamin", "mini")):
        return "PALETA", "KIDS"
    if any(k in s for k in (
        "paleta", "plta", "choco crem", "chemisse", "tablito", "chicabon", "brigadeiro", "frutilly",
    )):
        return "PALETA", None
    return "OTRO", None


def clasificar_familia_sku(sku: str) -> str:
    """Mapea un nombre de SKU detallado a su conjunto principal del planograma."""
    familia, _ = resolver_conjunto_planograma(sku)
    return familia


def coincide_conjunto_planograma(prod: Dict, familia_esperada: str) -> bool:
    """Evalúa si una detección YOLO pertenece al conjunto esperado por una zona del planograma."""
    esp = (familia_esperada or "OTRO").upper().strip()
    fam = (prod.get("familia") or clasificar_familia_sku(prod.get("nombre", ""))).upper().strip()
    sub = prod.get("subfamilia")
    if sub is None and prod.get("nombre"):
        _, sub = resolver_conjunto_planograma(prod["nombre"])
    return fam == esp or (sub is not None and sub.upper().strip() == esp)


def _sanitizar_serie(numero_serie: str) -> str:
    limpia = re.sub(r"[^a-zA-Z0-9_-]", "_", (numero_serie or "DEFAULT").strip())
    return limpia or "DEFAULT"


def ruta_planograma(planogram_dir: Path, numero_serie: str) -> Path:
    planogram_dir.mkdir(parents=True, exist_ok=True)
    return planogram_dir / f"planogram_{_sanitizar_serie(numero_serie)}.json"


def calcular_marco_congelador(
    productos: List[Dict],
    rejillas: List[Dict],
    ancho: int,
    alto: int,
) -> Tuple[float, float, float, float]:
    """
    Calcula el marco real del congelador combinando las rejillas segmentadas y los productos
    detectados [x_min, y_min, x_max, y_max], evitando que el mapa del planograma se encoja
    cuando una canastilla contiene productos aún no detectados o huecos.
    """
    xs: List[float] = []
    ys: List[float] = []

    for r in rejillas:
        xs.extend([float(r["x1"]), float(r["x2"])])
        ys.extend([float(r["y1"]), float(r["y2"])])

    for p in productos:
        xs.extend([float(p["x1"]), float(p["x2"])])
        ys.extend([float(p["y1"]), float(p["y2"])])

    if not xs or not ys:
        return 0.0, 0.0, float(ancho), float(alto)

    fx1 = max(0.0, min(xs))
    fy1 = max(0.0, min(ys))
    fx2 = min(float(ancho), max(xs))
    fy2 = min(float(alto), max(ys))

    if (fx2 - fx1) < 20.0 or (fy2 - fy1) < 20.0:
        return 0.0, 0.0, float(ancho), float(alto)
    return fx1, fy1, fx2, fy2


def crear_mapa_planograma(
    productos: List[Dict],
    rejillas: List[Dict],
    ancho: int,
    alto: int,
    numero_serie: str,
) -> Dict:
    """
    Construye el mapa de zonas del planograma en coordenadas normalizadas [0, 1] x [0, 1]
    a partir de las detecciones sobre la imagen de referencia.
    """
    fx1, fy1, fx2, fy2 = calcular_marco_congelador(productos, rejillas, ancho, alto)
    fw = max(fx2 - fx1, 1.0)
    fh = max(fy2 - fy1, 1.0)

    # Ordenar zonas de izquierda a derecha y de arriba a abajo para lectura natural
    prods_ordenados = sorted(
        productos,
        key=lambda p: (round(((p["x_centro"] - fx1) / fw) * 6), (p["y_centro"] - fy1) / fh),
    )

    zonas = []
    conteo_familias: Dict[str, int] = {}

    for idx, prod in enumerate(prods_ordenados, start=1):
        nx1 = float(np.clip((prod["x1"] - fx1) / fw, 0.0, 1.0))
        ny1 = float(np.clip((prod["y1"] - fy1) / fh, 0.0, 1.0))
        nx2 = float(np.clip((prod["x2"] - fx1) / fw, 0.0, 1.0))
        ny2 = float(np.clip((prod["y2"] - fy1) / fh, 0.0, 1.0))
        ncx = (nx1 + nx2) * 0.5
        ncy = (ny1 + ny2) * 0.5

        sku = prod["nombre"]
        familia = clasificar_familia_sku(sku)
        conteo_familias[familia] = conteo_familias.get(familia, 0) + 1

        zonas.append({
            "id": f"Z{idx:02d}",
            "bbox_norm": [round(nx1, 5), round(ny1, 5), round(nx2, 5), round(ny2, 5)],
            "cx_norm": round(ncx, 5),
            "cy_norm": round(ncy, 5),
            "sku_esperado": sku,
            "familia_esperada": familia,
            "confianza_ref": round(float(prod.get("confianza", 1.0)), 3),
        })

    return {
        "numero_serie": numero_serie or "DEFAULT",
        "ancho_ref": ancho,
        "alto_ref": alto,
        "marco_ref": [round(fx1, 1), round(fy1, 1), round(fx2, 1), round(fy2, 1)],
        "total_zonas": len(zonas),
        "familias": conteo_familias,
        "zonas": zonas,
    }


def guardar_planograma(planogram_dir: Path, planograma: Dict) -> Path:
    path = ruta_planograma(planogram_dir, planograma["numero_serie"])
    path.write_text(json.dumps(planograma, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def cargar_planograma(planogram_dir: Path, numero_serie: str) -> Optional[Dict]:
    path = ruta_planograma(planogram_dir, numero_serie)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    # Respaldo: si no hay planograma para esta serie específica, intentar DEFAULT
    if (numero_serie or "DEFAULT") != "DEFAULT":
        default_path = ruta_planograma(planogram_dir, "DEFAULT")
        if default_path.exists():
            return json.loads(default_path.read_text(encoding="utf-8"))
    return None


def eliminar_planograma(planogram_dir: Path, numero_serie: str) -> bool:
    eliminado = False
    path = ruta_planograma(planogram_dir, numero_serie)
    if path.exists():
        path.unlink()
        eliminado = True
    # Si existe una imagen en la carpeta de referencias con el mismo nombre base, también eliminarla
    refs_dir = planogram_dir / "referencias"
    serie_san = _sanitizar_serie(numero_serie)
    if refs_dir.exists():
        for img_path in refs_dir.iterdir():
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS and _sanitizar_serie(img_path.stem) == serie_san:
                img_path.unlink()
                eliminado = True
    return eliminado


def carpeta_referencias(planogram_dir: Path) -> Path:
    refs_dir = planogram_dir / "referencias"
    refs_dir.mkdir(parents=True, exist_ok=True)
    return refs_dir


def sincronizar_carpeta_referencias(
    planogram_dir: Path,
    extractor_fn: Callable[[np.ndarray, str], Dict],
) -> List[Dict]:
    """
    Escanea static/planograms/referencias/ buscando imágenes de referencia (una por plantilla).
    Si una imagen es nueva o más reciente que su JSON en caché, la procesa y guarda el JSON.
    Devuelve únicamente los planogramas que tienen una imagen real en la carpeta de referencias.
    """
    refs_dir = carpeta_referencias(planogram_dir)
    series_validas: Dict[str, str] = {}
    for img_path in sorted(refs_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        serie = _sanitizar_serie(img_path.stem)
        series_validas[serie] = img_path.name
        json_path = ruta_planograma(planogram_dir, serie)
        necesita_procesar = (not json_path.exists()) or (img_path.stat().st_mtime > json_path.stat().st_mtime)
        if not necesita_procesar:
            continue
        try:
            data = np.fromfile(str(img_path), dtype=np.uint8)
            img_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img_bgr is None:
                continue
            plano = extractor_fn(img_bgr, serie)
            plano["numero_serie"] = serie
            plano["archivo_referencia"] = img_path.name
            plano["origen"] = "carpeta_referencias"
            guardar_planograma(planogram_dir, plano)
        except Exception as err:
            print(f"[planogram_utils] No se pudo procesar referencia {img_path.name}: {err}")

    if not series_validas:
        return listar_planogramas(planogram_dir)

    filtrados: List[Dict] = []
    for plano in listar_planogramas(planogram_dir):
        serie_p = _sanitizar_serie(plano.get("numero_serie", ""))
        if serie_p in series_validas:
            plano["archivo_referencia"] = series_validas[serie_p]
            filtrados.append(plano)
    return filtrados


def listar_planogramas(planogram_dir: Path) -> List[Dict]:
    planogram_dir.mkdir(parents=True, exist_ok=True)
    items: List[Dict] = []
    for jp in sorted(planogram_dir.glob("planogram_*.json")):
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
            if data.get("zonas"):
                items.append(data)
        except Exception:
            continue
    return items


def _agrupar_posiciones_1d(vals: List[float], gap: float = 0.08) -> List[float]:
    if not vals:
        return []
    sv = sorted(vals)
    grupos: List[List[float]] = [[sv[0]]]
    for v in sv[1:]:
        if v - grupos[-1][-1] <= gap:
            grupos[-1].append(v)
        else:
            grupos.append([v])
    return [round(float(np.mean(g)), 5) for g in grupos]


def inferir_grid_de_planograma(planograma: Dict) -> Dict:
    """Devuelve {cols, rows, v_dividers_norm, h_dividers_norm} para cualquier plantilla."""
    grid = planograma.get("grid")
    if grid and isinstance(grid, dict) and grid.get("cols") and grid.get("rows"):
        return {
            "cols": int(grid["cols"]),
            "rows": int(grid["rows"]),
            "v_dividers_norm": [float(v) for v in grid.get("v_dividers_norm", [])],
            "h_dividers_norm": [float(h) for h in grid.get("h_dividers_norm", [])],
        }

    zonas = planograma.get("zonas", [])
    v_cands: List[float] = []
    h_cands: List[float] = []
    for z in zonas:
        x1, y1, x2, y2 = z["bbox_norm"]
        if 0.07 < x1 < 0.93:
            v_cands.append(float(x1))
        if 0.07 < x2 < 0.93:
            v_cands.append(float(x2))
        if 0.07 < y1 < 0.93:
            h_cands.append(float(y1))
        if 0.07 < y2 < 0.93:
            h_cands.append(float(y2))

    v_norm = _agrupar_posiciones_1d(v_cands, gap=0.07)
    h_norm = _agrupar_posiciones_1d(h_cands, gap=0.07)
    return {
        "cols": len(v_norm) + 1,
        "rows": len(h_norm) + 1,
        "v_dividers_norm": v_norm,
        "h_dividers_norm": h_norm,
    }


def extraer_rejillas_grid_de_detecciones(
    rejillas: List[Dict],
    productos: List[Dict],
    ancho: int,
    alto: int,
) -> Dict:
    """
    Convierte las rejillas segmentadas por YOLO en una firma de cuadrícula normalizada:
    {cols, rows, v_dividers_norm, h_dividers_norm, total_segmentos_v, total_segmentos_h}.

    Soporta barrotes inclinados por perspectiva ajustando rectas x = m*y + b (verticales)
    y y = m*x + b (horizontales) sobre cada segmento y agrupando los tramos del mismo barrote.
    """
    xs: List[float] = []
    ys: List[float] = []
    # Usar primero las rejillas para definir el marco real de las canastillas
    for r in rejillas:
        xs.extend([float(r["x1"]), float(r["x2"])])
        ys.extend([float(r["y1"]), float(r["y2"])])
    if not xs or not ys:
        for p in productos:
            xs.extend([float(p["x1"]), float(p["x2"])])
            ys.extend([float(p["y1"]), float(p["y2"])])

    if not xs or not ys:
        return {
            "cols": 1, "rows": 1,
            "v_dividers_norm": [], "h_dividers_norm": [],
            "total_segmentos_v": 0, "total_segmentos_h": 0,
        }

    fx1, fy1 = max(0.0, min(xs)), max(0.0, min(ys))
    fx2, fy2 = min(float(ancho), max(xs)), min(float(alto), max(ys))
    fw = max(fx2 - fx1, 1.0)
    fh = max(fy2 - fy1, 1.0)
    x_mid_ref = fx1 + fw * 0.50
    y_mid_ref = fy1 + fh * 0.55

    vert_segs: List[Dict] = []
    horiz_segs: List[Dict] = []

    for r in rejillas:
        x1, y1, x2, y2 = float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])
        bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
        mask = r.get("mask")

        # Segmento vertical (incluye barrotes inclinados en perspectiva)
        if bh >= bw * 1.35 and (bh / fh) >= 0.06:
            x_mid = (x1 + x2) * 0.5
            if mask is not None and mask.shape[:2] == (alto, ancho):
                ix1, iy1 = max(0, int(x1) - 2), max(0, int(y1) - 2)
                ix2, iy2 = min(ancho, int(np.ceil(x2)) + 2), min(alto, int(np.ceil(y2)) + 2)
                sub_ys, sub_xs = np.nonzero(mask[iy1:iy2, ix1:ix2] > 0.5)
                if sub_xs.size >= 10:
                    mxs = sub_xs + ix1
                    mys = sub_ys + iy1
                    if float(mys.max() - mys.min()) > fh * 0.08:
                        m, _ = np.polyfit(mys.astype(np.float64), mxs.astype(np.float64), 1)
                        m = float(np.clip(m, -0.32, 0.32))
                        b = float(np.median(mxs - m * mys))
                        x_mid = m * y_mid_ref + b
                    else:
                        x_mid = float(np.median(mxs))

            x_norm = (x_mid - fx1) / fw
            vert_segs.append({"pos": x_norm, "span": bh / fh, "y1": y1, "y2": y2})

        # Segmento horizontal (barras transversales)
        elif bw >= bh * 1.35 and (bw / fw) >= 0.06:
            y_mid = (y1 + y2) * 0.5
            if mask is not None and mask.shape[:2] == (alto, ancho):
                ix1, iy1 = max(0, int(x1) - 2), max(0, int(y1) - 2)
                ix2, iy2 = min(ancho, int(np.ceil(x2)) + 2), min(alto, int(np.ceil(y2)) + 2)
                sub_ys, sub_xs = np.nonzero(mask[iy1:iy2, ix1:ix2] > 0.5)
                if sub_xs.size >= 10:
                    mxs = sub_xs + ix1
                    mys = sub_ys + iy1
                    if float(mxs.max() - mxs.min()) > fw * 0.08:
                        m, _ = np.polyfit(mxs.astype(np.float64), mys.astype(np.float64), 1)
                        m = float(np.clip(m, -0.25, 0.25))
                        b = float(np.median(mys - m * mxs))
                        y_mid = m * x_mid_ref + b
                    else:
                        y_mid = float(np.median(mys))

            y_norm = (y_mid - fy1) / fh
            horiz_segs.append({"pos": y_norm, "span": bw / fw, "x1": x1, "x2": x2})

    def _cluster_divisores(segs: List[Dict], gap: float, min_span_total: float, margen_borde: float) -> List[float]:
        if not segs:
            return []
        ordenados = sorted(segs, key=lambda s: s["pos"])
        clusters: List[List[Dict]] = [[ordenados[0]]]
        for s in ordenados[1:]:
            mean_pos = float(np.mean([c["pos"] for c in clusters[-1]]))
            if abs(s["pos"] - mean_pos) <= gap:
                clusters[-1].append(s)
            else:
                clusters.append([s])

        divisores: List[float] = []
        for cl in clusters:
            total_span = sum(c["span"] for c in cl)
            pos_media = float(np.average([c["pos"] for c in cl], weights=[max(c["span"], 0.01) for c in cl]))
            if total_span >= min_span_total and margen_borde < pos_media < (1.0 - margen_borde):
                divisores.append(round(pos_media, 5))
        return divisores

    # Agrupar segmentos del mismo barrote; ignorar paredes exteriores (< 0.08 o > 0.92)
    v_norm = _cluster_divisores(vert_segs, gap=0.075, min_span_total=0.18, margen_borde=0.08)
    # Para horizontales ignorar borde superior/inferior del congelador (< 0.14 o > 0.86)
    h_norm = _cluster_divisores(horiz_segs, gap=0.08, min_span_total=0.28, margen_borde=0.14)

    # Respaldo con HoughLinesP sobre máscara combinada solo si no se detectó ningún segmento individual
    if not v_norm and not h_norm:
        rx1, ry1 = max(0, int(round(fx1))), max(0, int(round(fy1)))
        rx2, ry2 = min(int(ancho), int(round(fx2))), min(int(alto), int(round(fy2)))
        sub_h, sub_w = ry2 - ry1, rx2 - rx1
        if sub_h > 20 and sub_w > 20:
            union_mask = np.zeros((sub_h, sub_w), dtype=np.uint8)
            for r in rejillas:
                mask = r.get("mask")
                if mask is not None and mask.shape[:2] == (alto, ancho):
                    union_mask |= (mask[ry1:ry2, rx1:rx2] > 0.5).astype(np.uint8) * 255
            lines = cv2.HoughLinesP(
                union_mask, 1, np.pi / 180,
                threshold=40,
                minLineLength=max(20, int(min(sub_w, sub_h) * 0.22)),
                maxLineGap=25,
            )
            if lines is not None:
                v_fb, h_fb = [], []
                for ln in lines[:, 0]:
                    lx1, ly1, lx2, ly2 = map(float, ln)
                    dx, dy = abs(lx2 - lx1), abs(ly2 - ly1)
                    if dy > dx * 2.0:
                        xn = ((lx1 + lx2) * 0.5) / max(sub_w, 1)
                        if 0.08 < xn < 0.92:
                            v_fb.append(xn)
                    elif dx > dy * 2.0:
                        yn = ((ly1 + ly2) * 0.5) / max(sub_h, 1)
                        if 0.14 < yn < 0.86:
                            h_fb.append(yn)
                v_norm = _agrupar_posiciones_1d(v_fb, gap=0.075)
                h_norm = _agrupar_posiciones_1d(h_fb, gap=0.08)

    return {
        "cols": len(v_norm) + 1,
        "rows": len(h_norm) + 1,
        "v_dividers_norm": v_norm,
        "h_dividers_norm": h_norm,
        "total_segmentos_v": len(vert_segs),
        "total_segmentos_h": len(horiz_segs),
    }


def _similitud_lineas_1d(det: List[float], ref: List[float]) -> float:
    """
    Calcula similitud [0, 1] entre dos conjuntos de posiciones de divisores normalizados en (0, 1).
    Penaliza diferencia en el número de líneas y desalineación posicional.
    """
    if len(det) == 0 and len(ref) == 0:
        return 1.0
    if len(det) == 0 or len(ref) == 0:
        diff = abs(len(det) - len(ref))
        return max(0.0, 0.35 - 0.12 * diff)

    # Penalización por cantidad distinta de divisores
    count_sim = 1.0 - (abs(len(det) - len(ref)) / max(len(det), len(ref), 1))

    # Alineación bidireccional por distancia al divisor más cercano
    d_det_to_ref = [min(abs(a - b) for b in ref) for a in det]
    d_ref_to_det = [min(abs(b - a) for a in det) for b in ref]
    mean_dist = float(np.mean(d_det_to_ref + d_ref_to_det))
    pos_sim = max(0.0, 1.0 - mean_dist * 3.5)

    return float(0.65 * count_sim + 0.35 * pos_sim)


def calcular_similitud_grid(grid_det: Dict, grid_ref: Dict) -> float:
    """Devuelve similitud en porcentaje [0, 100] entre dos formas de cuadrícula."""
    sim_v = _similitud_lineas_1d(grid_det.get("v_dividers_norm", []), grid_ref.get("v_dividers_norm", []))
    sim_h = _similitud_lineas_1d(grid_det.get("h_dividers_norm", []), grid_ref.get("h_dividers_norm", []))
    # Comparación exacta de forma de celdas (cols, rows)
    det_cells = grid_det.get("cols", 1) * grid_det.get("rows", 1)
    ref_cells = grid_ref.get("cols", 1) * grid_ref.get("rows", 1)
    cell_sim = min(det_cells, ref_cells) / max(det_cells, ref_cells, 1)

    score = (0.42 * sim_v + 0.42 * sim_h + 0.16 * cell_sim) * 100.0
    return round(float(np.clip(score, 0.0, 100.0)), 1)


def seleccionar_planograma_mas_parecido(
    plantillas: List[Dict],
    rejillas: List[Dict],
    productos: List[Dict],
    ancho: int,
    alto: int,
    numero_serie_preferida: Optional[str] = None,
) -> Tuple[Optional[Dict], Optional[Dict]]:
    """
    Compara la forma de las rejillas detectadas en la imagen contra todas las plantillas
    de referencia disponibles y devuelve (mejor_plantilla, info_match).
    """
    if not plantillas:
        return None, None

    grid_det = extraer_rejillas_grid_de_detecciones(rejillas, productos, ancho, alto)
    hay_rejillas_det = bool(grid_det["v_dividers_norm"] or grid_det["h_dividers_norm"])
    serie_pref = _sanitizar_serie(numero_serie_preferida or "DEFAULT")

    candidatos = []
    for tpl in plantillas:
        grid_ref = inferir_grid_de_planograma(tpl)
        sim_0 = calcular_similitud_grid(grid_det, grid_ref)
        # Probar también forma rotada 90° (cols <-> rows) por si la foto está girada
        grid_ref_90 = {
            "cols": grid_ref["rows"],
            "rows": grid_ref["cols"],
            "v_dividers_norm": grid_ref["h_dividers_norm"],
            "h_dividers_norm": grid_ref["v_dividers_norm"],
        }
        sim_90 = calcular_similitud_grid(grid_det, grid_ref_90)
        sim = max(sim_0, sim_90)
        es_pref = _sanitizar_serie(tpl.get("numero_serie", "")) == serie_pref

        # Bonus mínimo para desempatar si el usuario eligió una serie explícita o si tiene familias asignadas
        tie_bonus = (0.2 if es_pref else 0.0) + (0.05 if tpl.get("tiene_familias", True) else 0.0)
        candidatos.append({
            "planograma": tpl,
            "grid_ref": grid_ref,
            "similitud_pct": sim,
            "score_orden": sim + tie_bonus if hay_rejillas_det else (100.0 if es_pref else sim),
        })

    candidatos.sort(key=lambda c: c["score_orden"], reverse=True)
    mejor = candidatos[0]

    info_match = {
        "plantilla_seleccionada": mejor["planograma"].get("numero_serie", "DEFAULT"),
        "archivo_referencia": mejor["planograma"].get("archivo_referencia"),
        "similitud_rejillas_pct": mejor["similitud_pct"],
        "metodo_seleccion": "rejillas_auto" if hay_rejillas_det else "respaldo_serie",
        "rejillas_detectadas_grid": {
            "cols": grid_det["cols"],
            "rows": grid_det["rows"],
            "v_dividers_norm": grid_det["v_dividers_norm"],
            "h_dividers_norm": grid_det["h_dividers_norm"],
        },
        "plantilla_grid": mejor["grid_ref"],
        "candidatos_evaluados": [
            {
                "id": c["planograma"].get("numero_serie", "DEFAULT"),
                "archivo": c["planograma"].get("archivo_referencia"),
                "grid": f"{c['grid_ref']['cols']}x{c['grid_ref']['rows']}",
                "similitud_pct": c["similitud_pct"],
            }
            for c in candidatos[:10]
        ],
    }

    return mejor["planograma"], info_match


def _dibujar_etiqueta(img: np.ndarray, texto: str, x: int, y: int, color_bgr: Tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48
    thickness = 1
    (tw, th), _ = cv2.getTextSize(texto, font, scale, thickness)
    h, w = img.shape[:2]
    tx = max(2, min(w - tw - 8, x))
    ty = max(th + 8, min(h - 4, y))
    cv2.rectangle(img, (tx - 2, ty - th - 6), (tx + tw + 6, ty + 2), color_bgr, -1)
    cv2.putText(img, texto, (tx + 2, ty - 3), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def _dibujar_rectangulo_punteado(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color_bgr: Tuple[int, int, int],
    thickness: int = 2,
    dash: int = 10,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color_bgr, thickness)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color_bgr, thickness)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color_bgr, thickness)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color_bgr, thickness)


def _nombre_corto(sku: str) -> str:
    s = re.sub(r"^HOLANDA\s+", "", sku or "", flags=re.IGNORECASE)
    s = re.sub(r"\s+\d+X\d+ML$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+MPK.*$", "", s, flags=re.IGNORECASE)
    return s[:22]


def renderizar_mapa_referencia_bgr(img_bgr: np.ndarray, planograma: Dict) -> np.ndarray:
    """Dibuja el mapa de zonas generado sobre la imagen de referencia."""
    canvas = img_bgr.copy()
    fx1, fy1, fx2, fy2 = planograma["marco_ref"]
    fw = max(fx2 - fx1, 1.0)
    fh = max(fy2 - fy1, 1.0)

    cv2.rectangle(canvas, (int(fx1), int(fy1)), (int(fx2), int(fy2)), (180, 160, 130), 2)

    overlay = canvas.copy()
    for z in planograma["zonas"]:
        nx1, ny1, nx2, ny2 = z["bbox_norm"]
        x1, y1 = int(fx1 + nx1 * fw), int(fy1 + ny1 * fh)
        x2, y2 = int(fx1 + nx2 * fw), int(fy1 + ny2 * fh)
        col = FAMILIA_COLORS_BGR.get(z["familia_esperada"], FAMILIA_COLORS_BGR["OTRO"])
        cv2.rectangle(overlay, (x1, y1), (x2, y2), col, -1)
    cv2.addWeighted(overlay, 0.20, canvas, 0.80, 0, canvas)

    es_denso = len(planograma["zonas"]) > 25
    for z in planograma["zonas"]:
        nx1, ny1, nx2, ny2 = z["bbox_norm"]
        x1, y1 = int(fx1 + nx1 * fw), int(fy1 + ny1 * fh)
        x2, y2 = int(fx1 + nx2 * fw), int(fy1 + ny2 * fh)
        col = FAMILIA_COLORS_BGR.get(z["familia_esperada"], FAMILIA_COLORS_BGR["OTRO"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
        tag = z["id"] if es_denso else f"{z['id']} {z['familia_esperada']}: {_nombre_corto(z['sku_esperado'])}"
        _dibujar_etiqueta(canvas, tag, x1 + 2, y1 + 16, col)

    return canvas


def _iou_norm(b1: List[float], b2: List[float]) -> float:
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


def _rotar_bbox_norm(bbox: List[float], angulo_cw: int) -> List[float]:
    """Rota un bbox normalizado [x1, y1, x2, y2] en [0, 1] x [0, 1] por 0/90/180/270° CW."""
    x1, y1, x2, y2 = bbox
    if angulo_cw == 0:
        return [x1, y1, x2, y2]
    if angulo_cw == 90:
        return [1.0 - y2, x1, 1.0 - y1, x2]
    if angulo_cw == 180:
        return [1.0 - x2, 1.0 - y2, 1.0 - x1, 1.0 - y1]
    if angulo_cw == 270:
        return [y1, 1.0 - x2, y2, 1.0 - x1]
    return [x1, y1, x2, y2]


def _emparejar_zonas(zonas_rot: List[Dict], prods_norm: List[Dict]) -> Dict[int, Dict]:
    """Emparejamiento espacial 1-a-1 entre zonas normalizadas y productos normalizados."""
    pares_candidatos = []
    for zi, z in enumerate(zonas_rot):
        zb = z["bbox_norm"]
        zcx, zcy = z["cx_norm"], z["cy_norm"]
        zw = max(zb[2] - zb[0], 0.05)
        zh = max(zb[3] - zb[1], 0.05)
        radio_max = max(zw, zh) * 0.90

        for pi, p in enumerate(prods_norm):
            iou = _iou_norm(zb, p["bbox_norm"])
            dist = float(np.hypot(p["cx_norm"] - zcx, p["cy_norm"] - zcy))
            centro_dentro = (zb[0] <= p["cx_norm"] <= zb[2]) and (zb[1] <= p["cy_norm"] <= zb[3])
            if iou > 0.12 or centro_dentro or dist <= radio_max:
                score = iou * 2.0 + (0.6 if centro_dentro else 0.0) - dist
                pares_candidatos.append((score, zi, pi))

    pares_candidatos.sort(key=lambda t: t[0], reverse=True)
    zona_a_prod: Dict[int, Dict] = {}
    prods_asignados = set()
    for _, zi, pi in pares_candidatos:
        if zi not in zona_a_prod and pi not in prods_asignados:
            zona_a_prod[zi] = prods_norm[pi]
            prods_asignados.add(pi)
    return zona_a_prod


def _es_planograma_bloques_macro(zonas: List[Dict], modo_extraccion: str = "") -> bool:
    """Detecta si el planograma está compuesto por bloques/sub-zonas de familia (muchos productos por zona)."""
    if not zonas:
        return False
    if modo_extraccion in ("plantilla_rejillas", "editor_plantilla"):
        return True
    areas = [max(0.0, (z["bbox_norm"][2] - z["bbox_norm"][0]) * (z["bbox_norm"][3] - z["bbox_norm"][1])) for z in zonas]
    area_prom = float(np.mean(areas))
    return len(zonas) <= 12 or area_prom >= 0.018


def _emparejar_muchos_a_uno(zonas_rot: List[Dict], prods_norm: List[Dict]) -> Dict[int, List[Dict]]:
    """Asigna CADA producto detectado al bloque macro del planograma donde cae su centro."""
    zona_a_prods: Dict[int, List[Dict]] = {zi: [] for zi in range(len(zonas_rot))}
    for p in prods_norm:
        cx, cy = p["cx_norm"], p["cy_norm"]
        elegido = None
        mejor_dist = 1e9
        for zi, z in enumerate(zonas_rot):
            zb = z["bbox_norm"]
            if zb[0] <= cx <= zb[2] and zb[1] <= cy <= zb[3]:
                elegido = zi
                break
            # Si cayó en una separación entre bloques, asignar al bloque más cercano si está cerca
            dx = max(zb[0] - cx, 0.0, cx - zb[2])
            dy = max(zb[1] - cy, 0.0, cy - zb[3])
            d = float(np.hypot(dx, dy))
            if d < 0.08 and d < mejor_dist:
                mejor_dist = d
                elegido = zi
        if elegido is not None:
            zona_a_prods[elegido].append(p)
    return zona_a_prods


def _alinear_zonas_a_rejillas(
    zonas: List[Dict],
    grid_ref: Dict,
    grid_det: Dict,
) -> List[Dict]:
    """
    Ajusta las coordenadas normalizadas de cada zona del planograma para que coincidan
    con las posiciones reales de las rejillas detectadas en la foto auditada.
    """
    v_ref = sorted(grid_ref.get("v_dividers_norm", []))
    h_ref = sorted(grid_ref.get("h_dividers_norm", []))
    v_det = sorted(grid_det.get("v_dividers_norm", []))
    h_det = sorted(grid_det.get("h_dividers_norm", []))

    warp_x = len(v_ref) >= 1 and len(v_det) == len(v_ref)
    warp_y = len(h_ref) >= 1 and len(h_det) == len(h_ref)
    if not warp_x and not warp_y:
        return zonas

    ref_x_edges = [0.0, *v_ref, 1.0]
    det_x_edges = [0.0, *v_det, 1.0]
    ref_y_edges = [0.0, *h_ref, 1.0]
    det_y_edges = [0.0, *h_det, 1.0]

    alineadas: List[Dict] = []
    for z in zonas:
        x1, y1, x2, y2 = z["bbox_norm"]
        if warp_x:
            x1 = float(np.interp(x1, ref_x_edges, det_x_edges))
            x2 = float(np.interp(x2, ref_x_edges, det_x_edges))
        if warp_y:
            y1 = float(np.interp(y1, ref_y_edges, det_y_edges))
            y2 = float(np.interp(y2, ref_y_edges, det_y_edges))
        alineadas.append({
            **z,
            "bbox_norm": [round(x1, 5), round(y1, 5), round(x2, 5), round(y2, 5)],
            "cx_norm": round((x1 + x2) * 0.5, 5),
            "cy_norm": round((y1 + y2) * 0.5, 5),
        })
    return alineadas


def _seleccionar_mejor_orientacion(
    zonas_orig: List[Dict],
    prods_norm: List[Dict],
    modo_extraccion: str = "",
    bloquear_rotacion_0: bool = False,
) -> Tuple[int, List[Dict], Dict[int, Dict], bool, Dict[int, List[Dict]]]:
    """
    Prueba las rotaciones del mapa normalizado de referencia y elige la orientación
    que mejor alinea las coordenadas con la foto actual. Si las rejillas ya coinciden
    en 0°, evita rotaciones artificiales de 180°/90°.
    """
    es_macro = _es_planograma_bloques_macro(zonas_orig, modo_extraccion=modo_extraccion)
    mejor_ang = 0
    mejor_zonas = zonas_orig
    mejor_match: Dict[int, Dict] = {}
    mejor_macro_match: Dict[int, List[Dict]] = {}
    mejor_score = -1.0

    angulos = (0,) if bloquear_rotacion_0 else (0, 90, 180, 270)
    for ang in angulos:
        zonas_rot = []
        for z in zonas_orig:
            nb = _rotar_bbox_norm(z["bbox_norm"], ang)
            zonas_rot.append({
                **z,
                "bbox_norm": nb,
                "cx_norm": (nb[0] + nb[2]) * 0.5,
                "cy_norm": (nb[1] + nb[3]) * 0.5,
            })

        if es_macro:
            m_macro = _emparejar_muchos_a_uno(zonas_rot, prods_norm)
            ok_sku = sum(
                1 for zi, plist in m_macro.items() for p in plist
                if p["nombre"] == zonas_rot[zi]["sku_esperado"]
            )
            ok_fam = sum(
                1 for zi, plist in m_macro.items() for p in plist
                if coincide_conjunto_planograma(p, zonas_rot[zi]["familia_esperada"])
            )
            asignados = sum(len(plist) for plist in m_macro.values())
            score = ok_sku * 3.0 + ok_fam * 2.5 + asignados * 0.2 + (0.05 if ang == 0 else 0.0)
            if score > mejor_score:
                mejor_score = score
                mejor_ang = ang
                mejor_zonas = zonas_rot
                mejor_macro_match = m_macro
        else:
            match = _emparejar_zonas(zonas_rot, prods_norm)
            ok_sku = sum(1 for zi, p in match.items() if p["nombre"] == zonas_rot[zi]["sku_esperado"])
            ok_fam = sum(1 for zi, p in match.items() if coincide_conjunto_planograma(p, zonas_rot[zi]["familia_esperada"]))
            score = ok_sku * 3.0 + ok_fam * 2.0 + len(match) * 0.25 + (0.05 if ang == 0 else 0.0)
            if score > mejor_score:
                mejor_score = score
                mejor_ang = ang
                mejor_zonas = zonas_rot
                mejor_match = match

    return mejor_ang, mejor_zonas, mejor_match, es_macro, mejor_macro_match


def evaluar_planograma(
    img_bgr: np.ndarray,
    productos: List[Dict],
    rejillas: List[Dict],
    planograma: Dict,
    match_info: Optional[Dict] = None,
) -> Tuple[Dict, np.ndarray]:
    """
    Evalúa la imagen auditada contra el planograma de referencia en Modo 2:
    Cumplimiento por Familia / Categoría.

    Normaliza las coordenadas de ambas fotos a [0, 1] x [0, 1] y alinea automáticamente
    la rotación (0°, 90°, 180°, 270°).
    """
    alto, ancho = img_bgr.shape[:2]
    fx1, fy1, fx2, fy2 = calcular_marco_congelador(productos, rejillas, ancho, alto)
    fw = max(fx2 - fx1, 1.0)
    fh = max(fy2 - fy1, 1.0)

    zonas_orig = planograma.get("zonas", [])
    grid_ref = inferir_grid_de_planograma(planograma)
    grid_det = (
        (match_info or {}).get("rejillas_detectadas_grid")
        or extraer_rejillas_grid_de_detecciones(rejillas, productos, ancho, alto)
    )
    zonas_alineadas = _alinear_zonas_a_rejillas(zonas_orig, grid_ref, grid_det)
    rejillas_alinean_0 = (
        len(grid_det.get("v_dividers_norm", [])) == len(grid_ref.get("v_dividers_norm", []))
        and len(grid_det.get("h_dividers_norm", [])) == len(grid_ref.get("h_dividers_norm", []))
        and (bool(grid_det.get("v_dividers_norm")) or bool(grid_det.get("h_dividers_norm")))
    )

    # Normalizar productos detectados al marco real del congelador [0, 1] x [0, 1]
    prods_norm = []
    for prod in productos:
        nx1 = float(np.clip((prod["x1"] - fx1) / fw, 0.0, 1.0))
        ny1 = float(np.clip((prod["y1"] - fy1) / fh, 0.0, 1.0))
        nx2 = float(np.clip((prod["x2"] - fx1) / fw, 0.0, 1.0))
        ny2 = float(np.clip((prod["y2"] - fy1) / fh, 0.0, 1.0))
        fam_prod, sub_prod = resolver_conjunto_planograma(prod["nombre"])
        prods_norm.append({
            **prod,
            "bbox_norm": [nx1, ny1, nx2, ny2],
            "cx_norm": (nx1 + nx2) * 0.5,
            "cy_norm": (ny1 + ny2) * 0.5,
            "familia": prod.get("familia") or fam_prod,
            "subfamilia": prod.get("subfamilia") if prod.get("subfamilia") is not None else sub_prod,
        })

    angulo_alineado, zonas, zona_a_prod, es_macro, zona_a_prods_macro = _seleccionar_mejor_orientacion(
        zonas_alineadas,
        prods_norm,
        modo_extraccion=planograma.get("modo_extraccion", ""),
        bloquear_rotacion_0=rejillas_alinean_0,
    )
    if es_macro:
        prods_asignados = {p["id_deteccion"] for plist in zona_a_prods_macro.values() for p in plist}
    else:
        prods_asignados = {p["id_deteccion"] for p in zona_a_prod.values()}

    # Evaluar SOLO Modo 2: Cumplimiento por Familia / Categoría
    det_fam = []
    ok_fam = bad_fam = empty_fam = sin_ref_fam = 0

    vis_fam = img_bgr.copy()
    ov_fam = vis_fam.copy()

    # Primera pasada: rellenos suaves semitransparentes para lectura limpia
    for zi, z in enumerate(zonas):
        fam_esp = z.get("familia_esperada", "OTRO")
        plist = zona_a_prods_macro.get(zi, []) if es_macro else ([zona_a_prod[zi]] if zi in zona_a_prod else [])
        for prod in plist:
            px1, py1, px2, py2 = int(prod["x1"]), int(prod["y1"]), int(prod["x2"]), int(prod["y2"])
            if fam_esp == "SIN_ASIGNAR":
                col = COLOR_INFO_BGR
            else:
                col = COLOR_OK_BGR if coincide_conjunto_planograma(prod, fam_esp) else COLOR_BAD_BGR
            cv2.rectangle(ov_fam, (px1, py1), (px2, py2), col, -1)

    cv2.addWeighted(ov_fam, 0.22, vis_fam, 0.78, 0, vis_fam)

    for zi, z in enumerate(zonas):
        nx1, ny1, nx2, ny2 = z["bbox_norm"]
        zx1, zy1 = int(fx1 + nx1 * fw), int(fy1 + ny1 * fh)
        zx2, zy2 = int(fx1 + nx2 * fw), int(fy1 + ny2 * fh)
        fam_esp = z.get("familia_esperada", "OTRO")
        plist = zona_a_prods_macro.get(zi, []) if es_macro else ([zona_a_prod[zi]] if zi in zona_a_prod else [])

        # Dibujar borde punteado de cada celda de la plantilla para referencia visual
        _dibujar_rectangulo_punteado(vis_fam, (zx1, zy1), (zx2, zy2), (160, 150, 130), 1, dash=12)

        if not plist:
            empty_fam += 1
            det_fam.append({
                "zona": z["id"],
                "esperado": fam_esp,
                "detectado": None,
                "estado": "hueco",
                "mensaje": f"Hueco / Agotado (espacio {z['id']})" if fam_esp == "SIN_ASIGNAR" else f"Hueco / Agotado (bloque {fam_esp})",
            })
            _dibujar_rectangulo_punteado(vis_fam, (zx1, zy1), (zx2, zy2), COLOR_EMPTY_BGR, 2)
            tag_h = f"{z['id']} HUECO" if fam_esp == "SIN_ASIGNAR" else f"{z['id']} HUECO ({fam_esp})"
            _dibujar_etiqueta(vis_fam, tag_h, zx1, zy1 + 18, COLOR_EMPTY_BGR)
            continue

        for prod in plist:
            px1, py1, px2, py2 = int(prod["x1"]), int(prod["y1"]), int(prod["x2"]), int(prod["y2"])

            if fam_esp == "SIN_ASIGNAR":
                sin_ref_fam += 1
                det_fam.append({
                    "zona": z["id"],
                    "esperado": "SIN_ASIGNAR",
                    "detectado": f"{prod['familia']} ({_nombre_corto(prod['nombre'])})",
                    "estado": "sin_familia_ref",
                    "mensaje": f"Plantilla sin familia asignada en {z['id']} · se detectó {prod['familia']}",
                })
                cv2.rectangle(vis_fam, (px1, py1), (px2, py2), COLOR_INFO_BGR, 2)
                _dibujar_etiqueta(vis_fam, f"{z['id']} {prod['familia']}", px1, py1 + 18, COLOR_INFO_BGR)
            elif coincide_conjunto_planograma(prod, fam_esp):
                ok_fam += 1
                det_fam.append({
                    "zona": z["id"],
                    "esperado": fam_esp,
                    "detectado": f"{prod['familia']} ({_nombre_corto(prod['nombre'])})",
                    "estado": "bien_acomodado",
                    "mensaje": f"Bloque {fam_esp} correcto",
                })
                cv2.rectangle(vis_fam, (px1, py1), (px2, py2), COLOR_OK_BGR, 3)
                _dibujar_etiqueta(vis_fam, f"OK {z['id']} {prod['familia']}", px1, py1 + 18, COLOR_OK_BGR)
            else:
                bad_fam += 1
                det_fam.append({
                    "zona": z["id"],
                    "esperado": fam_esp,
                    "detectado": f"{prod['familia']} ({_nombre_corto(prod['nombre'])})",
                    "estado": "mal_acomodado",
                    "mensaje": f"Bloque roto: hay {prod['familia']} donde va {fam_esp}",
                })
                cv2.rectangle(vis_fam, (px1, py1), (px2, py2), COLOR_BAD_BGR, 3)
                _dibujar_etiqueta(vis_fam, f"MAL {z['id']} {prod['familia']}", px1, py1 + 18, COLOR_BAD_BGR)

    # Productos detectados que quedaron fuera de todas las zonas del planograma
    extras = 0
    for prod in prods_norm:
        if prod["id_deteccion"] in prods_asignados:
            continue
        extras += 1
        px1, py1, px2, py2 = int(prod["x1"]), int(prod["y1"]), int(prod["x2"]), int(prod["y2"])
        det_fam.append({
            "zona": "EXTRA",
            "esperado": "Fuera de planograma",
            "detectado": f"{prod['familia']} ({_nombre_corto(prod['nombre'])})",
            "estado": "mal_acomodado",
            "mensaje": f"{prod['familia']} fuera de bloque asignado",
        })
        cv2.rectangle(vis_fam, (px1, py1), (px2, py2), COLOR_BAD_BGR, 2)
        _dibujar_etiqueta(vis_fam, f"EXTRA {prod['familia']}", px1, py1 + 18, COLOR_BAD_BGR)

    total_zonas = len(zonas)
    evaluables = ok_fam + bad_fam + extras + empty_fam
    if evaluables > 0 and (ok_fam + bad_fam + extras) > 0:
        pct_fam = round((ok_fam / evaluables) * 100.0, 1)
    elif sin_ref_fam > 0:
        pct_fam = 0.0
    else:
        pct_fam = 0.0

    def _veredicto(pct: float) -> str:
        if sin_ref_fam > 0 and (ok_fam + bad_fam) == 0:
            return "sin_etiquetas"
        if pct >= 85.0:
            return "bien_acomodado"
        if pct >= 55.0:
            return "parcialmente_acomodado"
        return "mal_acomodado"

    resumen = {
        "serie_referencia": planograma.get("numero_serie", "DEFAULT"),
        "archivo_referencia": planograma.get("archivo_referencia"),
        "rotacion_alineada_deg": angulo_alineado,
        "total_zonas": total_zonas,
        "extras_fuera_de_zona": extras,
        "match_plantilla": match_info,
        "modo_familia": {
            "cumplimiento_pct": pct_fam,
            "veredicto": _veredicto(pct_fam),
            "bien_acomodados": ok_fam,
            "mal_acomodados": bad_fam + extras,
            "huecos": empty_fam,
            "sin_etiqueta_ref": sin_ref_fam,
            "detalle": det_fam,
        },
    }

    return resumen, vis_fam
