#!/usr/bin/env python3
"""
scale.py — Escala da imagem (metros por pixel) na distância da pluma.

Usa as referências que o segment.py encontra: objetos (carros, caminhões...),
marcas viárias (faixas) e construções (prédios, chaminés).

Por que a distância importa
---------------------------
Numa câmera (modelo pinhole), um pixel cobre  m/px = Z / f  (Z = distância,
f = focal em px). Um carro dá a escala na distância *dele*; a pluma está, em
geral, muito mais longe. A escala precisa ser medida junto da pluma, ou
transferida até ela pela geometria da cena.

1. Modelo da câmera (chão plano, câmera aproximadamente nivelada)
-----------------------------------------------------------------
Num ponto do chão que aparece na linha y da imagem:

    distância   Z = f h_c / (y - y_h)        escala   m/px = h_c / (y - y_h)

    y_h  linha do horizonte;  h_c  altura da câmera;  f  focal (px)

a) Faixas da rodovia (preferido). As linhas de faixa são paralelas no chão e
   convergem no ponto de fuga, que fica sobre o horizonte (dá y_h). Duas linhas
   vizinhas com inclinações m1, m2 (dx/dy em relação ao ponto de fuga) estão a
   uma largura de faixa W uma da outra:  h_c = W / |m1 - m2|. Um traço da linha
   tracejada de comprimento L entre as linhas y_longe e y_perto dá a focal:

       L = f h_c (1/(y_longe - y_h) - 1/(y_perto - y_h))

   Padrão DNIT em rodovias: faixa de 3,5-3,6 m, traço de 4 m, espaço de 12 m.

b) Objetos de altura conhecida apoiados no chão (carros...): r = h_px / H
   cresce linearmente com a linha do pé: r = (y_pé - y_h) / h_c. Um ajuste dá
   h_c e y_h (sem focal). Usado quando não há faixas, e como verificação.

c) Focal: das faixas; senão do EXIF; senão 26 mm equivalentes (celular).

2. Escala na pluma (em ordem de prioridade)
-------------------------------------------
* --distance (ou GPS da câmera e da fonte):   m/px = Z / f
* Construção junto à base da pluma (prédio, galpão, chaminé) de altura real H.
  Com o telhado na linha y_t, a base dela toca o chão na linha

       y_g = (H y_h - h_c y_t) / (H - h_c)

  (mesmo que a base esteja escondida por vegetação) e  m/px = H / (y_g - y_t).
  Se ela esconde a base da pluma, a pluma está *pelo menos* àquela distância;
  se é a própria fonte, à mesma distância.
* Pé da pluma visível no chão:  m/px = h_c / (y_pé - y_h).

Incerteza: bootstrap (500 sorteios) sobre os objetos, a largura da faixa e o
comprimento do traço, a altura real da construção e ±1 px nas medidas.

Saídas (em <dir de segmentação>/scale/):
    scale.json   câmera, escala na pluma, distâncias, verificações
    scale.png    horizonte, ponto de fuga, faixas, objetos com distância, construção usada

O diffusion.py e o emission.py leem scale.json quando --scale não é informado.

Exemplos:
    python scale.py output/segmentation/pluma
    python scale.py output/segmentation/pluma --plume-object-height 9 7 12
    python scale.py output/segmentation/pluma --distance 2500 --distance-err 300
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

# Altura real (m) de objetos no chão: (típica, mínima, máxima). Altura não depende da orientação.
REFERENCE_SIZES = {
    "car": (1.50, 1.40, 1.75),
    "truck": (3.50, 2.20, 4.20),  # o SAM chama vans de "truck"
    "bus": (3.20, 3.00, 3.60),
    "person": (1.70, 1.55, 1.85),
}
# Altura típica de construções (m), usada só se --plume-object-height não for dado.
STRUCTURE_SIZES = {
    "building": (10.0, 6.0, 15.0),  # galpão / prédio baixo
    "chimney": None,  # varia demais: exige --plume-object-height
    "cooling tower": (120.0, 90.0, 170.0),  # torre de resfriamento de tiragem natural
}
LANE_WIDTH = (3.6, 3.3, 3.75)  # m (DNIT rodovias)
DASH_LENGTH = (4.0, 3.8, 4.2)  # m
DASH_PERIOD = 16.0  # traço + espaço (m)
DIAG_35MM = 43.27
DEFAULT_FOCAL_35MM = 26.0
MIN_HEIGHT_PX = 12
N_BOOT = 500
RNG_SEED = 0


# --------------------------------------------------------------------------- #
# Leitura
# --------------------------------------------------------------------------- #
def load_references(seg_dir: Path) -> tuple[list[dict], dict]:
    """Lista de 'vistas' (uma por imagem/quadro amostrado), cada uma com objetos e máscaras."""
    ref_dir = seg_dir / "references"
    f = ref_dir / "references.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} não existe: rode o segment.py sem --no-references")
    meta = json.loads(f.read_text(encoding="utf-8"))
    npz = np.load(ref_dir / "masks.npz") if (ref_dir / "masks.npz").exists() else None

    def masks_for(objs, prefix):
        if npz is None:
            return {}
        return {o["id"]: npz[f"{prefix}{o['id']}"] for o in objs if f"{prefix}{o['id']}" in npz}

    if "frames" in meta:
        views = []
        for fr in meta["frames"]:
            pm = seg_dir / "masks" / f"{fr['frame']:06d}.png"
            views.append({"objects": fr["objects"], "masks": masks_for(fr["objects"], f"{fr['source_frame']}_"),
                          "plume_mask": pm, "label": f"quadro {fr['source_frame']}"})
    else:
        views = [{"objects": meta["objects"], "masks": masks_for(meta["objects"], ""),
                  "plume_mask": seg_dir / "mask.png", "label": "imagem"}]
    return views, meta


def focal_px(width: int, height: int, focal_35mm: float) -> float:
    return focal_35mm * float(np.hypot(width, height)) / DIAG_35MM


def exif_focal_35mm(path: Path | None) -> float | None:
    if path is None or not path.exists() or path.suffix.lower() not in {".jpg", ".jpeg", ".tif", ".tiff"}:
        return None
    try:
        v = Image.open(path).getexif().get_ifd(0x8769).get(0xA405)  # FocalLengthIn35mmFilm
        return float(v) if v else None
    except Exception:
        return None


def haversine_m(a, b) -> float:
    lat1, lon1, lat2, lon2 = map(np.radians, (*a, *b))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return float(2 * 6371000 * np.arcsin(np.sqrt(h)))


def ci90(v) -> list[float] | None:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 5)), float(np.percentile(v, 95))] if v.size >= 20 else None


# --------------------------------------------------------------------------- #
# Faixas da rodovia
# --------------------------------------------------------------------------- #
def mark_geometry(mask: np.ndarray) -> dict | None:
    """Eixo principal de uma marca viária: centro, direção, extremos (longe/perto)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 15:
        return None
    pts = np.stack([xs, ys], axis=1).astype(float)
    c = pts.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov((pts - c).T))
    v = evecs[:, 1]
    if v[1] > 0:
        v = -v  # aponta para longe (para cima na imagem)
    t = (pts - c) @ v
    t_far, t_near = np.percentile(t, 99.5), np.percentile(t, 0.5)
    return {"c": c, "v": v, "far": c + t_far * v, "near": c + t_near * v,
            "length_px": float(t_far - t_near),
            "elongation": float(np.sqrt(evals[1] / max(evals[0], 1e-9)))}


def vanishing_point(lines: list[dict], tol_deg: float = 2.0) -> tuple[np.ndarray, np.ndarray] | None:
    """Ponto de fuga por RANSAC sobre as interseções dos eixos das marcas."""
    if len(lines) < 2:
        return None
    w = np.array([l["length_px"] for l in lines])

    def ang_err(vp):
        errs = []
        for l in lines:
            d = vp - l["c"]
            n = np.linalg.norm(d)
            cosang = abs(d @ l["v"]) / max(n, 1e-9)
            errs.append(np.degrees(np.arccos(np.clip(cosang, -1, 1))))
        return np.array(errs)

    best, best_score = None, -1
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            a, b = lines[i], lines[j]
            A = np.stack([a["v"], -b["v"]], axis=1)
            if abs(np.linalg.det(A)) < 1e-6:
                continue
            s = np.linalg.solve(A, b["c"] - a["c"])
            vp = a["c"] + s[0] * a["v"]
            inl = ang_err(vp) < tol_deg
            score = w[inl].sum()
            if inl.sum() >= 2 and score > best_score:
                best, best_score = vp, score
    if best is None:
        return None
    inl = ang_err(best) < tol_deg
    # Refinamento: mínimos quadrados da distância perpendicular às retas inlier.
    M, rhs = np.zeros((2, 2)), np.zeros(2)
    for l, ok, wi in zip(lines, inl, w):
        if ok:
            n = np.array([-l["v"][1], l["v"][0]])
            M += wi * np.outer(n, n)
            rhs += wi * n * (n @ l["c"])
    vp = np.linalg.solve(M, rhs) if abs(np.linalg.det(M)) > 1e-9 else best
    return vp, ang_err(vp) < tol_deg


def lane_camera(view: dict, W: int, H: int, rng) -> dict | None:
    """Horizonte, altura da câmera e focal a partir das marcas viárias."""
    marks = []
    for o in view["objects"]:
        if o.get("kind") != "lane" or o["id"] not in view["masks"]:
            continue
        g = mark_geometry(view["masks"][o["id"]])
        if g is not None:
            marks.append(g | {"id": o["id"], "touches_border": o["touches_border"]})
    lines = [m for m in marks if m["elongation"] >= 2.5]
    found = vanishing_point(lines)
    if found is None:
        return None
    vp, inl = found
    lines = [l for l, ok in zip(lines, inl) if ok]
    y_h = float(vp[1])

    # Só marcas alinhadas com o ponto de fuga (descarta zebrados, setas, marcas diagonais).
    # Marcas curtas/pouco alongadas têm direção ruidosa e passam com tolerância maior.
    def aligned(m):
        d = vp - m["c"]
        err = np.degrees(np.arccos(np.clip(abs(d @ m["v"]) / max(np.linalg.norm(d), 1e-9), -1, 1)))
        return err < (5.0 if m["elongation"] >= 4 else 15.0)

    # Agrupa as marcas em linhas de faixa pelo ângulo em relação ao ponto de fuga.
    below = [m for m in marks if m["c"][1] > y_h + 3 and aligned(m)]
    for m in below:
        m["slope"] = (m["c"][0] - vp[0]) / (m["c"][1] - vp[1])  # dx/dy
        m["angle"] = np.degrees(np.arctan(m["slope"]))
    below.sort(key=lambda m: m["angle"])
    clusters = []
    for m in below:
        if clusters and m["angle"] - clusters[-1][-1]["angle"] < 2.5:
            clusters[-1].append(m)
        else:
            clusters.append([m])
    if len(clusters) < 2:
        return None
    slopes = [float(np.average([m["slope"] for m in c], weights=[m["length_px"] for m in c])) for c in clusters]

    # Pares de linhas vizinhas → h_c = W / |dm|. Uma linha não detectada entre duas
    # dobra |dm|; usa-se o menor |dm| (faixa única), conferido pelos demais.
    dms = np.abs(np.diff(slopes))
    dm = float(dms.min())
    lane_multiples = [round(float(d / dm), 2) for d in dms]

    # Traços (linhas com 2+ marcas = tracejadas): focal pelo comprimento de cada traço.
    dashes = [m for c in clusters if len(c) >= 2 for m in c
              if not m["touches_border"] and m["far"][1] > y_h + 3 and m["near"][1] > m["far"][1] + 3]
    if not dashes:
        return None

    wts = np.array([m["length_px"] for m in dashes]) ** 2

    def solve(Wl, L, jit):
        h_c = Wl / dm
        inv = np.array([1 / (m["far"][1] + j[0] - y_h - j[2]) - 1 / (m["near"][1] + j[1] - y_h - j[2])
                        for m, j in zip(dashes, jit)])
        # Mediana ponderada pelo comprimento² em px: traços distantes (poucos px) são
        # inflados pelo borrão e pela largura da linha, e o erro cresce perto do horizonte.
        fs = L / (h_c * inv)
        order = np.argsort(fs)
        cw = np.cumsum(wts[order])
        f = fs[order][np.searchsorted(cw, cw[-1] / 2)]
        # Correção de guinada: o traço corre ao longo da estrada, que faz ângulo psi com o eixo óptico.
        psi = np.arctan((vp[0] - W / 2) / f)
        return h_c, f * np.cos(psi)

    h_c, f = solve(LANE_WIDTH[0], DASH_LENGTH[0], np.zeros((len(dashes), 3)))
    boots = []
    for _ in range(N_BOOT):
        jit = rng.normal(0, 0.7, size=(len(dashes), 3))
        jit[:, 2] = rng.normal(0, 1.0)  # erro do horizonte, comum a todos
        hb, fb = solve(rng.uniform(*LANE_WIDTH[1:]), rng.uniform(*DASH_LENGTH[1:]), jit)
        boots.append((hb, y_h + jit[0, 2], fb))

    # Verificação: período traço+espaço entre traços consecutivos da mesma linha (~16 m).
    periods = []
    for c in clusters:
        c = sorted([m for m in c if m["far"][1] > y_h + 3], key=lambda m: m["far"][1])
        for a, b in zip(c, c[1:]):
            d = f * h_c * (1 / (a["far"][1] - y_h) - 1 / (b["far"][1] - y_h))
            periods.append(round(float(d), 1))
    return {
        "horizon_y": y_h, "vanishing_point": [float(vp[0]), float(vp[1])],
        "camera_height_m": float(h_c), "focal_px": float(f),
        "boot": np.array(boots),
        "lane_lines": len(clusters), "lane_spacing_multiples": lane_multiples,
        "dashes_used": len(dashes), "vp_lines": len(lines),
        "dash_periods_m": periods,
        "_draw": {"vp": vp, "lines": lines, "dashes": dashes},
    }


# --------------------------------------------------------------------------- #
# Objetos no chão (carros...)
# --------------------------------------------------------------------------- #
def ground_objects(view: dict) -> list[dict]:
    return [o for o in view["objects"] if o.get("kind", "object") == "object" and o["prompt"] in REFERENCE_SIZES
            and not o["touches_border"] and o["height_px"] >= MIN_HEIGHT_PX]


def object_camera(objs: list[dict], img_h: int, rng) -> dict | None:
    """h_c e y_h pelo ajuste r = h_px/H = (y_pé - y_h)/h_c (com remoção de outliers e bootstrap)."""
    if len(objs) < 2:
        return None
    feet = np.array([o["foot_xy"][1] for o in objs], float)
    hpx = np.array([o["height_px"] for o in objs], float)
    Hc = np.array([REFERENCE_SIZES[o["prompt"]][0] for o in objs])
    lo = np.array([REFERENCE_SIZES[o["prompt"]][1] for o in objs])
    hi = np.array([REFERENCE_SIZES[o["prompt"]][2] for o in objs])

    def fit(idx, Hs):
        y, r, w = feet[idx], hpx[idx] / Hs[idx], hpx[idx]
        if len(idx) < 2 or np.ptp(y) < 5:
            return None
        A = np.stack([y, np.ones_like(y)], axis=1) * np.sqrt(w)[:, None]
        (a, c), *_ = np.linalg.lstsq(A, r * np.sqrt(w), rcond=None)
        return (1 / a, -c / a) if a > 0 else None

    idx = np.arange(len(objs))
    sol = fit(idx, Hc)
    if sol is None:
        return None
    inlier = np.ones(len(objs), bool)
    for _ in range(2):
        hc, yh = sol
        pred = (feet - yh) / hc
        res = np.abs(hpx / Hc - pred) / np.maximum(pred, 1e-6)
        new = res <= max(4 * np.median(res[inlier]), 0.15)
        if new.sum() < 2 or (new == inlier).all():
            break
        s2 = fit(idx[new], Hc)
        if s2 is None:
            break
        inlier, sol = new, s2
    boots = []
    good = idx[inlier]
    for _ in range(N_BOOT):
        s = fit(rng.choice(good, len(good)), rng.uniform(lo, hi))
        if s is not None and 0 < s[0] < 100:
            boots.append(s)
    return {"camera_height_m": float(sol[0]), "horizon_y": float(sol[1]), "boot": np.array(boots),
            "n_objects": len(objs), "n_inliers": int(inlier.sum()), "inlier": inlier}


# --------------------------------------------------------------------------- #
# Construção junto à pluma
# --------------------------------------------------------------------------- #
def plume_foot(plume: np.ndarray) -> tuple[float, float] | None:
    """Centro da linha mais baixa da maior componente da pluma."""
    if not plume.any():
        return None
    lab, n = ndimage.label(plume, structure=np.ones((3, 3)))
    sizes = ndimage.sum(plume, lab, range(1, n + 1))
    comp = lab == (int(np.argmax(sizes)) + 1)
    ys, xs = np.nonzero(comp)
    y = ys.max()
    band = ys >= y - 3
    return float(xs[band].mean()), float(y)


def plume_structure(view: dict, plume: np.ndarray, foot, diag: float, prompt_filter=None) -> dict | None:
    """Construção que encosta na base da pluma (a mais próxima do pé dela)."""
    if foot is None:
        return None
    dist_to_plume = ndimage.distance_transform_edt(~plume)
    best = None
    for o in view["objects"]:
        if o.get("kind") != "structure" or o["id"] not in view["masks"]:
            continue
        if prompt_filter and o["prompt"] != prompt_filter:
            continue
        m = view["masks"][o["id"]]
        touch = float(dist_to_plume[m].min())
        if touch > 0.015 * diag:
            continue
        x0, y0, x1, y1 = o["box_xyxy"]
        dx = 0 if x0 <= foot[0] <= x1 else min(abs(foot[0] - x0), abs(foot[0] - x1))
        score = dx + abs(foot[1] - y0)
        if best is None or score < best[0]:
            best = (score, o, touch)
    if best is None:
        return None
    _, o, touch = best
    return o | {"gap_to_plume_px": touch}


def structure_scale(o: dict, H: float, h_c: float, y_h: float) -> tuple[float, float]:
    """(m/px, linha do chão y_g) de uma construção de altura H com telhado em y_t.

    y_g vem do plano do chão (vale mesmo com a base escondida); se a base
    visível estiver mais baixa que isso, usa-se a base visível.
    """
    y_t, y_b = o["box_xyxy"][1], o["box_xyxy"][3]
    y_g = (H * y_h - h_c * y_t) / (H - h_c) if H > h_c else y_b
    y_g = max(y_g, y_b)
    return H / (y_g - y_t), y_g


# --------------------------------------------------------------------------- #
# Estimativa
# --------------------------------------------------------------------------- #
def estimate_view(view: dict, W: int, H: int, f_meta: tuple[float, str], args, rng) -> dict:
    res = {"label": view["label"]}
    diag = float(np.hypot(W, H))

    # Câmera: faixas → objetos → (nivelada).
    lane = lane_camera(view, W, H, rng)
    objs = ground_objects(view)
    objcam = object_camera(objs, H, rng)
    if lane is not None:
        cam = {"source": "faixas", "horizon_y": lane["horizon_y"], "camera_height_m": lane["camera_height_m"],
               "focal_px": lane["focal_px"], "boot": lane["boot"]}
    elif objcam is not None:
        f0 = f_meta[0]
        b = objcam["boot"]
        fb = f0 * rng.uniform(0.85, 1.15, len(b))
        cam = {"source": "objetos", "horizon_y": objcam["horizon_y"],
               "camera_height_m": objcam["camera_height_m"], "focal_px": f0,
               "boot": np.column_stack([b[:, 0], b[:, 1], fb]) if len(b) else np.empty((0, 3))}
    else:
        cam = None
    if args.horizon is not None and cam is not None:
        cam["horizon_y"] = args.horizon
        cam["boot"][:, 1] = args.horizon

    if lane is not None:
        res["lanes"] = {k: v for k, v in lane.items() if k not in ("boot", "_draw")}
        res["lanes"]["camera_height_m_ci90"] = ci90(lane["boot"][:, 0])
        res["lanes"]["focal_px_ci90"] = ci90(lane["boot"][:, 2])
        res["lanes"]["focal_35mm_equiv"] = lane["focal_px"] * DIAG_35MM / diag
        res["_draw_lanes"] = lane["_draw"]
    if objcam is not None:
        res["objects_fit"] = {"camera_height_m": objcam["camera_height_m"], "horizon_y": objcam["horizon_y"],
                              "camera_height_m_ci90": ci90(objcam["boot"][:, 0]) if len(objcam["boot"]) else None,
                              "n_objects": objcam["n_objects"], "n_inliers": objcam["n_inliers"]}
    if cam is None:
        res["camera"] = None
    else:
        res["camera"] = {k: v for k, v in cam.items() if k != "boot"}
        res["camera"]["camera_height_m_ci90"] = ci90(cam["boot"][:, 0])
        res["camera"]["focal_px_ci90"] = ci90(cam["boot"][:, 2])
        # Verificação com os carros: altura prevista pela câmera vs medida.
        if objs:
            hc, yh, f = cam["camera_height_m"], cam["horizon_y"], cam["focal_px"]
            res["objects"] = []
            for o in objs:
                dy = o["foot_xy"][1] - yh
                res["objects"].append({
                    "id": o["id"], "prompt": o["prompt"], "height_px": o["height_px"],
                    "foot_y": o["foot_xy"][1], "box_xyxy": o["box_xyxy"],
                    "distance_m": f * hc / dy if dy > 0 else None,
                    "implied_height_m": o["height_px"] * hc / dy if dy > 0 else None,
                })
            cars = [x["implied_height_m"] for x in res["objects"] if x["prompt"] == "car" and x["implied_height_m"]]
            if cars:
                res["camera"]["check_car_height_median_m"] = float(np.median(cars))

    # Pluma.
    plume = np.asarray(Image.open(view["plume_mask"]).convert("L")) > 127 if Path(view["plume_mask"]).exists() \
        else np.zeros((H, W), bool)
    foot = tuple(args.plume_base) if args.plume_base else plume_foot(plume)
    res["plume_foot_xy"] = list(foot) if foot else None
    f_used = cam["focal_px"] if cam else f_meta[0]
    res["focal_px_used"] = f_used

    # 1) Distância informada.
    dist = args.distance
    if dist is None and args.camera_latlon and args.source_latlon:
        dist = haversine_m(args.camera_latlon, args.source_latlon)
    if dist is not None:
        res.update({"method": "distance", "plume_distance_m": dist, "scale_m_per_px": dist / f_used})
        lo_hi = [dist - (args.distance_err or 0), dist + (args.distance_err or 0)]
        if cam is not None and len(cam["boot"]):
            fb = cam["boot"][:, 2]
            db = rng.uniform(*lo_hi, len(fb)) if args.distance_err else np.full(len(fb), dist)
            res["scale_m_per_px_ci90"] = ci90(db / fb)
        return res

    # 2) Construção junto à base da pluma.
    st = plume_structure(view, plume, foot, diag, args.plume_object)
    if st is not None:
        if args.plume_object_height:
            hh = args.plume_object_height
            Hs = (hh[0], hh[1] if len(hh) > 1 else hh[0] * 0.85, hh[2] if len(hh) > 2 else hh[0] * 1.15)
            h_src = "informada"
        else:
            Hs = STRUCTURE_SIZES.get(st["prompt"])
            h_src = "típica (suposição)"
        res["plume_object"] = {"id": st["id"], "prompt": st["prompt"], "box_xyxy": st["box_xyxy"],
                               "gap_to_plume_px": st["gap_to_plume_px"], "height_m": Hs, "height_source": h_src}
        # A construção que encosta na pluma na imagem pode ser a fonte (mesma distância)
        # ou só estar na frente dela (a pluma fica mais longe). Sem confirmação do
        # usuário, ela dá apenas uma distância mínima.
        confirmed = bool(args.plume_object_is_source or args.plume_object_height)
        res["plume_object"]["confirmed_as_source"] = confirmed
        if Hs is None:
            res["plume_object"]["note"] = "altura desconhecida: informe --plume-object-height"
        else:
            if cam is None:
                s = Hs[0] / st["height_px"]
                sb = np.array([[Hs[1] / st["height_px"], Hs[1] / st["height_px"] * f_used],
                               [Hs[2] / st["height_px"], Hs[2] / st["height_px"] * f_used]])
                kind = "plume-object (altura visível)"
            else:
                s, y_g = structure_scale(st, Hs[0], cam["camera_height_m"], cam["horizon_y"])
                sb = []
                for hc_b, yh_b, f_b in cam["boot"]:
                    sbb, _ = structure_scale(st, rng.uniform(Hs[1], Hs[2]), hc_b, yh_b)
                    sb.append((sbb, sbb * f_b))
                sb = np.array(sb)
                res["plume_object"].update({"ground_y": y_g, "visible_bottom_y": st["box_xyxy"][3],
                                            "base_hidden": bool(y_g > st["box_xyxy"][3] + 1)})
                kind = "plume-object"
            d_obj = s * f_used
            res["plume_object"].update({"scale_m_per_px": s, "distance_m": d_obj,
                                        "distance_m_ci90": ci90(sb[:, 1]) if len(sb) > 2 else
                                        [float(sb[:, 1].min()), float(sb[:, 1].max())]})
            res["plume_distance_min_m"] = d_obj
            if confirmed:
                res.update({
                    "method": kind, "scale_m_per_px": s,
                    "scale_m_per_px_ci90": ci90(sb[:, 0]) if len(sb) > 2 else [float(sb[:, 0].min()),
                                                                                float(sb[:, 0].max())],
                    "plume_distance_m": d_obj, "plume_distance_m_ci90": res["plume_object"]["distance_m_ci90"],
                    "note": "escala da construção confirmada como fonte da pluma (mesma distância).",
                })
                return res

    # 3) Pé da pluma visível no chão.
    if cam is not None and foot is not None and foot[1] > cam["horizon_y"] + 3:
        hc, yh = cam["camera_height_m"], cam["horizon_y"]
        b = cam["boot"]
        ok = foot[1] - b[:, 1] > 3
        res.update({"method": "ground-plane", "scale_m_per_px": hc / (foot[1] - yh),
                    "scale_m_per_px_ci90": ci90(b[ok, 0] / (foot[1] - b[ok, 1])),
                    "plume_distance_m": f_used * hc / (foot[1] - yh)})
        return res

    note = ("escala indeterminada: o pé da pluma está escondido ou acima do horizonte. Informe "
            "--distance, GPS (--camera-latlon/--source-latlon), --plume-base ou --scale.")
    if "plume_distance_min_m" in res:
        po = res["plume_object"]
        note = (f"escala indeterminada. A construção '{po['prompt']}' {po['box_xyxy']} encosta na base da "
                f"pluma: se ela for a fonte, a pluma está a ~{po['distance_m']:.0f} m "
                f"({po['scale_m_per_px']:.3g} m/px) — confirme com --plume-object-is-source ou informe "
                "--plume-object-height. Se ela só esconde a base, essa é a distância mínima.")
    res.update({"method": None, "scale_m_per_px": None, "note": note})
    return res


def estimate(seg_dir: Path, args) -> dict:
    views, meta = load_references(seg_dir)
    W, H = meta["width"], meta["height"]
    src = Path(meta.get("image") or meta.get("video") or "")
    exif = exif_focal_35mm(src)
    f35 = args.focal_35mm or exif or DEFAULT_FOCAL_35MM
    f35_src = "argumento" if args.focal_35mm else ("EXIF" if exif else "padrão (celular)")
    rng = np.random.default_rng(RNG_SEED)
    per_view = [estimate_view(v, W, H, (focal_px(W, H, f35), f35_src), args, rng) for v in views]

    result = {"source": str(src), "width": W, "height": H,
              "focal_fallback": {"focal_35mm": f35, "source": f35_src, "focal_px": focal_px(W, H, f35)}}
    if len(per_view) == 1:
        result.update(per_view[0])
    else:  # vídeo: mediana entre os quadros amostrados
        def med(key):
            v = [x[key] for x in per_view if x.get(key) is not None]
            return float(np.median(v)) if v else None

        sc = med("scale_m_per_px")
        result.update({"scale_m_per_px": sc, "plume_distance_m": med("plume_distance_m"),
                       "plume_distance_min_m": med("plume_distance_min_m"),
                       "method": next((v["method"] for v in per_view if v.get("method")), None),
                       "frames_with_scale": sum(1 for v in per_view if v.get("scale_m_per_px")),
                       "frames": per_view})
        if sc is None:
            result["note"] = next((v["note"] for v in per_view if "plume_distance_min_m" in v),
                                  per_view[0].get("note"))
    return result


# --------------------------------------------------------------------------- #
# Visualização
# --------------------------------------------------------------------------- #
def draw(seg_dir: Path, res: dict, out: Path) -> None:
    src = Path(res["source"])
    if src.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"} and src.exists():
        img = Image.open(src).convert("RGB")
    elif (seg_dir / "references" / "references.png").exists():
        img = Image.open(seg_dir / "references" / "references.png").convert("RGB")
    else:
        return
    img = Image.fromarray((np.asarray(img) * 0.7).astype(np.uint8))
    d = ImageDraw.Draw(img)
    cam = res.get("camera")
    lanes = res.get("_draw_lanes")
    if lanes is not None:
        vp = lanes["vp"]
        for l in lanes["lines"]:
            d.line([tuple(l["near"]), tuple(vp)], fill=(0, 200, 255), width=1)
        for m in lanes["dashes"]:
            d.line([tuple(m["far"]), tuple(m["near"])], fill=(255, 255, 0), width=4)
        d.ellipse([vp[0] - 6, vp[1] - 6, vp[0] + 6, vp[1] + 6], outline=(0, 200, 255), width=3)
    if cam:
        y = cam["horizon_y"]
        d.line([(0, y), (img.width, y)], fill=(255, 0, 255), width=2)
        d.text((10, y - 14), f"horizonte | camera a {cam['camera_height_m']:.2f} m | f = {cam['focal_px']:.0f} px "
                             f"({cam['source']})", fill=(255, 0, 255))
    for o in res.get("objects", []):
        x0, y0, x1, y1 = o["box_xyxy"]
        d.rectangle([x0, y0, x1, y1], outline=(80, 255, 120), width=2)
        if o["distance_m"]:
            d.text((x0, y1 + 2), f"{o['distance_m']:.0f} m", fill=(80, 255, 120))
    po = res.get("plume_object")
    if po:
        x0, y0, x1, y1 = po["box_xyxy"]
        d.rectangle([x0, y0, x1, y1], outline=(255, 140, 0), width=3)
        if "ground_y" in po:
            d.line([(x0, po["ground_y"]), (x1, po["ground_y"])], fill=(255, 140, 0), width=2)
        if res.get("plume_distance_m"):
            d.text((x0, y0 - 14), f"{po['prompt']}: {res['plume_distance_m']:.0f} m", fill=(255, 140, 0))
    if res.get("plume_foot_xy"):
        x, y = res["plume_foot_xy"]
        d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=(255, 60, 60), width=3)
    label = (f"escala na pluma: {res['scale_m_per_px']:.3g} m/px ({res['method']})"
             if res.get("scale_m_per_px") else "escala na pluma: indeterminada")
    d.text((10, img.height - 20), label, fill=(255, 255, 255))
    img.save(out)


def load_scale(seg_dir: Path) -> float | None:
    """Escala (m/px) salva pelo scale.py, se existir — usada por diffusion/emission."""
    f = seg_dir / "scale" / "scale.json"
    if not f.exists():
        return None
    return json.loads(f.read_text(encoding="utf-8")).get("scale_m_per_px")


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Escala (m/px) na distância da pluma, a partir de faixas da "
                                             "rodovia, objetos e construções de referência.")
    ap.add_argument("seg_dirs", nargs="+", type=Path, help="Diretórios de saída do segment.py (ou a raiz).")
    ap.add_argument("--plume-object-height", type=float, nargs="+", metavar="H",
                    help="Altura real (m) da construção junto à pluma: H, ou H MIN MAX.")
    ap.add_argument("--plume-object-is-source", action="store_true",
                    help="Confirma que a construção junto à base da pluma é a fonte (mesma distância).")
    ap.add_argument("--plume-object", default=None, choices=list(STRUCTURE_SIZES),
                    help="Restringe o tipo de construção usada (building, chimney).")
    ap.add_argument("--distance", type=float, default=None, help="Distância câmera→pluma (m).")
    ap.add_argument("--distance-err", type=float, default=None, help="Incerteza da distância (m).")
    ap.add_argument("--camera-latlon", type=float, nargs=2, metavar=("LAT", "LON"), default=None)
    ap.add_argument("--source-latlon", type=float, nargs=2, metavar=("LAT", "LON"), default=None,
                    help="Posição da fonte (com --camera-latlon, calcula a distância).")
    ap.add_argument("--focal-35mm", type=float, default=None,
                    help=f"Focal equivalente 35 mm, se não houver faixas (padrão: EXIF ou {DEFAULT_FOCAL_35MM:g}).")
    ap.add_argument("--horizon", type=float, default=None, help="Linha do horizonte (px), se conhecida.")
    ap.add_argument("--plume-base", type=float, nargs=2, metavar=("X", "Y"), default=None,
                    help="Ponto onde a pluma toca o chão (px).")
    ap.add_argument("--lane-width", type=float, default=None, help=f"Largura da faixa (m). Padrão {LANE_WIDTH[0]}.")
    ap.add_argument("--dash-length", type=float, default=None, help=f"Comprimento do traço (m). Padrão {DASH_LENGTH[0]}.")
    args = ap.parse_args()
    if args.plume_object_height and len(args.plume_object_height) not in (1, 3):
        ap.error("--plume-object-height: informe H ou H MIN MAX")
    return args


def main() -> int:
    global LANE_WIDTH, DASH_LENGTH
    from density import find_seg_dirs

    args = parse_args()
    if args.lane_width:
        LANE_WIDTH = (args.lane_width, args.lane_width * 0.95, args.lane_width * 1.05)
    if args.dash_length:
        DASH_LENGTH = (args.dash_length, args.dash_length * 0.95, args.dash_length * 1.05)
    seg_dirs = find_seg_dirs(args.seg_dirs)
    if not seg_dirs:
        print("Nenhum diretório de segmentação encontrado.", file=sys.stderr)
        return 1
    for d in seg_dirs:
        try:
            res = estimate(d, args)
        except Exception as e:
            print(f"[erro] {d}: {e}", file=sys.stderr)
            continue
        out = d / "scale"
        out.mkdir(exist_ok=True)
        draw(d, res, out / "scale.png")
        with open(out / "scale.json", "w", encoding="utf-8") as f:
            json.dump(_jsonable(res), f, indent=2, ensure_ascii=False)
        print_summary(d.name, res)
    return 0


def fmt_ci(ci, spec=".3g"):
    return f" [{ci[0]:{spec}}-{ci[1]:{spec}}]" if ci else ""


def print_summary(name: str, res: dict) -> None:
    print(f"[{name}]")
    if "frames" in res:  # vídeo: um resumo por quadro amostrado + agregado
        for v in res["frames"]:
            cam = v.get("camera")
            print(f"  {v['label']}: câmera {cam['source'] if cam else '-'} | método {v.get('method') or '-'}"
                  + (f" | {v['scale_m_per_px']:.3g} m/px" if v.get("scale_m_per_px") else "")
                  + (f" | distância mínima {v['plume_distance_min_m']:.0f} m" if v.get("plume_distance_min_m") else ""))
        if res.get("scale_m_per_px"):
            print(f"    ESCALA NA PLUMA (mediana de {res['frames_with_scale']} quadros): "
                  f"{res['scale_m_per_px']:.3g} m/px ({res['method']})")
        else:
            print(f"    escala na pluma: indeterminada — {res.get('note')}")
        return
    ln = res.get("lanes")
    if ln:
        print(f"    faixas: {ln['lane_lines']} linhas, {ln['dashes_used']} traços | horizonte y = "
              f"{ln['horizon_y']:.0f} | câmera a {ln['camera_height_m']:.2f} m{fmt_ci(ln['camera_height_m_ci90'], '.2f')}"
              f" | f = {ln['focal_px']:.0f} px{fmt_ci(ln['focal_px_ci90'], '.0f')} "
              f"(~{ln['focal_35mm_equiv']:.0f} mm eq.) | períodos traço+espaço: {ln['dash_periods_m']} m")
    ob = res.get("objects_fit")
    if ob:
        print(f"    objetos: câmera a {ob['camera_height_m']:.2f} m{fmt_ci(ob['camera_height_m_ci90'], '.2f')}, "
              f"horizonte y = {ob['horizon_y']:.0f} ({ob['n_inliers']}/{ob['n_objects']} objetos)")
    cam = res.get("camera")
    if cam and cam.get("check_car_height_median_m"):
        print(f"    verificação: altura dos carros pela câmera ({cam['source']}) = "
              f"{cam['check_car_height_median_m']:.2f} m (esperado ~1,5 m)")
    po = res.get("plume_object")
    if po:
        msg = f"    construção junto à pluma: {po['prompt']} {po['box_xyxy']}, altura {po['height_m']} m ({po['height_source']})"
        if "ground_y" in po:
            msg += f" | base {'escondida' if po['base_hidden'] else 'visível'}, chão em y = {po['ground_y']:.0f}"
        print(msg)
    if res.get("scale_m_per_px"):
        print(f"    ESCALA NA PLUMA: {res['scale_m_per_px']:.3g} m/px{fmt_ci(res.get('scale_m_per_px_ci90'))} "
              f"({res['method']}) | distância {res['plume_distance_m']:.0f} m"
              f"{fmt_ci(res.get('plume_distance_m_ci90'), '.0f')}")
    else:
        print(f"    escala na pluma: indeterminada — {res.get('note')}")


if __name__ == "__main__":
    sys.exit(main())
