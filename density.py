#!/usr/bin/env python3
"""
density.py — Estimativa da densidade (opacidade) de plumas a partir das máscaras do SAM 3.

Segunda etapa do pipeline: usa a máscara produzida por segment.py e compara a
cor da pluma com a cor do fundo que ela encobre.

Modelo físico
-------------
Uma pluma semitransparente se comporta como uma camada que mistura a luz do
fundo com a luz própria da fumaça (modelo de composição / Beer-Lambert):

    I = t * B + (1 - t) * S

    I  cor observada no pixel da pluma
    B  cor que o fundo teria ali sem a pluma
    S  cor da fumaça totalmente opaca
    t  transmitância;  opacidade  a = 1 - t;  profundidade óptica  tau = -ln(t)

Isolando a opacidade (projeção de I - B na direção S - B, em RGB linear):

    a = <I - B, S - B> / |S - B|^2

Como a câmera não vê o fundo atrás da pluma, B é reconstruído interpolando os
pixels de fundo ao redor da máscara (push-pull). A borda da máscara é ignorada
por uma margem, porque o SAM costuma deixar de fora a franja tênue da pluma.

A cor S pode ser dada (--smoke-color black/white/R,G,B) ou estimada (auto): a
cor média do núcleo de maior contraste com o fundo, assumido opaco. Em modo
auto a opacidade é *relativa* ao núcleo da própria pluma (núcleo = 1).

Métricas por imagem/quadro (sobre os pixels da máscara):
    opacity_*          opacidade (0 = invisível, 1 = opaca): média, mediana, p10, p90
    optical_depth_*    tau médio e integrado (soma de tau na área, em px; proporcional
                       à massa de partículas na coluna, para uma mesma fumaça)
    weber_contrast     (Y_pluma - Y_fundo) / Y_fundo da luminância (< 0: pluma escura)
    delta_e_mean       diferença de cor perceptual (CIE76, Lab) pixel a pixel
    ringelmann         equivalente Ringelmann (0-5) da opacidade média
    density_class      tênue / leve / moderada / densa / muito densa

Saídas (dentro do diretório de segmentação de cada entrada):
    imagem:  density/opacity.png      opacidade em cinza (0-255)
             density/density.png      mapa de cor da opacidade sobre a imagem
             density/background.png   fundo reconstruído
             density/density.json     métricas
    vídeo:   density/density.json     métricas por quadro + resumo
             density/density.csv      série temporal
             density/density.mp4      mapa de opacidade em vídeo (se --video-overlay)

Exemplos:
    python density.py output/segmentation              # todas as entradas
    python density.py output/segmentation/pluma
    python density.py output/segmentation/pluma --smoke-color black
    python density.py "output/segmentation/<video>" --source video.mp4 --video-overlay
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

# Limite de opacidade usado para tau (evita log(0) em pixels opacos).
MAX_OPACITY_FOR_TAU = 0.99
# Classes de densidade pela opacidade média (limites superiores).
DENSITY_CLASSES = [(0.1, "tênue"), (0.3, "leve"), (0.5, "moderada"), (0.75, "densa"), (1.01, "muito densa")]

# Âncoras do mapa de cor (escuro → claro, tipo "inferno").
_CMAP_ANCHORS = np.array(
    [[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99],
     [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]],
    dtype=np.float32,
)


# --------------------------------------------------------------------------- #
# Conversões de cor
# --------------------------------------------------------------------------- #
def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    """sRGB em [0, 1] → RGB linear (proporcional à radiância)."""
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def luminance(lin: np.ndarray) -> np.ndarray:
    """Luminância relativa Y (Rec. 709) de RGB linear."""
    return lin @ np.array([0.2126, 0.7152, 0.0722], dtype=lin.dtype)


def linear_to_lab(lin: np.ndarray) -> np.ndarray:
    """RGB linear → CIELAB (D65)."""
    m = np.array([[0.4124, 0.3576, 0.1805],
                  [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]], dtype=lin.dtype)
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883], dtype=lin.dtype)
    d = 6 / 29
    f = np.where(xyz > d ** 3, np.cbrt(xyz), xyz / (3 * d * d) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16,
                     500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], axis=-1)


def to_srgb8(lin_color: np.ndarray) -> list[int]:
    return [int(round(v)) for v in (linear_to_srgb(np.asarray(lin_color)) * 255)]


def parse_smoke_color(text: str) -> np.ndarray | None:
    """'auto' → None; 'black'/'white'/'gray' ou 'R,G,B' (sRGB 0-255) → RGB linear."""
    named = {"black": (0, 0, 0), "preto": (0, 0, 0), "white": (255, 255, 255),
             "branco": (255, 255, 255), "gray": (128, 128, 128), "cinza": (128, 128, 128)}
    t = text.strip().lower()
    if t == "auto":
        return None
    if t in named:
        rgb = named[t]
    else:
        try:
            rgb = tuple(float(v) for v in t.split(","))
            assert len(rgb) == 3
        except Exception:
            raise argparse.ArgumentTypeError(f"cor inválida: {text!r} (use auto, black, white ou R,G,B)")
    return srgb_to_linear(np.asarray(rgb, dtype=np.float32) / 255.0)


# --------------------------------------------------------------------------- #
# Reconstrução do fundo
# --------------------------------------------------------------------------- #
def background_weights(mask: np.ndarray, margin: float, ring: float) -> np.ndarray:
    """Pixels de fundo usados como referência: fora da pluma, a pelo menos `margin`
    px da máscara (pula a franja não segmentada) e a no máximo `margin + ring` px."""
    dist = ndimage.distance_transform_edt(~mask)
    return ((dist >= margin) & (dist <= margin + ring)).astype(np.float32)


def push_pull(img: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Preenche os pixels de peso 0 interpolando suavemente os de peso > 0.

    Algoritmo push-pull (Gortler et al., 1996): uma pirâmide de médias
    ponderadas é construída ("push") e os buracos de cada nível são preenchidos
    com o nível mais grosseiro, de cima para baixo ("pull").
    """
    levels = [(img * weight[..., None], weight)]
    while min(levels[-1][1].shape) > 1:
        v, w = levels[-1]
        h, wd = w.shape
        ph, pw = h % 2, wd % 2
        v = np.pad(v, ((0, ph), (0, pw), (0, 0)))
        w = np.pad(w, ((0, ph), (0, pw)))
        v = v.reshape(v.shape[0] // 2, 2, v.shape[1] // 2, 2, -1).sum(axis=(1, 3))
        w = w.reshape(w.shape[0] // 2, 2, w.shape[1] // 2, 2).sum(axis=(1, 3))
        levels.append((v, w))

    # Nível mais grosseiro: média simples do que houver.
    v, w = levels[-1]
    est = v / np.maximum(w, 1e-8)[..., None]
    for v, w in reversed(levels[:-1]):
        h, wd = w.shape
        up = np.stack(
            [np.asarray(Image.fromarray(est[..., c].astype(np.float32), mode="F")
                        .resize((est.shape[1] * 2, est.shape[0] * 2), Image.BILINEAR))[:h, :wd]
             for c in range(est.shape[2])],
            axis=-1,
        )
        mean = v / np.maximum(w, 1e-8)[..., None]
        alpha = np.clip(w, 0.0, 1.0)[..., None]  # confiança do nível atual
        est = alpha * mean + (1 - alpha) * up
    return est


# --------------------------------------------------------------------------- #
# Análise
# --------------------------------------------------------------------------- #
@dataclass
class DensityParams:
    smoke_color: np.ndarray | None = None  # RGB linear; None = auto
    margin_frac: float = 0.015  # margem (fração da diagonal) entre máscara e fundo de referência
    ring_frac: float = 0.12  # largura (fração da diagonal) do anel de fundo de referência
    core_pct: float = 2.0  # % dos pixels de maior contraste que definem a cor da fumaça (auto)


@dataclass
class DensityMaps:
    opacity: np.ndarray  # float (H, W), NaN fora da máscara
    background: np.ndarray  # RGB linear reconstruído (H, W, 3)
    ref_weight: np.ndarray  # pixels usados como referência de fundo


def estimate_smoke_color(img: np.ndarray, bg: np.ndarray, mask: np.ndarray, core_pct: float) -> np.ndarray:
    """Cor da fumaça opaca = cor média do núcleo de maior contraste com o fundo.

    O sinal predominante do contraste de luminância diz se a fumaça é mais
    escura ou mais clara que o fundo; só pixels desse lado entram no núcleo.
    """
    yi, yb = luminance(img[mask]), luminance(bg[mask])
    contrast = (yi - yb) / np.maximum(yb, 1e-4)
    sign = -1.0 if np.median(contrast) < 0 else 1.0
    signed = sign * contrast
    thr = np.percentile(signed, 100 - core_pct)
    core = signed >= max(thr, 0)
    if not core.any():
        core = signed >= thr
    return img[mask][core].mean(axis=0)


def compute_opacity(img: np.ndarray, bg: np.ndarray, smoke: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """a = <I - B, S - B> / |S - B|^2 para cada pixel da máscara (NaN fora dela
    e onde o fundo tem praticamente a mesma cor da fumaça)."""
    opacity = np.full(mask.shape, np.nan, dtype=np.float32)
    i, b = img[mask], bg[mask]
    sb = smoke[None, :] - b
    denom = (sb * sb).sum(axis=1)
    a = ((i - b) * sb).sum(axis=1) / np.maximum(denom, 1e-12)
    a[denom < 1e-4] = np.nan  # fundo ≈ fumaça: opacidade indeterminada
    opacity[mask] = np.clip(a, 0.0, 1.0)
    return opacity


def density_class(opacity_mean: float) -> str:
    for limit, name in DENSITY_CLASSES:
        if opacity_mean < limit:
            return name
    return DENSITY_CLASSES[-1][1]


def analyze(image: Image.Image, mask: np.ndarray, params: DensityParams) -> tuple[dict, DensityMaps | None]:
    """Compara pluma e fundo e devolve (métricas, mapas). Mapas = None se não há pluma."""
    rgb = srgb_to_linear(np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0)
    h, w = mask.shape
    n = int(mask.sum())
    if n == 0:
        return {"plume_area_px": 0}, None

    diag = float(np.hypot(h, w))
    weight = background_weights(mask, params.margin_frac * diag, params.ring_frac * diag)
    if weight.sum() == 0:  # pluma ocupa a imagem quase toda: usa todo o resto
        weight = (~mask).astype(np.float32)
    if weight.sum() == 0:
        return {"plume_area_px": n, "error": "sem pixels de fundo"}, None
    bg = push_pull(rgb, weight)

    smoke = params.smoke_color if params.smoke_color is not None else \
        estimate_smoke_color(rgb, bg, mask, params.core_pct)
    opacity = compute_opacity(rgb, bg, smoke, mask)

    a = opacity[mask]
    valid = ~np.isnan(a)
    a = a[valid]
    tau = -np.log(1.0 - np.minimum(a, MAX_OPACITY_FOR_TAU))

    i_px, b_px = rgb[mask], bg[mask]
    yi, yb = luminance(i_px), luminance(b_px)
    de = np.linalg.norm(linear_to_lab(i_px) - linear_to_lab(b_px), axis=1)
    plume_mean, bg_mean = i_px.mean(axis=0), b_px.mean(axis=0)
    weber = float((yi.mean() - yb.mean()) / max(yb.mean(), 1e-6))

    op_mean = float(a.mean()) if a.size else float("nan")
    metrics = {
        "plume_area_px": n,
        "valid_px": int(valid.sum()),
        "smoke_color_mode": "auto" if params.smoke_color is None else "fixed",
        "smoke_color_rgb": to_srgb8(smoke),
        "plume_mean_rgb": to_srgb8(plume_mean),
        "background_mean_rgb": to_srgb8(bg_mean),
        "smoke_tone": "escura" if weber < 0 else "clara",
        "weber_contrast": round(weber, 4),
        "delta_e_mean": round(float(de.mean()), 3),
        "delta_e_of_means": round(float(np.linalg.norm(
            linear_to_lab(plume_mean[None]) - linear_to_lab(bg_mean[None]))), 3),
        "opacity_mean": round(op_mean, 4),
        "opacity_median": round(float(np.median(a)), 4) if a.size else None,
        "opacity_p10": round(float(np.percentile(a, 10)), 4) if a.size else None,
        "opacity_p90": round(float(np.percentile(a, 90)), 4) if a.size else None,
        "opacity_std": round(float(a.std()), 4) if a.size else None,
        "optical_depth_mean": round(float(tau.mean()), 4) if a.size else None,
        "optical_depth_integrated": round(float(tau.sum()), 1),
        "ringelmann": round(5 * op_mean, 2) if a.size else None,
        "density_class": density_class(op_mean) if a.size else None,
        # Fração da pluma em cada faixa de 20% de opacidade (escala Ringelmann 0-5).
        "opacity_histogram_20pct": [round(float(v), 4) for v in
                                    np.histogram(a, bins=5, range=(0, 1))[0] / max(a.size, 1)],
    }
    return metrics, DensityMaps(opacity, bg, weight)


# --------------------------------------------------------------------------- #
# Visualização
# --------------------------------------------------------------------------- #
def colormap(x: np.ndarray) -> np.ndarray:
    """Valores em [0, 1] → RGB uint8."""
    pos = np.clip(np.nan_to_num(x), 0, 1) * (len(_CMAP_ANCHORS) - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(_CMAP_ANCHORS) - 1)
    f = (pos - lo)[..., None]
    return ((1 - f) * _CMAP_ANCHORS[lo] + f * _CMAP_ANCHORS[hi]).astype(np.uint8)


def density_overlay(image: Image.Image, maps: DensityMaps | None, mask: np.ndarray,
                    metrics: dict | None = None, alpha: float = 0.75) -> Image.Image:
    """Imagem em tons de cinza com o mapa de opacidade colorido sobre a pluma."""
    from PIL import ImageDraw

    gray = np.asarray(image.convert("L"), dtype=np.float32)[..., None].repeat(3, axis=2) * 0.6
    if maps is not None:
        col = colormap(maps.opacity).astype(np.float32)
        gray[mask] = (1 - alpha) * gray[mask] + alpha * col[mask]
    out = Image.fromarray(gray.clip(0, 255).astype(np.uint8))

    # Barra de cor (0 → 1) no canto inferior direito.
    w, h = out.size
    bw, bh = max(w // 4, 100), max(h // 60, 10)
    x0, y0 = w - bw - 20, h - bh - 30
    bar = colormap(np.linspace(0, 1, bw)[None, :].repeat(bh, axis=0))
    out.paste(Image.fromarray(bar), (x0, y0))
    draw = ImageDraw.Draw(out)
    draw.text((x0, y0 - 14), "opacidade 0", fill=(255, 255, 255))
    draw.text((x0 + bw - 8, y0 - 14), "1", fill=(255, 255, 255))
    if metrics and metrics.get("opacity_mean") is not None:
        draw.text((20, h - 30),
                  f"opacidade media {metrics['opacity_mean']:.2f} | {metrics['density_class']} | "
                  f"Ringelmann {metrics['ringelmann']:.1f}", fill=(255, 255, 255))
    return out


# --------------------------------------------------------------------------- #
# Entradas e saídas
# --------------------------------------------------------------------------- #
def load_mask(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    m = Image.open(path).convert("L")
    if size is not None and m.size != size:
        m = m.resize(size, Image.NEAREST)
    return np.asarray(m) > 127


def resize_for_analysis(image: Image.Image, max_side: int | None) -> Image.Image:
    if not max_side or max(image.size) <= max_side:
        return image
    s = max_side / max(image.size)
    return image.resize((round(image.width * s), round(image.height * s)), Image.LANCZOS)


def process_image(seg_dir: Path, source: Path, params: DensityParams, max_side: int | None) -> dict:
    image = resize_for_analysis(Image.open(source).convert("RGB"), max_side)
    mask = load_mask(seg_dir / "mask.png", image.size)
    metrics, maps = analyze(image, mask, params)

    out = seg_dir / "density"
    out.mkdir(exist_ok=True)
    if maps is not None:
        op8 = (np.nan_to_num(maps.opacity) * 255).round().astype(np.uint8)
        Image.fromarray(op8).save(out / "opacity.png")
        # Imagem original com a pluma substituída pelo fundo reconstruído.
        bg8 = np.asarray(image).copy()
        bg8[mask] = (linear_to_srgb(maps.background[mask]) * 255).round().astype(np.uint8)
        Image.fromarray(bg8).save(out / "background.png")
    density_overlay(image, maps, mask, metrics).save(out / "density.png")

    result = {"image": str(source), "analysis_size": list(image.size), **metrics}
    with open(out / "density.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return result


def process_video(seg_dir: Path, source: Path, params: DensityParams, max_side: int | None,
                  stride: int, write_video: bool) -> dict:
    """Analisa cada quadro que tem máscara em <seg_dir>/masks/.

    Em modo auto a cor da fumaça é estimada uma única vez (mediana das
    estimativas de uma amostra de quadros) e fixada para o vídeo inteiro, para
    que a opacidade seja comparável ao longo do tempo.
    """
    import av

    mask_files = sorted((seg_dir / "masks").glob("*.png"))
    if not mask_files:
        raise RuntimeError(f"nenhuma máscara em {seg_dir / 'masks'}")
    masks_by_src = {int(p.stem) * stride: p for p in mask_files}
    last_src = max(masks_by_src)

    def frames():
        with av.open(str(source)) as c:
            st = c.streams.video[0]
            st.thread_type = "AUTO"
            fps = float(st.average_rate or st.guessed_rate or 30)
            for i, fr in enumerate(c.decode(st)):
                if i > last_src:
                    break
                if i in masks_by_src:
                    t = float(fr.time) if fr.time is not None else i / fps
                    yield i, t, fr.to_image().convert("RGB")

    out = seg_dir / "density"
    out.mkdir(exist_ok=True)

    # 1ª passada (só modo auto): estima a cor da fumaça numa amostra de quadros.
    params = DensityParams(**vars(params))
    if params.smoke_color is None:
        step = max(1, len(masks_by_src) // 40)
        sample = set(sorted(masks_by_src)[::step])
        estimates = []
        for i, _, img in frames():
            if i not in sample:
                continue
            img = resize_for_analysis(img, max_side)
            mask = load_mask(masks_by_src[i], img.size)
            m, _ = analyze(img, mask, params)
            if m.get("plume_area_px", 0) > 0 and "smoke_color_rgb" in m:
                estimates.append(srgb_to_linear(np.asarray(m["smoke_color_rgb"], np.float32) / 255))
            print(f"\r    estimando cor da fumaça: {len(estimates)} quadro(s)", end="", flush=True)
        print()
        if not estimates:
            raise RuntimeError("nenhum quadro com pluma para estimar a cor da fumaça")
        params.smoke_color = np.median(np.stack(estimates), axis=0)
        mode = "auto"
    else:
        mode = "fixed"

    # 2ª passada: métricas por quadro.
    writer = None
    rows = []
    for k, (i, t, img) in enumerate(frames()):
        img = resize_for_analysis(img, max_side)
        mask = load_mask(masks_by_src[i], img.size)
        m, maps = analyze(img, mask, params)
        m["smoke_color_mode"] = mode
        rows.append({"frame": i // stride, "source_frame": i, "time_s": round(t, 4), **m})
        if write_video:
            if writer is None:
                from segment import _VideoWriter
                with av.open(str(source)) as c:
                    fps = float(c.streams.video[0].average_rate or 30) / stride
                writer = _VideoWriter(out / "density.mp4", img.width, img.height, fps)
            writer.write(density_overlay(img, maps, mask, m))
        op = m.get("opacity_mean")
        print(f"\r    quadro {k + 1}/{len(masks_by_src)} | opacidade "
              f"{'-' if op is None else f'{op:.2f}'}", end="", flush=True)
    print()
    if writer is not None:
        writer.close()

    with_plume = [r for r in rows if r.get("opacity_mean") is not None]
    ops = np.array([r["opacity_mean"] for r in with_plume]) if with_plume else np.array([np.nan])
    taus = np.array([r["optical_depth_integrated"] for r in with_plume]) if with_plume else np.array([np.nan])
    summary = {
        "video": str(source),
        "stride": stride,
        "num_frames": len(rows),
        "frames_with_plume": len(with_plume),
        "smoke_color_mode": mode,
        "smoke_color_rgb": to_srgb8(params.smoke_color),
        "opacity_mean": round(float(np.nanmean(ops)), 4),
        "opacity_max_frame": round(float(np.nanmax(ops)), 4),
        "optical_depth_integrated_mean": round(float(np.nanmean(taus)), 1),
        "ringelmann_mean": round(5 * float(np.nanmean(ops)), 2),
        "density_class": density_class(float(np.nanmean(ops))) if with_plume else None,
    }
    with open(out / "density.json", "w", encoding="utf-8") as f:
        json.dump({**summary, "frames": rows}, f, indent=2, ensure_ascii=False)

    cols = ["frame", "source_frame", "time_s", "plume_area_px", "opacity_mean", "opacity_median",
            "opacity_p90", "optical_depth_mean", "optical_depth_integrated", "weber_contrast",
            "delta_e_mean", "ringelmann", "density_class"]
    with open(out / "density.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    return summary


def find_seg_dirs(paths: list[Path]) -> list[Path]:
    """Aceita diretórios de uma entrada (com mask.png ou masks/) ou a raiz da segmentação."""
    out = []
    for p in paths:
        if (p / "mask.png").exists() or (p / "masks").is_dir():
            out.append(p)
        elif p.is_dir():
            out += [d for d in sorted(p.iterdir())
                    if d.is_dir() and ((d / "mask.png").exists() or (d / "masks").is_dir())]
        else:
            print(f"[aviso] não é um diretório de segmentação: {p}", file=sys.stderr)
    return out


def resolve_source(seg_dir: Path, override: Path | None) -> tuple[Path, int | None]:
    """Imagem/vídeo de origem e stride, lidos do result.json do segment.py."""
    info = {}
    if (seg_dir / "result.json").exists():
        info = json.loads((seg_dir / "result.json").read_text(encoding="utf-8"))
    stride = info.get("stride")
    if override:
        return override, stride
    src = info.get("image") or info.get("video")
    if src and Path(src).exists():
        return Path(src), stride
    # Sem result.json (ex.: segmentação interrompida): procura pelo nome na pasta atual.
    for f in sorted(Path(".").iterdir()):
        if f.is_file() and f.stem == seg_dir.name:
            return f, stride
    raise FileNotFoundError(f"origem de {seg_dir} não encontrada; use --source")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Densidade/opacidade de plumas comparando a cor da "
                                             "pluma com a do fundo (usa as máscaras do segment.py).")
    ap.add_argument("seg_dirs", nargs="+", type=Path,
                    help="Diretórios de saída do segment.py (ou a raiz, ex.: output/segmentation).")
    ap.add_argument("--source", type=Path, default=None,
                    help="Imagem/vídeo de origem (se não der para obter do result.json).")
    ap.add_argument("--stride", type=int, default=None,
                    help="Stride usado na segmentação do vídeo (padrão: do result.json ou 1).")
    ap.add_argument("--smoke-color", type=parse_smoke_color, default=None, metavar="COR",
                    help="Cor da fumaça opaca: auto (padrão), black, white, gray ou R,G,B.")
    ap.add_argument("--margin", type=float, default=DensityParams.margin_frac,
                    help="Margem entre máscara e fundo de referência (fração da diagonal).")
    ap.add_argument("--ring", type=float, default=DensityParams.ring_frac,
                    help="Largura do anel de fundo de referência (fração da diagonal).")
    ap.add_argument("--core-pct", type=float, default=DensityParams.core_pct,
                    help="%% de pixels de maior contraste que definem a cor da fumaça (auto).")
    ap.add_argument("--max-side", type=int, default=1280,
                    help="Reduz a imagem para este lado máximo antes de analisar (0 = original).")
    ap.add_argument("--video-overlay", action="store_true", help="Grava density.mp4 para vídeos.")
    args = ap.parse_args()
    if args.source and len(args.seg_dirs) > 1:
        ap.error("--source só pode ser usado com um único diretório")
    return args


def main() -> int:
    args = parse_args()
    params = DensityParams(smoke_color=args.smoke_color, margin_frac=args.margin,
                           ring_frac=args.ring, core_pct=args.core_pct)
    seg_dirs = find_seg_dirs(args.seg_dirs)
    if not seg_dirs:
        print("Nenhum diretório de segmentação encontrado.", file=sys.stderr)
        return 1

    for d in seg_dirs:
        try:
            source, stride = resolve_source(d, args.source)
            if (d / "masks").is_dir():
                stride = args.stride or stride or 1
                print(f"[vídeo] {d.name}")
                s = process_video(d, source, params, args.max_side, stride, args.video_overlay)
                print(f"    {s['frames_with_plume']}/{s['num_frames']} quadros com pluma | "
                      f"opacidade média {s['opacity_mean']:.2f} ({s['density_class']}) | "
                      f"cor da fumaça {s['smoke_color_rgb']}")
            else:
                r = process_image(d, source, params, args.max_side)
                if r.get("opacity_mean") is None:
                    print(f"[imagem] {d.name}: sem pluma")
                    continue
                print(f"[imagem] {d.name}: opacidade média {r['opacity_mean']:.2f} "
                      f"(mediana {r['opacity_median']:.2f}, p90 {r['opacity_p90']:.2f}) | "
                      f"{r['density_class']} | Ringelmann {r['ringelmann']:.1f} | "
                      f"fumaça {r['smoke_tone']} {r['smoke_color_rgb']} vs fundo "
                      f"{r['background_mean_rgb']} | ΔE {r['delta_e_mean']:.1f}")
        except Exception as e:
            print(f"[erro] {d}: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
