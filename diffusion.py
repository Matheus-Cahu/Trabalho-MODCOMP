#!/usr/bin/env python3
"""
diffusion.py — Difusividade turbulenta (coeficiente de difusão eficaz K) de plumas.

Terceira etapa do pipeline: usa as máscaras do segment.py e o mapa de
profundidade óptica do density.py para medir como a pluma se alarga ao longo
do seu eixo.

Modelo físico
-------------
Numa pluma contínua transportada com velocidade U, a dispersão transversal
segue a teoria de difusão turbulenta (Taylor / modelo de pluma gaussiana):

    d(sigma^2)/dt = 2 K    e    t = s / U    =>    K = (U / 2) * d(sigma^2)/ds

    s        distância ao longo do eixo (linha central) da pluma
    sigma^2  variância transversal da concentração numa seção da pluma
    K        difusividade turbulenta (m^2/s)

A concentração integrada na linha de visada é proporcional à profundidade
óptica tau (Beer-Lambert), então sigma^2 de cada seção é a variância de tau na
direção normal ao eixo. Ajustando sigma^2 = sigma0^2 + 2 (K/U) s obtém-se K/U
(um comprimento); com U e a escala (m/px) obtém-se K.

Também é ajustada a lei de potência sigma ~ s^p, que indica o regime:
    p ~ 0,5   difusão fickiana (K constante, campo distante)
    p ~ 1     campo próximo / pluma empuxada (entranhamento, sigma cresce linear)
    p ~ 1,5   dispersão relativa de Richardson (K cresce com a escala)

Como achar o eixo da pluma
--------------------------
1. A fonte é o centro da faixa mais baixa da máscara (plumas sobem) ou --source-xy.
2. A distância geodésica dentro da máscara a partir da fonte (Dijkstra) divide a
   pluma em seções transversais (faixas de mesma distância).
3. O centroide ponderado (por tau) de cada seção forma a linha central; sigma^2
   é medido na direção normal a ela.
Seções cuja normal sai da máscara pela borda da imagem são truncadas (a pluma
continua fora do quadro); o ajuste usa só o trecho antes da primeira delas.

Velocidade U
------------
Imagem: informe --wind (m/s) e --scale (m/px); sem eles o resultado é K/U.
Vídeo: U é medido por correlação de fase entre quadros consecutivos, em blocos
da textura dentro da pluma (mediana), menos o deslocamento dos blocos de fundo
(movimento da câmera), projetado no eixo da pluma. --wind substitui a medida.

Saídas (em <dir de segmentação>/diffusion/):
    imagem:  diffusion.json, diffusion.png (eixo e ±sigma), sigma2_vs_s.png
    vídeo:   diffusion.json (por quadro + resumo), diffusion.csv, diffusion_timeseries.png

Exemplos:
    python diffusion.py output/segmentation/pluma
    python diffusion.py output/segmentation/pluma --wind 3 --scale 0.5
    python diffusion.py output/segmentation --scale 0.2 --every 2
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from density import (
    MAX_OPACITY_FOR_TAU,
    DensityParams,
    analyze,
    find_seg_dirs,
    load_mask,
    parse_smoke_color,
    resize_for_analysis,
    resolve_source,
    srgb_to_linear,
)


# --------------------------------------------------------------------------- #
# Estruturas
# --------------------------------------------------------------------------- #
@dataclass
class DiffusionParams:
    weight: str = "tau"  # tau | opacity | mask
    n_bins: int = 40  # número de seções transversais
    fit_range: tuple[float, float] = (0.0, 1.0)  # trecho do eixo (fração de s_max) usado no ajuste
    source_xy: tuple[float, float] | None = None  # fonte em px da imagem original
    bottom_frac: float = 0.03  # faixa inferior da máscara usada para achar a fonte (fração da altura)
    min_weight_frac: float = 0.2  # seções com peso < isso x mediana são descartadas
    stop_at_truncation: bool = True  # ajuste só até a primeira seção cortada pela borda


@dataclass
class Profile:
    """Perfil da pluma ao longo do eixo (uma entrada por seção transversal)."""
    s: np.ndarray  # distância ao longo da linha central (px de análise)
    sigma2: np.ndarray  # variância transversal (px^2)
    weight: np.ndarray  # peso total da seção
    centroid: np.ndarray  # (n, 2) x, y
    normal: np.ndarray  # (n, 2)
    truncated: np.ndarray  # bool
    used: np.ndarray  # bool: entrou no ajuste
    source: tuple[float, float]
    bin_width: float = 1.0  # espessura de cada seção ao longo do eixo (px)
    fit: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Geometria da pluma
# --------------------------------------------------------------------------- #
def find_source(mask: np.ndarray, bottom_frac: float) -> tuple[float, float]:
    """Centro (x, y) da faixa mais baixa da maior componente da máscara."""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    comp = lab == (int(np.argmax(sizes)) + 1)
    ys, xs = np.nonzero(comp)
    band = ys >= ys.max() - max(2, bottom_frac * mask.shape[0])
    return float(xs[band].mean()), float(ys[band].mean())


def geodesic_distance(mask: np.ndarray, source: tuple[float, float]) -> np.ndarray:
    """Distância geodésica (px) dentro da máscara a partir do pixel mais próximo da fonte.

    Pixels fora da máscara, ou em componentes não conectadas à fonte, ficam com inf.
    """
    h, w = mask.shape
    idx = np.full(mask.shape, -1, dtype=np.int64)
    ys, xs = np.nonzero(mask)
    idx[ys, xs] = np.arange(len(ys))

    rows, cols, vals = [], [], []
    for dy, dx, cost in [(0, 1, 1.0), (1, 0, 1.0), (1, 1, np.sqrt(2)), (1, -1, np.sqrt(2))]:
        # Pares de vizinhos (p, p + (dy, dx)); dy >= 0, então cada aresta aparece uma vez.
        a = idx[0:h - dy, max(0, -dx):w - max(0, dx)]
        b = idx[dy:h, max(0, dx):w + min(0, dx)]
        ok = (a >= 0) & (b >= 0)
        rows.append(a[ok]); cols.append(b[ok]); vals.append(np.full(ok.sum(), cost))
    n = len(ys)
    g = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()

    d2 = (xs - source[0]) ** 2 + (ys - source[1]) ** 2
    src = int(np.argmin(d2))
    dist = dijkstra(g, directed=False, indices=src)

    out = np.full(mask.shape, np.inf)
    out[ys, xs] = dist
    return out


def plume_profile(weight: np.ndarray, mask: np.ndarray, params: DiffusionParams,
                  source: tuple[float, float]) -> Profile | None:
    """Seções transversais da pluma: centroide, normal ao eixo e sigma^2 de cada uma."""
    h, w = mask.shape
    geo = geodesic_distance(mask, source)
    reach = np.isfinite(geo)
    if reach.sum() < 50:
        return None
    dmax = geo[reach].max()
    edges = np.linspace(0, dmax, params.n_bins + 1)
    ys, xs = np.nonzero(reach)
    d = geo[ys, xs]
    wv = weight[ys, xs]
    b = np.clip(np.digitize(d, edges) - 1, 0, params.n_bins - 1)

    cent, wsum, members = [], [], []
    for k in range(params.n_bins):
        sel = b == k
        tw = wv[sel].sum()
        if tw <= 0:
            continue
        cent.append([(xs[sel] * wv[sel]).sum() / tw, (ys[sel] * wv[sel]).sum() / tw])
        wsum.append(tw)
        members.append(sel)
    if len(cent) < 4:
        return None
    cent = np.array(cent)
    wsum = np.array(wsum)

    # Linha central suavizada → tangente e normal de cada seção.
    smooth = ndimage.uniform_filter1d(cent, size=3, axis=0, mode="nearest")
    tang = np.gradient(smooth, axis=0)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    normal = np.stack([-tang[:, 1], tang[:, 0]], axis=1)

    sigma2 = np.empty(len(cent))
    for i, sel in enumerate(members):
        q = (xs[sel] - cent[i, 0]) * normal[i, 0] + (ys[sel] - cent[i, 1]) * normal[i, 1]
        ww = wv[sel]
        mu = (q * ww).sum() / ww.sum()
        sigma2[i] = ((q - mu) ** 2 * ww).sum() / ww.sum()

    steps = np.linalg.norm(np.diff(smooth, axis=0), axis=1)
    s = np.concatenate([[np.hypot(*(smooth[0] - np.array(source)))], steps]).cumsum()

    trunc = np.array([section_truncated(mask, c, n) for c, n in zip(cent, normal)])

    lo, hi = params.fit_range
    used = (~trunc) & (wsum >= params.min_weight_frac * np.median(wsum)) \
        & (s >= lo * s.max()) & (s <= hi * s.max())
    if params.stop_at_truncation and trunc.any():
        # Depois que a pluma sai do quadro, o que volta a aparecer não é a continuação dela.
        used &= s < s[np.argmax(trunc)]
    return Profile(s, sigma2, wsum, cent, normal, trunc, used, source, bin_width=float(dmax / params.n_bins))


def section_truncated(mask: np.ndarray, c: np.ndarray, n: np.ndarray, gap: int = 4) -> bool:
    """Percorre a normal ao eixo a partir do centroide, nos dois sentidos, até sair
    da máscara (``gap`` px seguidos fora dela). Se sair pela borda da imagem, a
    seção está cortada pelo quadro e sigma^2 é subestimado."""
    h, w = mask.shape
    for sign in (1, -1):
        outside = 0
        for t in range(1, h + w):
            x, y = int(round(c[0] + sign * t * n[0])), int(round(c[1] + sign * t * n[1]))
            if x < 0 or y < 0 or x >= w or y >= h:
                return True
            outside = outside + 1 if not mask[y, x] else 0
            if outside >= gap:
                break
    return False


def fit_profile(p: Profile) -> dict:
    """sigma^2 = sigma0^2 + 2 (K/U) s   e   sigma = c s^p (log-log)."""
    s, s2 = p.s[p.used], p.sigma2[p.used]
    if len(s) < 3:
        return {"error": "seções válidas insuficientes para o ajuste"}
    A = np.stack([np.ones_like(s), s], axis=1)
    (a, slope), *_ = np.linalg.lstsq(A, s2, rcond=None)
    pred = a + slope * s
    r2 = 1 - ((s2 - pred) ** 2).sum() / max(((s2 - s2.mean()) ** 2).sum(), 1e-12)
    # Expoente de crescimento descontando o tamanho da fonte: sigma^2 - sigma0^2 ~ s^(2p).
    excess = s2 - max(a, 0.0)
    pos = (s > 0) & (excess > 0)
    expo = float(np.polyfit(np.log(s[pos]), 0.5 * np.log(excess[pos]), 1)[0]) if pos.sum() >= 3 else None
    return {
        "k_over_u_px": float(slope / 2),
        "sigma0_px": float(np.sqrt(max(a, 0.0))),
        "fit_r2": float(r2),
        "growth_exponent_p": expo,
        "regime": regime(expo),
        "sections_used": int(p.used.sum()),
        "sections_total": int(len(p.s)),
        "sections_truncated": int(p.truncated.sum()),
    }


def regime(p: float | None) -> str | None:
    if p is None:
        return None
    if p < 0.75:
        return "difusivo (fickiano, campo distante)"
    if p < 1.25:
        return "campo próximo / empuxo (crescimento linear)"
    return "superdifusivo (tipo Richardson)"


# --------------------------------------------------------------------------- #
# Mapa de peso (concentração integrada na linha de visada)
# --------------------------------------------------------------------------- #
def weight_map(image: Image.Image, mask: np.ndarray, mode: str, dparams: DensityParams) -> np.ndarray:
    if mode == "mask":
        return mask.astype(np.float64)
    _, maps = analyze(image, mask, dparams)
    if maps is None:
        return np.zeros(mask.shape)
    a = np.nan_to_num(maps.opacity, nan=0.0).astype(np.float64)
    if mode == "opacity":
        return a
    return np.where(mask, -np.log(1.0 - np.minimum(a, MAX_OPACITY_FOR_TAU)), 0.0)


def smoke_color_from_density(seg_dir: Path) -> np.ndarray | None:
    """Reaproveita a cor da fumaça estimada pelo density.py (se ele já rodou)."""
    f = seg_dir / "density" / "density.json"
    if not f.exists():
        return None
    rgb = json.loads(f.read_text(encoding="utf-8")).get("smoke_color_rgb")
    return None if rgb is None else srgb_to_linear(np.asarray(rgb, np.float32) / 255.0)


# --------------------------------------------------------------------------- #
# Velocidade por correlação de fase (vídeo)
# --------------------------------------------------------------------------- #
def phase_correlation(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Deslocamento (dx, dy) de b em relação a a, com precisão subpixel, e a
    altura do pico (confiança)."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa = np.fft.fft2((a - a.mean()) * win)
    fb = np.fft.fft2((b - b.mean()) * win)
    r = fb * np.conj(fa)
    r /= np.maximum(np.abs(r), 1e-12)
    corr = np.fft.ifft2(r).real
    py, px = np.unravel_index(np.argmax(corr), corr.shape)

    def sub(c_m, c_0, c_p):
        den = c_m - 2 * c_0 + c_p
        return 0.0 if abs(den) < 1e-12 else 0.5 * (c_m - c_p) / den

    h, w = corr.shape
    dy = py + sub(corr[(py - 1) % h, px], corr[py, px], corr[(py + 1) % h, px])
    dx = px + sub(corr[py, (px - 1) % w], corr[py, px], corr[py, (px + 1) % w])
    dy = dy - h if dy > h / 2 else dy
    dx = dx - w if dx > w / 2 else dx
    return float(dx), float(dy), float(corr[py, px])


def tile_shifts(g0: np.ndarray, g1: np.ndarray, region: np.ndarray, tile: int,
                min_peak: float = 0.05) -> np.ndarray:
    """Deslocamentos (dx, dy) por correlação de fase em blocos ``tile`` x ``tile``
    inteiramente dentro da região. Usa a textura (passa-alta), para que o
    contorno da máscara e a iluminação lenta não dominem a correlação."""
    hp0 = g0 - ndimage.gaussian_filter(g0, tile / 8)
    hp1 = g1 - ndimage.gaussian_filter(g1, tile / 8)
    h, w = region.shape
    out = []
    for y in range(0, h - tile + 1, tile // 2):
        for x in range(0, w - tile + 1, tile // 2):
            if region[y:y + tile, x:x + tile].mean() < 0.95:
                continue
            a, b = hp0[y:y + tile, x:x + tile], hp1[y:y + tile, x:x + tile]
            if a.std() < 1.0:  # sem textura
                continue
            dx, dy, peak = phase_correlation(a, b)
            if peak >= min_peak:
                out.append((dx, dy))
    return np.array(out).reshape(-1, 2)


def advection_velocity(g0, g1, m0, m1, axis_dir, tile: int = 48) -> dict | None:
    """Velocidade da pluma (px entre os quadros) ao longo do eixo, descontado o
    movimento da câmera (mediana dos blocos de fundo)."""
    plume = m0 & m1
    sp = tile_shifts(g0, g1, plume, tile)
    if len(sp) < 3:
        return None
    bg = ~ndimage.binary_dilation(m0 | m1, iterations=5)
    sb = tile_shifts(g0, g1, bg, tile)
    cam = np.median(sb, axis=0) if len(sb) >= 3 else np.zeros(2)
    v = sp - cam
    along = v @ np.asarray(axis_dir)
    vx, vy = np.median(v, axis=0)
    return {"vx": float(vx), "vy": float(vy), "along_axis": float(np.median(along)),
            "camera_dx": float(cam[0]), "camera_dy": float(cam[1]), "num_tiles": int(len(sp))}


@dataclass
class VideoFrame:
    index: int  # quadro de origem no vídeo
    frame: int  # índice da máscara (index // stride)
    t: float
    image: Image.Image  # já reduzida para análise
    factor: float  # px de análise por px original
    mask: np.ndarray
    gray: np.ndarray


def iter_video_frames(seg_dir: Path, source: Path, stride: int, every: int, max_side: int):
    """Percorre os quadros do vídeo que têm máscara em <seg_dir>/masks/.

    Devolve (total, gerador de VideoFrame)."""
    import av

    mask_files = sorted((seg_dir / "masks").glob("*.png"))
    if not mask_files:
        raise RuntimeError(f"nenhuma máscara em {seg_dir / 'masks'}")
    wanted = {int(p.stem) * stride: p for p in mask_files[::every]}
    last = max(wanted)

    def gen():
        with av.open(str(source)) as c:
            st = c.streams.video[0]
            st.thread_type = "AUTO"
            fps = float(st.average_rate or st.guessed_rate or 30)
            for i, fr in enumerate(c.decode(st)):
                if i > last:
                    break
                if i not in wanted:
                    continue
                t = float(fr.time) if fr.time is not None else i / fps
                orig = fr.to_image().convert("RGB")
                image = resize_for_analysis(orig, max_side)
                mask = load_mask(wanted[i], image.size)
                yield VideoFrame(i, i // stride, t, image, image.width / orig.width, mask,
                                 np.asarray(image.convert("L"), dtype=np.float64))

    return len(wanted), gen()


class VelocityTracker:
    """Mede U entre quadros separados por pelo menos ``flow_dt`` segundos.

    Vídeos de celular/gravação de tela repetem quadros; entre quadros vizinhos o
    deslocamento seria ~0. Quadros congelados (idênticos à referência) apenas
    avançam a referência no tempo."""

    def __init__(self, flow_dt: float = 0.25) -> None:
        self.flow_dt = flow_dt
        self.ref = None

    def update(self, vf: VideoFrame, axis_dir: np.ndarray | None) -> dict | None:
        result = None
        if self.ref is not None and np.abs(vf.gray - self.ref.gray).mean() < 0.3:
            self.ref = None
        elif self.ref is not None and axis_dir is not None and vf.t - self.ref.t >= self.flow_dt:
            v = advection_velocity(self.ref.gray, vf.gray, self.ref.mask, vf.mask, axis_dir)
            if v is not None:
                result = {"u_px_s": v["along_axis"] / (vf.t - self.ref.t),
                          "camera_shift_px": [round(v["camera_dx"], 2), round(v["camera_dy"], 2)]}
            self.ref = None
        if self.ref is None and vf.mask.any():
            self.ref = vf
        return result


def velocity_stats(us: list[float]) -> dict:
    """Mediana de U e se ela é distinguível de zero.

    Erro padrão da mediana ~ 1,253 sigma / sqrt(n), com sigma robusto = IQR/1,349.
    Com câmera na mão o movimento da câmera domina e U costuma não ser significativo.
    """
    if not us:
        return {"u_px_s_median": None, "u_px_s_iqr": None, "velocity_pairs": 0, "u_significant": False}
    u = np.asarray(us, float)
    q1, med, q3 = np.percentile(u, [25, 50, 75])
    se = 1.253 * (q3 - q1) / 1.349 / np.sqrt(len(u))
    return {"u_px_s_median": float(med), "u_px_s_iqr": [float(q1), float(q3)], "velocity_pairs": len(u),
            "u_significant": bool(med > 0 and med > 2 * se)}


def axis_direction(prof: Profile) -> np.ndarray:
    """Direção média do eixo (da fonte ao fim da pluma)."""
    axis = prof.centroid[-1] - np.asarray(prof.source)
    return axis / max(np.linalg.norm(axis), 1e-9)


# --------------------------------------------------------------------------- #
# Visualização
# --------------------------------------------------------------------------- #
def draw_profile(image: Image.Image, mask: np.ndarray, prof: Profile | None) -> Image.Image:
    g = np.asarray(image.convert("L"), dtype=np.float32)[..., None].repeat(3, axis=2) * 0.6
    g[mask] = 0.6 * g[mask] + 0.4 * np.array([80, 140, 255])
    out = Image.fromarray(g.clip(0, 255).astype(np.uint8))
    if prof is None:
        return out
    d = ImageDraw.Draw(out)
    d.line([tuple(c) for c in prof.centroid], fill=(255, 220, 0), width=2)
    for c, n, s2, used, tr in zip(prof.centroid, prof.normal, prof.sigma2, prof.used, prof.truncated):
        sg = np.sqrt(s2)
        col = (80, 255, 120) if used else (255, 70, 70) if tr else (170, 170, 170)
        d.line([tuple(c - sg * n), tuple(c + sg * n)], fill=col, width=2)
    x, y = prof.source
    d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=(255, 0, 255), width=3)
    return out


def plot_profile(prof: Profile, path: Path, unit: str, scale: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s, s2 = prof.s * scale, prof.sigma2 * scale ** 2
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=130)
    ax.scatter(s[prof.used], s2[prof.used], s=18, color="#2a7ab9", label="seções usadas")
    ax.scatter(s[~prof.used], s2[~prof.used], s=18, color="#bbbbbb", label="descartadas / truncadas")
    if "k_over_u_px" in prof.fit:
        xx = np.linspace(0, s.max(), 50)
        sigma0 = prof.fit["sigma0_px"] * scale
        ax.plot(xx, sigma0 ** 2 + 2 * prof.fit["k_over_u_px"] * scale * xx, color="#d9480f",
                label=f"ajuste: K/U = {prof.fit['k_over_u_px'] * scale:.3g} {unit} "
                      f"(R² = {prof.fit['fit_r2']:.2f})")
    ax.set_xlabel(f"distância ao longo do eixo s ({unit})")
    ax.set_ylabel(f"σ² transversal ({unit}²)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_timeseries(rows: list[dict], path: Path, k_key: str, k_unit: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.array([r["time_s"] for r in rows])
    k = np.array([np.nan if r.get(k_key) is None else r[k_key] for r in rows], dtype=float)
    u = np.array([np.nan if r.get("u_px_s") is None else r["u_px_s"] for r in rows], dtype=float)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 5), dpi=130, sharex=True)
    a1.plot(t, k, ".", ms=3, color="#2a7ab9")
    a1.axhline(np.nanmedian(k), color="#d9480f", lw=1, label=f"mediana {np.nanmedian(k):.3g}")
    a1.set_ylabel(f"{k_key} ({k_unit})")
    a1.legend(fontsize=8, frameon=False)
    a2.plot(t, u, ".", ms=3, color="#2f9e44")
    a2.set_ylabel("U ao longo do eixo (px/s)")
    a2.set_xlabel("tempo (s)")
    for a in (a1, a2):
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Processamento
# --------------------------------------------------------------------------- #
def physical(fit: dict, px_scale: float | None, u_px_s: float | None, wind: float | None) -> dict:
    """Converte K/U (px de análise) para unidades físicas, quando possível.

    px_scale: metros por px de análise. u_px_s: velocidade medida (px de análise/s).
    """
    out = {}
    ku = fit.get("k_over_u_px")
    if ku is None:
        return out
    if px_scale:
        out["k_over_u_m"] = ku * px_scale
    if wind is not None and px_scale:
        out["u_m_s"] = wind
        out["k_m2_s"] = ku * px_scale * wind
    elif u_px_s is not None:
        out["k_px2_s"] = ku * u_px_s
        if px_scale:
            out["u_m_s"] = u_px_s * px_scale
            out["k_m2_s"] = ku * u_px_s * px_scale ** 2
    return out


def analysis_source(params: DiffusionParams, mask: np.ndarray, factor: float) -> tuple[float, float]:
    if params.source_xy is not None:
        return params.source_xy[0] * factor, params.source_xy[1] * factor
    return find_source(mask, params.bottom_frac)


def process_image(seg_dir: Path, source: Path, params: DiffusionParams, dparams: DensityParams,
                  max_side: int, scale: float | None, wind: float | None) -> dict:
    orig = Image.open(source).convert("RGB")
    image = resize_for_analysis(orig, max_side)
    factor = image.width / orig.width  # px de análise por px original
    mask = load_mask(seg_dir / "mask.png", image.size)
    out = seg_dir / "diffusion"
    out.mkdir(exist_ok=True)

    if not mask.any():
        return {"image": str(source), "error": "sem pluma"}
    wmap = weight_map(image, mask, params.weight, dparams)
    src = analysis_source(params, mask, factor)
    prof = plume_profile(wmap, mask, params, src)
    if prof is None:
        return {"image": str(source), "error": "pluma pequena demais para o perfil"}
    prof.fit = fit_profile(prof)

    px_scale = scale / factor if scale else None  # m por px de análise
    fit = {**prof.fit}
    if "k_over_u_px" in fit:
        fit["k_over_u_px"] /= factor  # reporta em px da imagem original
        fit["sigma0_px"] /= factor
    result = {
        "image": str(source),
        "analysis_size": list(image.size),
        "weight": params.weight,
        "source_xy": [round(src[0] / factor, 1), round(src[1] / factor, 1)],
        "scale_m_per_px": scale,
        **fit,
        **physical(prof.fit, px_scale, None, wind),
        "profile": [
            {"s_px": round(float(s / factor), 2), "sigma_px": round(float(np.sqrt(v) / factor), 2),
             "centroid_xy": [round(float(c[0] / factor), 1), round(float(c[1] / factor), 1)],
             "truncated": bool(t), "used": bool(u)}
            for s, v, c, t, u in zip(prof.s, prof.sigma2, prof.centroid, prof.truncated, prof.used)
        ],
    }
    draw_profile(image, mask, prof).save(out / "diffusion.png")
    unit_scale, unit = (px_scale, "m") if px_scale else (1 / factor, "px")
    plot_profile(prof, out / "sigma2_vs_s.png", unit, unit_scale)
    with open(out / "diffusion.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return result


def process_video(seg_dir: Path, source: Path, params: DiffusionParams, dparams: DensityParams,
                  max_side: int, scale: float | None, wind: float | None, stride: int, every: int,
                  flow_dt: float = 0.25) -> dict:
    """Perfil sigma^2(s) em cada quadro e velocidade U medida entre quadros
    separados por pelo menos ``flow_dt`` segundos (ver VelocityTracker)."""
    total, frames = iter_video_frames(seg_dir, source, stride, every, max_side)
    out = seg_dir / "diffusion"
    out.mkdir(exist_ok=True)

    rows = []
    tracker = VelocityTracker(flow_dt)
    factor = None
    for vf in frames:
        factor = vf.factor
        row = {"frame": vf.frame, "source_frame": vf.index, "time_s": round(vf.t, 4),
               "plume_area_px": int(vf.mask.sum())}
        prof = None
        if vf.mask.any():
            wmap = weight_map(vf.image, vf.mask, params.weight, dparams)
            prof = plume_profile(wmap, vf.mask, params, analysis_source(params, vf.mask, factor))
        v = tracker.update(vf, axis_direction(prof) if prof is not None else None)
        if prof is not None:
            prof.fit = fit_profile(prof)
            row.update({k: val for k, val in prof.fit.items() if k != "regime"})
            if v is not None:
                row.update(v)
            row.update(physical(prof.fit, scale / factor if scale else None, row.get("u_px_s"), wind))
        rows.append(row)
        ku = row.get("k_over_u_px")
        print(f"\r    quadro {len(rows)}/{total} | K/U "
              f"{'-' if ku is None else f'{ku:.1f} px'}", end="", flush=True)
    print()

    # Converte px de análise → px originais nas colunas em px.
    for r in rows:
        for k in ("k_over_u_px", "sigma0_px"):
            if k in r:
                r[k] /= factor
        if "u_px_s" in r:
            r["u_px_s"] /= factor
        if "k_px2_s" in r:
            r["k_px2_s"] /= factor ** 2

    def med(key):
        v = [r[key] for r in rows if r.get(key) is not None]
        return float(np.median(v)) if v else None

    # K do vídeo = mediana de K/U (todos os quadros) x mediana de U (pares medidos).
    p_med = med("growth_exponent_p")
    ku = med("k_over_u_px")
    vstats = velocity_stats([r["u_px_s"] for r in rows if r.get("u_px_s") is not None])
    u_px = vstats["u_px_s_median"] if vstats["u_significant"] else None
    if u_px is None and wind is None:  # K por quadro viria de um U que é só ruído
        for r in rows:
            for k in ("k_px2_s", "k_m2_s", "u_m_s"):
                r.pop(k, None)
    k_px2 = ku * u_px if ku is not None and u_px is not None else None
    if wind is not None:
        k_m2 = ku * scale * wind if ku is not None else None
    else:
        k_m2 = k_px2 * scale ** 2 if k_px2 is not None and scale else None
    summary = {
        "video": str(source), "stride": stride, "every": every, "weight": params.weight,
        "num_frames": len(rows),
        "frames_with_fit": sum(1 for r in rows if "k_over_u_px" in r),
        **vstats,
        "flow_dt_s": flow_dt,
        "scale_m_per_px": scale, "wind_m_s": wind,
        "k_over_u_px_median": ku,
        "k_over_u_m_median": ku * scale if ku is not None and scale else None,
        "u_m_s_median": wind if wind is not None else (u_px * scale if u_px is not None and scale else None),
        "k_px2_s_median": k_px2,
        "k_m2_s_median": k_m2,
        "growth_exponent_p_median": p_med,
        "regime": regime(p_med),
        "fit_r2_median": med("fit_r2"),
    }
    with open(out / "diffusion.json", "w", encoding="utf-8") as f:
        json.dump({**summary, "frames": rows}, f, indent=2, ensure_ascii=False)
    cols = ["frame", "source_frame", "time_s", "plume_area_px", "k_over_u_px", "k_over_u_m",
            "sigma0_px", "fit_r2", "growth_exponent_p", "u_px_s", "u_m_s", "k_px2_s", "k_m2_s",
            "sections_used"]
    with open(out / "diffusion.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    k_key, k_unit = ("k_m2_s", "m²/s") if summary["k_m2_s_median"] is not None else \
        ("k_px2_s", "px²/s") if summary["k_px2_s_median"] is not None else ("k_over_u_px", "px")
    plot_timeseries(rows, out / "diffusion_timeseries.png", k_key, k_unit)
    if not vstats["u_significant"] and wind is None:
        summary["warnings"] = ["U medido no vídeo não é distinguível de zero (movimento da câmera/ruído "
                               "domina): K não calculado; informe --wind"]
    return summary


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Difusividade turbulenta de plumas pelo alargamento "
                                             "transversal ao longo do eixo (usa as máscaras do segment.py).")
    ap.add_argument("seg_dirs", nargs="+", type=Path,
                    help="Diretórios de saída do segment.py (ou a raiz, ex.: output/segmentation).")
    ap.add_argument("--source", type=Path, default=None, help="Imagem/vídeo de origem (se preciso).")
    ap.add_argument("--stride", type=int, default=None, help="Stride usado na segmentação do vídeo.")
    ap.add_argument("--every", type=int, default=1, help="Analisa 1 a cada N quadros com máscara.")
    ap.add_argument("--flow-dt", type=float, default=0.25,
                    help="Intervalo mínimo (s) entre os quadros comparados para medir U no vídeo.")
    ap.add_argument("--scale", type=float, default=None,
                    help="Escala em metros por pixel na distância da pluma (padrão: scale/scale.json, se existir).")
    ap.add_argument("--wind", type=float, default=None,
                    help="Velocidade de transporte U (m/s). Precisa da escala (--scale ou scale.json). Em vídeo substitui a medida.")
    ap.add_argument("--source-xy", type=float, nargs=2, default=None, metavar=("X", "Y"),
                    help="Posição da fonte em px da imagem original (padrão: base da pluma).")
    ap.add_argument("--weight", choices=["tau", "opacity", "mask"], default="tau",
                    help="Peso da concentração em cada pixel (padrão: profundidade óptica tau).")
    ap.add_argument("--bins", type=int, default=DiffusionParams.n_bins, help="Número de seções transversais.")
    ap.add_argument("--fit-range", type=float, nargs=2, default=(0.0, 1.0), metavar=("INI", "FIM"),
                    help="Trecho do eixo usado no ajuste, em fração do comprimento (ex.: 0.3 1).")
    ap.add_argument("--keep-after-truncation", action="store_true",
                    help="Usa no ajuste também as seções depois da primeira truncada.")
    ap.add_argument("--smoke-color", type=parse_smoke_color, default=None, metavar="COR",
                    help="Cor da fumaça opaca (padrão: a do density.py, se existir, senão auto).")
    ap.add_argument("--max-side", type=int, default=800, help="Lado máximo da imagem analisada.")
    args = ap.parse_args()
    if args.source and len(args.seg_dirs) > 1:
        ap.error("--source só pode ser usado com um único diretório")
    return args


def fmt(v, spec=".3g"):
    return "-" if v is None else format(v, spec)


def main() -> int:
    from scale import load_scale

    args = parse_args()
    params = DiffusionParams(weight=args.weight, n_bins=args.bins, fit_range=tuple(args.fit_range),
                             source_xy=tuple(args.source_xy) if args.source_xy else None,
                             stop_at_truncation=not args.keep_after_truncation)
    seg_dirs = find_seg_dirs(args.seg_dirs)
    if not seg_dirs:
        print("Nenhum diretório de segmentação encontrado.", file=sys.stderr)
        return 1

    for d in seg_dirs:
        try:
            source, stride = resolve_source(d, args.source)
            scale = args.scale if args.scale is not None else load_scale(d)
            if args.scale is None and scale is not None:
                print(f"    escala do scale.py: {scale:.3g} m/px")
            smoke = args.smoke_color if args.smoke_color is not None else smoke_color_from_density(d)
            dparams = DensityParams(smoke_color=smoke)
            if (d / "masks").is_dir():
                print(f"[vídeo] {d.name}")
                s = process_video(d, source, params, dparams, args.max_side, scale, args.wind,
                                  args.stride or stride or 1, args.every, args.flow_dt)
                print(f"    {s['frames_with_fit']}/{s['num_frames']} quadros ajustados | "
                      f"K/U {fmt(s['k_over_u_px_median'])} px | U {fmt(s['u_px_s_median'])} px/s"
                      f"{'' if s['u_significant'] else ' (não significativo)'} | "
                      f"K {fmt(s['k_px2_s_median'])} px²/s, {fmt(s['k_m2_s_median'])} m²/s | "
                      f"p {fmt(s['growth_exponent_p_median'], '.2f')} ({s['regime']})")
                for w in s.get("warnings", []):
                    print(f"    [aviso] {w}")
            else:
                r = process_image(d, source, params, dparams, args.max_side, scale, args.wind)
                if "error" in r:
                    print(f"[imagem] {d.name}: {r['error']}")
                    continue
                print(f"[imagem] {d.name}: K/U {r['k_over_u_px']:.3g} px"
                      + (f" = {r['k_over_u_m']:.3g} m" if "k_over_u_m" in r else "")
                      + (f" | K {r['k_m2_s']:.3g} m²/s" if "k_m2_s" in r else "")
                      + f" | σ0 {r['sigma0_px']:.1f} px | R² {r['fit_r2']:.2f} | "
                        f"p {fmt(r['growth_exponent_p'], '.2f')} ({r['regime']}) | "
                        f"{r['sections_used']}/{r['sections_total']} seções")
        except Exception as e:
            print(f"[erro] {d}: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
