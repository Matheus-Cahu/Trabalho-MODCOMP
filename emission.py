#!/usr/bin/env python3
"""
emission.py — Taxa de emissão (kg/s) de plumas de fumaça a partir da imagem.

Quarta etapa do pipeline: combina a máscara do segment.py, a profundidade
óptica do density.py e as seções transversais do diffusion.py.

Modelo físico
-------------
1. Beer-Lambert: a massa de fumaça por área na linha de visada é

       M = tau / k_ext            [kg/m^2]

   k_ext é a eficiência de extinção por massa da fumaça (MEE, m^2/g), que
   depende do tipo de partícula (ver SMOKE_TYPES).

2. Integrando M através de uma seção transversal da pluma obtém-se a massa por
   metro de eixo:

       lambda = ∫ M dy = (scale / k_ext) * ∫ tau dy_px      [kg/m]

3. Conservação de massa numa pluma estacionária: o fluxo que atravessa
   qualquer seção é o mesmo e igual à emissão da fonte

       Q = U_ap * lambda                                    [kg/s]

   U_ap é a velocidade de transporte aparente (no plano da imagem). Se o vento U
   faz um ângulo theta com a linha de visada, U_ap = U sen(theta); a mesma
   projeção encurta o eixo, e as duas correções se cancelam no produto, então
   basta usar U_ap.

Como Q deve ser constante ao longo do eixo, cada seção dá uma estimativa
independente: a dispersão entre elas indica a consistência do resultado.

Fontes do vento U (todas opcionais, em ordem de prioridade)
-----------------------------------------------------------
1. --wind: velocidade informada à mão (m/s), projetada com --wind-angle.
2. --era5: dados georreferenciados do ERA5 (wind.py), interpolados no local
   (--lat/--lon) e no horário (--era5-time) da fonte e levados à altura da
   pluma (--plume-height) pela lei de potência ajustada entre 10 m e 100 m.
   Com --camera-azimuth, o ângulo vento-visada sai da direção do vento do ERA5;
   sem ele, usa-se --wind-angle.
3. Vídeo sem --wind/--era5: U medido pelo fluxo óptico da pluma (precisa de escala).
Sem nenhuma delas, o resultado é relativo (px). O vento do ERA5 é gravado no
bloco "wind" do emission.json; em vídeo, "u_video_m_s" permite compará-lo com
o U medido na imagem.

Hipóteses e limitações (importantes!)
-------------------------------------
* Fumaça absorvente: por padrão a cor da fumaça opaca é preta (sem luz
  espalhada pela própria pluma), o que dá a transmitância t = I/B. Fumaça
  clara (vapor d'água, fumaça branca) viola isso e o resultado não vale.
* Saturação: pixels quase opacos têm tau limitado (4,6), então nos núcleos
  densos Q é um limite inferior. O relatório informa a fração saturada.
* k_ext tem incerteza de ~±30-50%; o intervalo do tipo de fumaça é propagado.
* Perto da fonte a pluma sobe por empuxo; U ali é a velocidade de subida, não o vento.

Saídas (em <dir de segmentação>/emission/):
    imagem:  emission.json, emission.png (massa por área + seções), emission_profile.png
    vídeo:   emission.json (por quadro + resumo), emission.csv, emission_timeseries.png

Exemplos:
    python emission.py output/segmentation/pluma                         # relativo (sem escala/vento)
    python emission.py output/segmentation/pluma --scale 2 --wind 4 --wind-angle 70
    python emission.py output/segmentation/pluma --scale 2 --wind 4 --smoke-type carbono-negro
    python emission.py output/segmentation --scale 0.3                    # vídeo: U medido
    # vento do ERA5 (Watts Bar, 18/01/2021 14:00 UTC, pluma a ~150 m, câmera apontando para 30°):
    python emission.py output/segmentation/watts --era5 watts.zip --era5-time 2021-01-18T14:00Z --lat 35.6028 --lon -84.7894 --plume-height 150 --camera-azimuth 30
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from density import (
    MAX_OPACITY_FOR_TAU,
    DensityParams,
    analyze,
    colormap,
    find_seg_dirs,
    load_mask,
    parse_smoke_color,
    resize_for_analysis,
    resolve_source,
)
from diffusion import (
    DiffusionParams,
    velocity_stats,
    Profile,
    VelocityTracker,
    analysis_source,
    axis_direction,
    iter_video_frames,
    plume_profile,
)
from wind import MIN_VIEW_ANGLE, angle_to_line_of_sight, era5_wind

# Eficiência de extinção por massa a ~550 nm (m^2/g): (valor central, mínimo, máximo).
# Ordens de grandeza da literatura (Reid et al. 2005; Bond & Bergstrom 2006; Hand & Malm 2007).
SMOKE_TYPES = {
    "biomassa": (4.0, 3.0, 5.0),  # queimadas, incêndios florestais/urbanos
    "carbono-negro": (7.5, 6.0, 9.0),  # fuligem preta (diesel, combustão rica)
    "industrial": (3.0, 2.0, 4.5),  # aerossol urbano/industrial misto
}
SATURATION_WARN = 0.05  # fração de pixels saturados acima da qual Q vira limite inferior


# --------------------------------------------------------------------------- #
# Núcleo do cálculo
# --------------------------------------------------------------------------- #
def tau_map(image: Image.Image, mask: np.ndarray, dparams: DensityParams) -> tuple[np.ndarray, np.ndarray, dict]:
    """Profundidade óptica por pixel (0 fora da máscara), opacidade e métricas do density."""
    metrics, maps = analyze(image, mask, dparams)
    if maps is None:
        return np.zeros(mask.shape), np.zeros(mask.shape), metrics
    a = np.nan_to_num(maps.opacity, nan=0.0).astype(np.float64)
    tau = np.where(mask, -np.log(1.0 - np.minimum(a, MAX_OPACITY_FOR_TAU)), 0.0)
    return tau, a, metrics


def line_integrals(prof: Profile) -> np.ndarray:
    """∫ tau dy de cada seção (px): soma de tau na faixa / espessura da faixa."""
    return prof.weight / prof.bin_width


def section_stats(prof: Profile, factor: float) -> dict:
    """Estatísticas de ∫ tau dy (em px da imagem original) nas seções válidas."""
    lam = line_integrals(prof) / factor
    used = lam[prof.used]
    if used.size == 0:
        return {"error": "nenhuma seção válida (pluma truncada ou pequena demais)"}
    return {
        "tau_line_integral_px": float(np.median(used)),
        "tau_line_integral_p25_px": float(np.percentile(used, 25)),
        "tau_line_integral_p75_px": float(np.percentile(used, 75)),
        "section_cv": float(used.std() / max(used.mean(), 1e-12)),  # consistência entre seções
        "sections_used": int(prof.used.sum()),
        "sections_total": int(len(prof.s)),
    }


def to_physical(tau_int_px: float, scale: float | None, u_ap: float | None, mee: tuple) -> dict:
    """∫tau dy (px) → lambda (kg/m) e Q (kg/s), com o intervalo de k_ext.

    tau_int_px: ∫ tau dy em px originais; scale: m/px; u_ap: velocidade aparente (m/s);
    mee: (central, mín, máx) em m^2/g.
    """
    if not scale:
        return {}
    k_c, k_lo, k_hi = (m * 1000.0 for m in mee)  # m^2/g → m^2/kg
    lam = tau_int_px * scale  # ∫ tau dy em metros
    out = {"mass_per_length_kg_m": lam / k_c}
    if u_ap is not None:
        q = u_ap * lam
        out.update({
            "u_apparent_m_s": u_ap,
            "emission_kg_s": q / k_c,
            "emission_kg_s_range": [q / k_hi, q / k_lo],
            "emission_t_h": q / k_c * 3.6,
        })
    return out


# --------------------------------------------------------------------------- #
# Visualização
# --------------------------------------------------------------------------- #
def draw_emission(image: Image.Image, mask: np.ndarray, tau: np.ndarray, prof: Profile | None,
                  label: str) -> Image.Image:
    """Profundidade óptica (∝ massa por área) colorida, com as seções usadas."""
    g = np.asarray(image.convert("L"), dtype=np.float32)[..., None].repeat(3, axis=2) * 0.6
    vmax = np.percentile(tau[mask], 99) if mask.any() else 1.0
    col = colormap(tau / max(vmax, 1e-6)).astype(np.float32)
    g[mask] = 0.25 * g[mask] + 0.75 * col[mask]
    out = Image.fromarray(g.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(out)
    if prof is not None:
        for c, n, s2, used in zip(prof.centroid, prof.normal, prof.sigma2, prof.used):
            half = np.sqrt(s2)
            d.line([tuple(c - half * n), tuple(c + half * n)],
                   fill=(80, 255, 120) if used else (150, 150, 150), width=1)
        x, y = prof.source
        d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=(255, 0, 255), width=3)
    d.text((15, out.height - 25), label, fill=(255, 255, 255))
    return out


def plot_profile(prof: Profile, factor: float, path: Path, ylabel: str, yscale: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = prof.s / factor
    lam = line_integrals(prof) / factor * yscale
    med = np.median(lam[prof.used]) if prof.used.any() else np.nan
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=130)
    ax.plot(s[prof.used], lam[prof.used], "o", ms=4, color="#2a7ab9", label="seções usadas")
    ax.plot(s[~prof.used], lam[~prof.used], "o", ms=4, color="#bbbbbb", label="descartadas / truncadas")
    ax.axhline(med, color="#d9480f", lw=1.2, label=f"mediana {med:.3g}")
    ax.set_xlabel("distância ao longo do eixo s (px)")
    ax.set_ylabel(ylabel)
    ax.set_title("Conservação de massa: o fluxo deveria ser constante ao longo do eixo", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_timeseries(rows: list[dict], path: Path, key: str, label: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.array([r["time_s"] for r in rows])
    y = np.array([np.nan if r.get(key) is None else r[key] for r in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(7, 3.4), dpi=130)
    ax.plot(t, y, ".", ms=3, color="#2a7ab9")
    if np.isfinite(y).any():
        ax.axhline(np.nanmedian(y), color="#d9480f", lw=1, label=f"mediana {np.nanmedian(y):.3g}")
        ax.legend(fontsize=8, frameon=False)
    ax.set_xlabel("tempo (s)")
    ax.set_ylabel(label)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Processamento
# --------------------------------------------------------------------------- #
def frame_emission(image, mask, factor, dparams, pparams):
    """Perfil, ∫tau dy e diagnósticos de um quadro/imagem."""
    tau, opacity, dmetrics = tau_map(image, mask, dparams)
    prof = plume_profile(tau, mask, pparams, analysis_source(pparams, mask, factor))
    info = {
        "smoke_tone": dmetrics.get("smoke_tone"),
        "smoke_color_rgb": dmetrics.get("smoke_color_rgb"),
        "saturated_frac": float((opacity[mask] >= MAX_OPACITY_FOR_TAU).mean()) if mask.any() else 0.0,
    }
    if prof is not None:
        info.update(section_stats(prof, factor))
    return tau, prof, info


def warnings_for(info: dict) -> list[str]:
    w = []
    if info.get("smoke_tone") == "clara":
        w.append("fumaça mais clara que o fundo: a hipótese de fumaça absorvente não vale "
                 "(vapor/fumaça branca); a massa estimada não é confiável")
    if info.get("saturated_frac", 0) > SATURATION_WARN:
        w.append(f"{100 * info['saturated_frac']:.0f}% dos pixels estão saturados (quase opacos): "
                 "a emissão é um limite inferior")
    if info.get("section_cv", 0) > 0.5:
        w.append("as seções discordam muito entre si (CV > 0,5): pluma não estacionária, "
                 "oclusões ou máscara incompleta")
    return w


def add_wind(result: dict, wind: dict | None) -> None:
    """Grava o bloco do ERA5 (opcional) e a faixa de Q que vem da incerteza do vento (Q ∝ U)."""
    if wind is None:
        return
    result["wind"] = wind
    result["warnings"] += wind["warnings"]
    q = result.get("emission_kg_s")
    if q is not None and wind.get("u_apparent_m_s"):
        result["emission_kg_s_wind_range"] = [q * u / wind["u_apparent_m_s"] for u in wind["u_apparent_range_m_s"]]


def process_image(seg_dir, source, dparams, pparams, max_side, scale, u_ap, mee, wind=None) -> dict:
    orig = Image.open(source).convert("RGB")
    image = resize_for_analysis(orig, max_side)
    factor = image.width / orig.width
    mask = load_mask(seg_dir / "mask.png", image.size)
    if not mask.any():
        return {"image": str(source), "error": "sem pluma"}
    tau, prof, info = frame_emission(image, mask, factor, dparams, pparams)
    if prof is None or "error" in info:
        return {"image": str(source), "error": info.get("error", "pluma pequena demais para o perfil")}

    phys = to_physical(info["tau_line_integral_px"], scale, u_ap, mee)
    result = {"image": str(source), "scale_m_per_px": scale, "mee_m2_g": list(mee), **info, **phys}
    if scale and u_ap is not None:
        result["emission_kg_s_section_iqr"] = [
            info["tau_line_integral_p25_px"] * scale * u_ap / (mee[0] * 1000),
            info["tau_line_integral_p75_px"] * scale * u_ap / (mee[0] * 1000)]
    result["warnings"] = warnings_for(info)
    add_wind(result, wind)

    out = seg_dir / "emission"
    out.mkdir(exist_ok=True)
    if "emission_kg_s" in phys:
        label = f"Q = {phys['emission_kg_s']:.3g} kg/s ({phys['emission_t_h']:.3g} t/h)"
        yscale, ylabel = scale * u_ap / (mee[0] * 1000), "fluxo de massa Q (kg/s)"
    elif "mass_per_length_kg_m" in phys:
        label = f"massa por metro de eixo = {phys['mass_per_length_kg_m']:.3g} kg/m"
        yscale, ylabel = scale / (mee[0] * 1000), "massa por metro de eixo (kg/m)"
    else:
        label = f"integral de tau na secao = {info['tau_line_integral_px']:.3g} px (relativo)"
        yscale, ylabel = 1.0, "∫ τ dy (px)"
    draw_emission(image, mask, tau, prof, label).save(out / "emission.png")
    plot_profile(prof, factor, out / "emission_profile.png", ylabel, yscale)
    with open(out / "emission.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return result


def process_video(seg_dir, source, dparams, pparams, max_side, scale, u_ap, mee,
                  stride, every, flow_dt, wind=None) -> dict:
    """Q por quadro. Sem --wind/--era5, U vem da textura da pluma (VelocityTracker, px/s);
    nos quadros sem medida própria usa-se a mediana de U do vídeo."""
    total, frames = iter_video_frames(seg_dir, source, stride, every, max_side)
    tracker = VelocityTracker(flow_dt)
    rows, factor = [], None
    for vf in frames:
        factor = vf.factor
        row = {"frame": vf.frame, "source_frame": vf.index, "time_s": round(vf.t, 4),
               "plume_area_px": int(vf.mask.sum())}
        prof = None
        if vf.mask.any():
            _, prof, info = frame_emission(vf.image, vf.mask, factor, dparams, pparams)
            row.update({k: v for k, v in info.items() if k not in ("smoke_color_rgb",)})
        v = tracker.update(vf, axis_direction(prof) if prof is not None else None)
        if v is not None:
            row["u_px_s"] = v["u_px_s"] / factor  # px originais/s
        rows.append(row)
        li = row.get("tau_line_integral_px")
        print(f"\r    quadro {len(rows)}/{total} | ∫τdy {'-' if li is None else f'{li:.1f} px'}",
              end="", flush=True)
    print()

    us = [r["u_px_s"] for r in rows if r.get("u_px_s") is not None]
    vstats = velocity_stats(us)
    # U não significativo (câmera na mão, ruído) não é usado; só --wind.
    u_med_px = vstats["u_px_s_median"] if vstats["u_significant"] else None
    if u_med_px is None:
        for r in rows:
            r.pop("u_px_s", None)
    for r in rows:
        li = r.get("tau_line_integral_px")
        if li is None:
            continue
        u_px = r.get("u_px_s", u_med_px)
        r["relative_emission_px2_s"] = li * u_px if u_px is not None else None  # ∝ Q·k_ext/scale²
        u_r = u_ap if u_ap is not None else (u_px * scale if (u_px is not None and scale) else None)
        r.update(to_physical(li, scale, u_r, mee))

    def med(key):
        v = [r[key] for r in rows if r.get(key) is not None]
        return float(np.median(v)) if v else None

    li_med = med("tau_line_integral_px")
    u_used = u_ap if u_ap is not None else (u_med_px * scale if (u_med_px is not None and scale) else None)
    summary = {
        "video": str(source), "stride": stride, "every": every, "flow_dt_s": flow_dt,
        "scale_m_per_px": scale, "mee_m2_g": list(mee),
        "num_frames": len(rows),
        "frames_with_profile": sum(1 for r in rows if "tau_line_integral_px" in r),
        **vstats,
        "u_video_m_s": u_med_px * scale if (u_med_px is not None and scale) else None,  # p/ comparar com --wind/--era5
        "tau_line_integral_px_median": li_med,
        "relative_emission_px2_s_median": med("relative_emission_px2_s"),
        "saturated_frac_median": med("saturated_frac"),
        **({f"{k}": v for k, v in to_physical(li_med, scale, u_used, mee).items()} if li_med else {}),
        "emission_kg_s_frame_median": med("emission_kg_s"),
        "emission_kg_s_frame_p10_p90": (
            [float(np.percentile(q, 10)), float(np.percentile(q, 90))]
            if (q := [r["emission_kg_s"] for r in rows if r.get("emission_kg_s") is not None]) else None),
    }
    summary["warnings"] = ([] if vstats["u_significant"] or u_ap is not None else
                           ["U medido no vídeo não é distinguível de zero (movimento da câmera/ruído "
                            "domina): Q não calculado; informe --wind ou --era5"])
    summary["warnings"] += warnings_for({
        "smoke_tone": max(set(t := [r.get("smoke_tone") for r in rows if r.get("smoke_tone")]),
                          key=t.count) if any(r.get("smoke_tone") for r in rows) else None,
        "saturated_frac": summary["saturated_frac_median"] or 0,
        "section_cv": med("section_cv") or 0,
    })
    add_wind(summary, wind)

    out = seg_dir / "emission"
    out.mkdir(exist_ok=True)
    with open(out / "emission.json", "w", encoding="utf-8") as f:
        json.dump({**summary, "frames": rows}, f, indent=2, ensure_ascii=False)
    cols = ["frame", "source_frame", "time_s", "plume_area_px", "tau_line_integral_px", "section_cv",
            "saturated_frac", "u_px_s", "relative_emission_px2_s", "mass_per_length_kg_m",
            "u_apparent_m_s", "emission_kg_s", "emission_t_h"]
    with open(out / "emission.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    key, label = ("emission_kg_s", "Q (kg/s)") if summary.get("emission_kg_s_frame_median") is not None \
        else ("relative_emission_px2_s", "emissão relativa ∫τdy·U (px²/s)")
    plot_timeseries(rows, out / "emission_timeseries.png", key, label)
    return summary


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_mee(text: str) -> tuple[float, float, float]:
    t = text.strip().lower()
    if t in SMOKE_TYPES:
        return SMOKE_TYPES[t]
    try:
        v = float(t)
    except ValueError:
        raise argparse.ArgumentTypeError(f"use {', '.join(SMOKE_TYPES)} ou um número em m²/g")
    return (v, v, v)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Taxa de emissão de plumas (kg/s) por Beer-Lambert + "
                                             "conservação de massa (usa as máscaras do segment.py).")
    ap.add_argument("seg_dirs", nargs="+", type=Path,
                    help="Diretórios de saída do segment.py (ou a raiz, ex.: output/segmentation).")
    ap.add_argument("--source", type=Path, default=None, help="Imagem/vídeo de origem (se preciso).")
    ap.add_argument("--stride", type=int, default=None, help="Stride usado na segmentação do vídeo.")
    ap.add_argument("--every", type=int, default=1, help="Analisa 1 a cada N quadros com máscara.")
    ap.add_argument("--flow-dt", type=float, default=0.25,
                    help="Intervalo mínimo (s) entre quadros comparados para medir U no vídeo.")
    ap.add_argument("--scale", type=float, default=None,
                    help="Metros por pixel na distância da pluma (padrão: scale/scale.json, se existir).")
    ap.add_argument("--wind", type=float, default=None, help="Velocidade do vento na altura da pluma (m/s).")
    ap.add_argument("--wind-angle", type=float, default=None,
                    help="Ângulo (graus) entre o vento e a linha de visada da câmera (padrão 90 = perpendicular).")
    era5 = ap.add_argument_group("vento do ERA5 (opcional; ver wind.py)")
    era5.add_argument("--era5", type=Path, default=None,
                      help="Arquivo .nc ou .zip do ERA5 (u10/v10, u100/v100, blh) no local da fonte.")
    era5.add_argument("--era5-time", default=None,
                      help="Horário da imagem/vídeo em ISO 8601, UTC ou com fuso (ex.: 2021-01-18T09:00-05:00).")
    era5.add_argument("--lat", type=float, default=None, help="Latitude da fonte (padrão: centro da grade).")
    era5.add_argument("--lon", type=float, default=None, help="Longitude da fonte (oeste negativo).")
    era5.add_argument("--plume-height", type=float, default=100.0,
                      help="Altura da pluma acima do solo nas seções medidas (m, padrão 100).")
    era5.add_argument("--camera-azimuth", type=float, default=None,
                      help="Direção para onde a câmera aponta (graus a partir do norte); dá o ângulo "
                           "vento-visada a partir da direção do vento do ERA5.")
    ap.add_argument("--smoke-type", "--mee", dest="mee", type=parse_mee, default=SMOKE_TYPES["biomassa"],
                    metavar="TIPO", help=f"Tipo de fumaça ({', '.join(SMOKE_TYPES)}) ou k_ext em m²/g "
                                         "(padrão: biomassa, 4 m²/g).")
    ap.add_argument("--smoke-color", type=parse_smoke_color, default=parse_smoke_color("black"),
                    metavar="COR", help="Cor da fumaça opaca (padrão: black = fumaça absorvente).")
    ap.add_argument("--source-xy", type=float, nargs=2, default=None, metavar=("X", "Y"),
                    help="Posição da fonte em px da imagem original (padrão: base da pluma).")
    ap.add_argument("--bins", type=int, default=40, help="Número de seções transversais.")
    ap.add_argument("--fit-range", type=float, nargs=2, default=(0.0, 1.0), metavar=("INI", "FIM"),
                    help="Trecho do eixo (fração do comprimento) cujas seções entram na estimativa.")
    ap.add_argument("--max-side", type=int, default=800, help="Lado máximo da imagem analisada.")
    args = ap.parse_args()
    if args.source and len(args.seg_dirs) > 1:
        ap.error("--source só pode ser usado com um único diretório")
    if args.wind_angle is not None and not 0 < args.wind_angle <= 90:
        ap.error("--wind-angle deve estar em (0, 90]")
    if args.wind is not None and args.era5 is not None:
        ap.error("use --wind ou --era5, não os dois")
    if args.era5 is None and any(v is not None for v in (args.era5_time, args.lat, args.lon, args.camera_azimuth)):
        ap.error("--era5-time, --lat, --lon e --camera-azimuth só valem com --era5")
    if args.camera_azimuth is not None and args.wind_angle is not None:
        ap.error("use --camera-azimuth ou --wind-angle, não os dois")
    if args.plume_height <= 0:
        ap.error("--plume-height deve ser positivo")
    return args


def resolve_wind(args) -> tuple[float | None, dict | None]:
    """U_ap (m/s) a partir de --wind ou do ERA5, e o bloco "wind" do JSON (só com ERA5).

    Sem --wind e sem --era5 devolve (None, None): o resultado fica relativo ou,
    em vídeo, usa o U medido pelo fluxo óptico — como antes.
    """
    angle = args.wind_angle if args.wind_angle is not None else 90.0
    if args.wind is not None:
        return args.wind * np.sin(np.radians(angle)), None
    if args.era5 is None:
        return None, None
    w = era5_wind(args.era5, args.era5_time, args.lat, args.lon, args.plume_height)
    if args.camera_azimuth is not None:
        angle = angle_to_line_of_sight(w["direction_from_deg"], args.camera_azimuth)
        w["camera_azimuth_deg"] = args.camera_azimuth
    w["wind_angle_deg"] = angle
    if angle < 5.0:  # vento quase na linha de visada: U_ap ~ 0 e Q sem sentido
        w["u_apparent_m_s"] = None
        w["warnings"].append(f"vento quase paralelo à linha de visada ({angle:.0f}°): Q não calculado")
        return None, w
    if angle < MIN_VIEW_ANGLE:
        w["warnings"].append(f"ângulo vento-visada pequeno ({angle:.0f}°): U_ap = U sen(θ) é muito sensível "
                             "a erros na direção do vento")
    sin_t = float(np.sin(np.radians(angle)))
    w["u_apparent_m_s"] = w["speed_m_s"] * sin_t
    w["u_apparent_range_m_s"] = [u * sin_t for u in w["speed_range_m_s"]]
    return w["u_apparent_m_s"], w


def fmt(v, spec=".3g"):
    return "-" if v is None else format(v, spec)


def main() -> int:
    from scale import load_scale

    args = parse_args()
    dparams = DensityParams(smoke_color=args.smoke_color)
    pparams = DiffusionParams(weight="tau", n_bins=args.bins, fit_range=tuple(args.fit_range),
                              source_xy=tuple(args.source_xy) if args.source_xy else None)
    try:
        u_ap, wind = resolve_wind(args)
    except (RuntimeError, ValueError, OSError) as e:  # só acontece quando --era5 foi pedido
        print(f"[erro] ERA5: {e}", file=sys.stderr)
        return 1
    if wind is not None:
        print(f"    vento ERA5 ({wind['time_utc']}, {wind['lat']:.4f}, {wind['lon']:.4f}): "
              f"{wind['speed_m_s']:.2f} m/s a {wind['height_used_m']:.0f} m "
              f"(faixa {wind['speed_range_m_s'][0]:.2f}-{wind['speed_range_m_s'][1]:.2f}), "
              f"vindo de {wind['direction_from_deg']:.0f}° | ângulo com a visada {wind['wind_angle_deg']:.0f}° "
              f"| U_ap {fmt(wind['u_apparent_m_s'], '.2f')} m/s")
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
            if (d / "masks").is_dir():
                print(f"[vídeo] {d.name}")
                s = process_video(d, source, dparams, pparams, args.max_side, scale, u_ap, args.mee,
                                  args.stride or stride or 1, args.every, args.flow_dt, wind)
                print(f"    ∫τdy {fmt(s['tau_line_integral_px_median'])} px | U {fmt(s['u_px_s_median'])} px/s"
                      f" | emissão relativa {fmt(s['relative_emission_px2_s_median'])} px²/s"
                      + (f" | Q {s['emission_kg_s']:.3g} kg/s ({s['emission_t_h']:.3g} t/h)"
                         if "emission_kg_s" in s else ""))
                warns = s["warnings"]
            else:
                r = process_image(d, source, dparams, pparams, args.max_side, scale, u_ap, args.mee, wind)
                if "error" in r:
                    print(f"[imagem] {d.name}: {r['error']}")
                    continue
                msg = (f"[imagem] {d.name}: ∫τdy {r['tau_line_integral_px']:.3g} px "
                       f"(IQR {r['tau_line_integral_p25_px']:.3g}-{r['tau_line_integral_p75_px']:.3g}, "
                       f"{r['sections_used']}/{r['sections_total']} seções)")
                if "emission_kg_s" in r:
                    lo, hi = r["emission_kg_s_range"]
                    msg += (f" | Q {r['emission_kg_s']:.3g} kg/s = {r['emission_t_h']:.3g} t/h "
                            f"(k_ext: {lo:.3g}-{hi:.3g} kg/s)")
                    if "emission_kg_s_wind_range" in r:
                        wlo, whi = r["emission_kg_s_wind_range"]
                        msg += f" (vento ERA5: {wlo:.3g}-{whi:.3g} kg/s)"
                elif "mass_per_length_kg_m" in r:
                    msg += f" | {r['mass_per_length_kg_m']:.3g} kg/m (falta --wind ou --era5 para Q)"
                else:
                    msg += (" | relativo (falta --scale para kg/s)" if u_ap is not None else
                            " | relativo (falta --scale e --wind/--era5 para kg/s)")
                print(msg)
                warns = r["warnings"]
            for w in warns:
                print(f"    [aviso] {w}")
        except Exception as e:
            print(f"[erro] {d}: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
