#!/usr/bin/env python3
"""
wind.py — Vento na altura da pluma a partir de dados do ERA5 (opcional).

Módulo auxiliar (não é uma etapa do pipeline): o emission.py o usa quando
recebe --era5. Os dados georreferenciados são sempre opcionais; sem eles o
emission.py continua usando --wind, o U medido no vídeo ou o resultado relativo.

Entrada: arquivo NetCDF do ERA5 "single levels" baixado do Copernicus CDS
(o .nc ou o .zip que o CDS entrega). Variáveis usadas:
    u10, v10    componentes do vento a 10 m (m/s)
    u100, v100  componentes do vento a 100 m (m/s)
    blh         altura da camada limite (m), opcional
Basta ter um dos pares (10 m ou 100 m); com os dois, o perfil vem dos dados.

Modelo físico
-------------
1. Interpolação: as componentes u e v são interpoladas linearmente no tempo
   (entre as duas horas vizinhas) e bilinearmente no espaço (entre os quatro
   pontos de grade de 0,25° vizinhos à fonte). Interpola-se u e v, e não a
   velocidade, para que a direção também seja interpolada corretamente.

2. Perfil vertical (lei de potência):

       U(z) = U_100 * (z / 100)^alpha,    alpha = ln(U_100 / U_10) / ln(10)

   alpha é estimado pelos próprios dados nos níveis de 10 m e 100 m (estável:
   alpha ~0,3-0,5; neutro: ~1/7; instável: ~0,1). Com um nível só, usa-se
   alpha = 1/7 (atmosfera neutra).

3. Topo da camada limite: acima de blh o perfil de superfície não vale; supõe-se
   o vento constante acima dela, ou seja, z é limitado a max(blh, 100 m).

4. Projeção na imagem: se a câmera aponta para o azimute A (graus a partir do
   norte, sentido horário) e o vento vem de D, o ângulo entre o vento e a linha
   de visada é theta = arcsen|sen(D - A)| e U_ap = U sen(theta).

Hipóteses e limitações
----------------------
* ERA5 é uma reanálise horária com grade de ~25 km: representa o vento médio
  da região, não rajadas nem efeitos locais (relevo, a própria usina).
* O horário da imagem deve ser informado em UTC ou com fuso (ex.: -05:00).
* A direção é a do nível mais próximo de 100 m; a rotação do vento com a
  altura é ignorada.
* A faixa "speed_range_m_s" (mín.-máx. nos pontos de grade e horas vizinhos)
  é uma medida simples da incerteza do vento.
* Ler NetCDF4 precisa do pacote netCDF4 (opcional, só para --era5).

Saída: dicionário (impresso em JSON quando executado diretamente; gravado no
bloco "wind" do emission.json quando usado pelo emission.py).

Exemplos:
    python wind.py watts.zip --time 2021-01-18T14:00Z --lat 35.6028 --lon -84.7894 --height 150
    python wind.py era5.nc --time "2021-01-18T09:00-05:00" --camera-azimuth 30
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ALPHA_NEUTRAL = 1.0 / 7.0  # expoente da lei de potência para atmosfera neutra
ALPHA_LIMITS = (0.0, 0.6)  # faixa física aceita para o expoente estimado
MIN_VIEW_ANGLE = 30.0  # graus; abaixo disso U_ap = U sen(theta) fica muito sensível ao ângulo


# --------------------------------------------------------------------------- #
# Leitura do arquivo
# --------------------------------------------------------------------------- #
def _netcdf4():
    try:
        import netCDF4
    except ImportError:
        raise RuntimeError("ler o ERA5 precisa do pacote netCDF4 (pip install netCDF4); "
                           "sem --era5 ele não é necessário") from None
    return netCDF4


def open_era5(path: Path):
    """Abre o .nc do ERA5, ou o .nc com o vento dentro do .zip entregue pelo CDS."""
    nc = _netcdf4()
    path = Path(path)
    if path.suffix.lower() != ".zip":
        return nc.Dataset(path)
    with zipfile.ZipFile(path) as z:
        names = sorted((n for n in z.namelist() if n.endswith(".nc")), key=lambda n: "instant" not in n)
        for n in names:
            ds = nc.Dataset(n, memory=z.read(n))
            if "u10" in ds.variables or "u100" in ds.variables:
                return ds
            ds.close()
    raise ValueError(f"nenhum .nc com vento (u10/u100) dentro de {path.name}")


def parse_time(text: str) -> datetime:
    """ISO 8601 → datetime em UTC. Sem fuso, supõe-se UTC (o ERA5 está em UTC)."""
    t = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


def _weights(axis: np.ndarray, x: float, name: str) -> list[tuple[int, float]]:
    """Índices e pesos da interpolação linear 1D (eixo em qualquer ordem)."""
    if len(axis) == 1:
        return [(0, 1.0)]
    order = np.argsort(axis)
    a = axis[order]
    tol = 1e-6 * max(1.0, abs(a[-1] - a[0]))
    if not a[0] - tol <= x <= a[-1] + tol:
        raise ValueError(f"{name} = {x:g} fora do arquivo ERA5 ({a[0]:g} a {a[-1]:g})")
    j = int(np.clip(np.searchsorted(a, x, side="right") - 1, 0, len(a) - 2))
    w = float(np.clip((x - a[j]) / (a[j + 1] - a[j]), 0.0, 1.0))
    return [(int(order[j]), 1.0 - w), (int(order[j + 1]), w)]


# --------------------------------------------------------------------------- #
# Perfil vertical
# --------------------------------------------------------------------------- #
def power_law(s10: float | None, s100: float | None, z: float) -> tuple[float, float]:
    """Velocidade na altura z (m) e o expoente alpha usado."""
    if s10 and s100:
        alpha = float(np.clip(math.log(s100 / s10) / math.log(10.0), *ALPHA_LIMITS))
        z_ref, s_ref = 100.0, s100
    else:
        alpha = ALPHA_NEUTRAL
        z_ref, s_ref = (100.0, s100) if s100 is not None else (10.0, s10)
    return s_ref * (max(z, 10.0) / z_ref) ** alpha, alpha


def angle_to_line_of_sight(direction_from_deg: float, camera_azimuth_deg: float) -> float:
    """Ângulo (0-90°) entre o vento e a linha de visada (azimutes a partir do norte)."""
    return math.degrees(math.asin(abs(math.sin(math.radians(direction_from_deg - camera_azimuth_deg)))))


# --------------------------------------------------------------------------- #
# Vento na fonte
# --------------------------------------------------------------------------- #
def era5_wind(path: Path, time: str | None = None, lat: float | None = None, lon: float | None = None,
              height: float = 100.0) -> dict:
    """Vento do ERA5 na posição/horário da fonte e na altura da pluma.

    time: ISO 8601 (opcional se o arquivo tem uma hora só); lat/lon: graus
    (padrão: centro da grade do arquivo); height: altura da pluma (m).
    """
    nc = _netcdf4()
    warnings: list[str] = []
    ds = open_era5(path)
    try:
        lats = np.asarray(ds.variables["latitude"][:], dtype=float)
        lons = np.asarray(ds.variables["longitude"][:], dtype=float)
        tname = "valid_time" if "valid_time" in ds.variables else "time"
        tv = ds.variables[tname]
        dates = nc.num2date(tv[:], tv.units, getattr(tv, "calendar", "standard"),
                            only_use_cftime_datetimes=False, only_use_python_datetimes=True)
        dates = [d.replace(tzinfo=timezone.utc) for d in np.atleast_1d(dates)]
        secs = np.array([d.timestamp() for d in dates])
        shape = (len(secs), len(lats), len(lons))

        def var(name):
            if name not in ds.variables:
                return None
            a = np.ma.filled(ds.variables[name][:].astype(np.float64), np.nan)
            # dimensões extras (ex.: expver nos arquivos antigos do CDS) → média ignorando NaN
            return np.nanmean(a.reshape(shape[0], -1, shape[1], shape[2]), axis=1)

        u10, v10, u100, v100, blh = (var(n) for n in ("u10", "v10", "u100", "v100", "blh"))
    finally:
        ds.close()
    if (u10 is None or v10 is None) and (u100 is None or v100 is None):
        raise ValueError("o arquivo ERA5 não tem u10/v10 nem u100/v100")

    if time is None:
        if len(secs) > 1:
            raise ValueError(f"o arquivo tem {len(secs)} horários ({dates[0]:%Y-%m-%d %H:%M} a "
                             f"{dates[-1]:%Y-%m-%d %H:%M} UTC): informe o horário da imagem")
        t = dates[0]
    else:
        t = parse_time(time)
        first, last = min(dates), max(dates)
        if len(dates) > 1 and not first <= t <= last:
            raise ValueError(f"horário {t:%Y-%m-%d %H:%M} UTC fora do arquivo ERA5 "
                             f"({first:%Y-%m-%d %H:%M} a {last:%Y-%m-%d %H:%M} UTC)")
        if len(dates) == 1 and abs((t - first).total_seconds()) > 3600:
            warnings.append(f"o arquivo só tem {first:%Y-%m-%d %H:%M} UTC, longe do horário da imagem")
    if lat is None or lon is None:
        lat, lon = float(lats.mean()), float(lons.mean())
        warnings.append(f"posição da fonte não informada: usando o centro da grade ERA5 ({lat:.3f}, {lon:.3f})")
    lon_q = lon % 360.0 if lons.min() >= 0 else lon  # arquivos com longitude 0-360

    wt = _weights(secs, t.timestamp(), "horário")
    wy = _weights(lats, lat, "latitude")
    wx = _weights(lons, lon_q, "longitude")

    def at(a):
        if a is None:
            return None
        return float(sum(ct * cy * cx * a[it, iy, ix] for it, ct in wt for iy, cy in wy for ix, cx in wx))

    def speed(u, v):
        return None if u is None or v is None else math.hypot(u, v)

    blh_v = at(blh)
    z_used = min(height, max(blh_v, 100.0)) if blh_v is not None else height
    if z_used < height:
        warnings.append(f"altura da pluma ({height:.0f} m) acima da camada limite (blh = {blh_v:.0f} m): "
                        f"vento extrapolado só até {z_used:.0f} m e suposto constante acima")
    if blh_v is None and height > 100:
        warnings.append("arquivo sem blh: não foi possível checar se a pluma está acima da camada limite")

    u10p, v10p, u100p, v100p = at(u10), at(v10), at(u100), at(v100)
    s10, s100 = speed(u10p, v10p), speed(u100p, v100p)
    s, alpha = power_law(s10, s100, z_used)
    if s10 is None or s100 is None:
        warnings.append("só um nível de vento no arquivo: perfil vertical com alpha = 1/7 (neutro)")
    u_dir, v_dir = (u100p, v100p) if s100 is not None else (u10p, v10p)
    direction_from = math.degrees(math.atan2(-u_dir, -v_dir)) % 360.0  # convenção meteorológica

    # incerteza simples: o mesmo cálculo em cada ponto de grade e hora vizinhos
    nodes = []
    for it, _ in wt:
        for iy, _ in wy:
            for ix, _ in wx:
                n10 = None if u10 is None or v10 is None else math.hypot(u10[it, iy, ix], v10[it, iy, ix])
                n100 = None if u100 is None or v100 is None else math.hypot(u100[it, iy, ix], v100[it, iy, ix])
                nodes.append(power_law(n10, n100, z_used)[0])

    return {
        "source": str(path),
        "time_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lat": lat, "lon": lon,
        "height_m": height,
        "height_used_m": z_used,
        "u10_m_s": s10, "u100_m_s": s100,
        "alpha": alpha,
        "speed_m_s": s,
        "speed_range_m_s": [min(nodes), max(nodes)],
        "direction_from_deg": direction_from,
        "blh_m": blh_v,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# CLI (conferência rápida do vento, sem rodar o pipeline)
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="Vento do ERA5 na altura da pluma (usado pelo emission.py --era5).")
    ap.add_argument("era5", type=Path, help="Arquivo .nc ou .zip do ERA5 (single levels).")
    ap.add_argument("--time", default=None, help="Horário da imagem, ISO 8601 (ex.: 2021-01-18T14:00Z).")
    ap.add_argument("--lat", type=float, default=None, help="Latitude da fonte (graus).")
    ap.add_argument("--lon", type=float, default=None, help="Longitude da fonte (graus, oeste negativo).")
    ap.add_argument("--height", type=float, default=100.0, help="Altura da pluma (m, padrão 100).")
    ap.add_argument("--camera-azimuth", type=float, default=None,
                    help="Direção para onde a câmera aponta (graus a partir do norte).")
    args = ap.parse_args()
    try:
        w = era5_wind(args.era5, args.time, args.lat, args.lon, args.height)
    except (RuntimeError, ValueError, OSError) as e:
        print(f"[erro] {e}", file=sys.stderr)
        return 1
    if args.camera_azimuth is not None:
        theta = angle_to_line_of_sight(w["direction_from_deg"], args.camera_azimuth)
        w["wind_angle_deg"] = theta
        w["u_apparent_m_s"] = w["speed_m_s"] * math.sin(math.radians(theta))
    print(json.dumps(w, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
