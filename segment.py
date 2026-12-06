#!/usr/bin/env python3
"""
segment.py — Segmentação de plumas (fumaça) com o SAM 3 (Segment Anything Model 3).

O SAM 3 aceita prompts de texto ("promptable concept segmentation"): dado um
conceito como "smoke plume", ele devolve uma máscara para cada instância
encontrada. Este script é a primeira etapa do pipeline de análise de plumas:
recebe imagens e/ou vídeos e produz máscaras binárias + metadados para as
etapas seguintes.

Imagens usam o Sam3Model (detecção quadro a quadro). Vídeos usam o
Sam3VideoModel, que detecta as plumas e as rastreia ao longo do tempo: cada
pluma mantém o mesmo ID em todos os quadros. O vídeo é lido em streaming
(um quadro por vez), então o uso de memória não cresce com a duração.

Saídas de imagem (em --output/<nome>/):
    mask.png         máscara binária com a união de todas as plumas (0/255)
    overlay.png      imagem original com as plumas destacadas
    instances/       máscaras individuais por instância (se --save-instances)
    result.json      scores, bounding boxes, área (px e %) de cada instância

Referências de escala (padrão; desligue com --no-references): o SAM 3 também
procura objetos de tamanho conhecido (carros, caminhões, ônibus, pessoas),
marcas viárias (faixas) e construções (prédios, chaminés). O scale.py usa isso
para estimar a escala (m/px) na distância da pluma.
    references/references.json   referências detectadas (tipo, classe, score, caixa, altura)
    references/masks.npz         máscara de cada referência (chave = id)
    references/references.png    referências destacadas sobre a imagem
Em vídeo, os objetos são procurados em --ref-samples quadros espaçados.

Saídas de vídeo (em --output/<nome>/):
    overlay.mp4      vídeo com as plumas destacadas (cor fixa por ID)
    masks/           máscara binária (união) de cada quadro: 000000.png, ...
    instances/       máscaras por ID e quadro: <id>/000000.png (se --save-instances)
    result.json      por quadro: tempo, área total e, por pluma, id/score/box/área

Exemplos:
    python segment.py imagens/pluma01.jpg
    python segment.py imagens/ --prompt "smoke plume" --prompt "smoke" -o saida/
    python segment.py video.mp4 --dtype float16
    python segment.py video.mp4 --stride 3 --max-frames 200

Requisitos: torch, torchvision, transformers (>= 5, com SAM 3), pillow, numpy,
av (PyAV, para vídeos). O checkpoint "facebook/sam3" é restrito no Hugging
Face: aceite os termos na página do modelo e faça login com `hf auth login`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MODEL_ID = "facebook/sam3"
DEFAULT_PROMPTS = ["smoke plume"]
# Referências de escala procuradas pelo SAM 3 (ver scale.py), por tipo:
#   object     objetos de tamanho conhecido apoiados no chão
#   lane       marcas viárias (faixas tracejadas/contínuas: horizonte, altura da câmera e focal)
#   structure  construções (a que encosta na base da pluma dá a escala na distância dela)
REFERENCE_PROMPTS = ["car", "truck", "bus", "person"]
LANE_PROMPTS = ["road marking"]
# Lado máximo (px) em que as máscaras de imagem são pós-processadas (limita a memória da GPU).
POSTPROCESS_MAX_SIDE = 1920
# Quadros de histórico mantidos na sessão de vídeo (o rastreador usa no máximo 16).
TRACK_MEMORY_FRAMES = 32
STRUCTURE_PROMPTS = ["building", "chimney", "cooling tower"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv"}

# Cores RGB usadas no overlay (uma por instância/ID, em ciclo).
PALETTE = np.array(
    [
        [255, 64, 64],
        [64, 160, 255],
        [255, 200, 0],
        [80, 220, 120],
        [200, 90, 255],
        [255, 130, 40],
    ],
    dtype=np.uint8,
)


# --------------------------------------------------------------------------- #
# Estruturas de resultado
# --------------------------------------------------------------------------- #
@dataclass
class PlumeInstance:
    prompt: str
    score: float
    box: list[float]  # [x_min, y_min, x_max, y_max] em pixels
    mask: np.ndarray = field(repr=False)  # bool, shape (H, W)
    obj_id: int | None = None  # ID de rastreamento (só em vídeo)

    @property
    def area(self) -> int:
        return int(self.mask.sum())


def union_mask(instances: list[PlumeInstance], height: int, width: int) -> np.ndarray:
    """Máscara booleana (H, W) com a união de todas as instâncias."""
    mask = np.zeros((height, width), dtype=bool)
    for inst in instances:
        mask |= inst.mask
    return mask


def instances_to_dict(instances: list[PlumeInstance], total_px: int) -> list[dict]:
    out = []
    for i, inst in enumerate(instances):
        d = {"id": inst.obj_id if inst.obj_id is not None else i}
        d.update(
            {
                "prompt": inst.prompt,
                "score": round(inst.score, 4),
                "box_xyxy": [round(v, 1) for v in inst.box],
                "area_px": inst.area,
                "area_pct": 100.0 * inst.area / total_px,
            }
        )
        out.append(d)
    return out


@dataclass
class SegmentationResult:
    image_path: Path
    width: int
    height: int
    instances: list[PlumeInstance]

    @property
    def union_mask(self) -> np.ndarray:
        return union_mask(self.instances, self.height, self.width)

    def to_dict(self) -> dict:
        total = self.width * self.height
        union_area = int(self.union_mask.sum())
        return {
            "image": str(self.image_path),
            "width": self.width,
            "height": self.height,
            "num_instances": len(self.instances),
            "plume_area_px": union_area,
            "plume_area_pct": 100.0 * union_area / total,
            "instances": instances_to_dict(self.instances, total),
        }


# --------------------------------------------------------------------------- #
# Segmentador de imagens
# --------------------------------------------------------------------------- #
class PlumeSegmenter:
    """Encapsula o SAM 3 para segmentar plumas a partir de prompts de texto."""

    def __init__(
        self,
        model_id: str = MODEL_ID,
        device: str | None = None,
        dtype: str = "auto",
    ) -> None:
        from transformers import Sam3Model, Sam3Processor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = _resolve_dtype(dtype, self.device)

        self.processor = Sam3Processor.from_pretrained(model_id)
        self.model = (
            Sam3Model.from_pretrained(model_id, dtype=self.dtype)
            .to(self.device)
            .eval()
        )

    @torch.inference_mode()
    def segment(
        self,
        image: Image.Image,
        prompts: list[str] = DEFAULT_PROMPTS,
        threshold: float = 0.5,
        mask_threshold: float = 0.5,
        min_area: int = 0,
        nms_iou: float = 0.7,
    ) -> list[PlumeInstance]:
        """Segmenta as plumas de uma imagem PIL (RGB).

        Args:
            prompts: conceitos em inglês descrevendo o alvo ("smoke plume", ...).
            threshold: score mínimo de confiança para manter uma instância.
            mask_threshold: limiar aplicado aos logits da máscara.
            min_area: descarta instâncias com menos pixels que isso.
            nms_iou: ao usar vários prompts, instâncias com IoU de máscara acima
                desse valor são consideradas duplicadas (mantém a de maior score).
        """
        image = image.convert("RGB")
        instances: list[PlumeInstance] = []

        for prompt in prompts:
            inputs = self.processor(images=image, text=prompt, return_tensors="pt")
            inputs = inputs.to(self.device)
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)

            outputs = self.model(**inputs)
            # O pós-processamento amplia as máscaras de todas as instâncias de uma vez
            # (em int64); em 4K isso passa de 1 GB. Faz-se num tamanho reduzido e só as
            # máscaras aprovadas são ampliadas, na CPU.
            h, w = image.height, image.width
            s_post = min(1.0, POSTPROCESS_MAX_SIDE / max(h, w))
            ph, pw = round(h * s_post), round(w * s_post)
            result = self.processor.post_process_instance_segmentation(
                outputs,
                threshold=threshold,
                mask_threshold=mask_threshold,
                target_sizes=[[ph, pw]],
            )[0]

            masks = result["masks"].bool().cpu().numpy()
            scores = result["scores"].float().cpu().numpy()
            boxes = result["boxes"].float().cpu().numpy() / s_post
            del result, outputs

            for m, s, b in zip(masks, scores, boxes):
                if m.sum() * (1 / s_post) ** 2 < max(min_area, 1):
                    continue
                if s_post < 1.0:
                    m = np.asarray(Image.fromarray(m).resize((w, h), Image.NEAREST))
                instances.append(
                    PlumeInstance(prompt=prompt, score=float(s), box=b.tolist(), mask=m)
                )

        instances.sort(key=lambda x: x.score, reverse=True)
        if len(prompts) > 1:
            instances = _mask_nms(instances, nms_iou)
        return instances


# --------------------------------------------------------------------------- #
# Segmentador de vídeos
# --------------------------------------------------------------------------- #
class VideoPlumeSegmenter:
    """SAM 3 em vídeo: detecta plumas por texto e as rastreia entre quadros."""

    def __init__(
        self,
        model_id: str = MODEL_ID,
        device: str | None = None,
        dtype: str = "auto",
        threshold: float = 0.5,
    ) -> None:
        from transformers import Sam3VideoModel, Sam3VideoProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = _resolve_dtype(dtype, self.device)

        self.processor = Sam3VideoProcessor.from_pretrained(model_id)
        self.model = (
            Sam3VideoModel.from_pretrained(
                model_id, dtype=self.dtype, score_threshold_detection=threshold
            )
            .to(self.device)
            .eval()
        )

    def new_session(self, prompts: list[str]):
        """Cria uma sessão de rastreamento em streaming (quadros guardados na CPU)."""
        session = self.processor.init_video_session(
            inference_device=self.device,
            processing_device="cpu",
            video_storage_device="cpu",
            dtype=self.dtype,
        )
        self.processor.add_text_prompt(inference_session=session, text=prompts)
        return session

    @torch.inference_mode()
    def segment_frame(
        self,
        session,
        frame: Image.Image,
        frame_idx: int,
        min_area: int = 0,
    ) -> list[PlumeInstance]:
        """Processa o próximo quadro do vídeo e devolve as plumas rastreadas nele."""
        inputs = self.processor(images=frame, return_tensors="pt")
        outputs = self.model(
            inference_session=session,
            frame=inputs.pixel_values[0],
            frame_idx=frame_idx,
        )
        result = self.processor.postprocess_outputs(
            session, outputs, original_sizes=inputs.original_sizes
        )

        # Em streaming só o quadro atual é necessário; descarta os anteriores para
        # a memória não crescer com a duração do vídeo.
        for k in [k for k in session.processed_frames if k < frame_idx]:
            del session.processed_frames[k]
        # A sessão guarda máscaras e features de todos os quadros (na GPU), mas o
        # rastreador só consulta os últimos num_maskmem (7) quadros e
        # max_object_pointers_in_encoder (16) ponteiros. Sem podar, a memória cresce
        # até estourar (~120 quadros numa GPU de 4 GB).
        for out in session.output_dict_per_obj.values():
            old = out["non_cond_frame_outputs"]
            for k in [k for k in old if k < frame_idx - TRACK_MEMORY_FRAMES]:
                del old[k]

        obj_to_prompt = {
            obj_id: prompt
            for prompt, ids in result["prompt_to_obj_ids"].items()
            for obj_id in ids
        }
        instances = []
        for obj_id, s, b, m in zip(
            result["object_ids"].tolist(),
            result["scores"].float().cpu().numpy(),
            result["boxes"].float().cpu().numpy(),
            result["masks"].cpu().numpy(),
        ):
            if m.sum() < max(min_area, 1):
                continue
            instances.append(
                PlumeInstance(
                    prompt=obj_to_prompt.get(obj_id, ""),
                    score=float(s),
                    box=b.tolist(),
                    mask=m,
                    obj_id=int(obj_id),
                )
            )
        instances.sort(key=lambda x: x.obj_id)
        return instances


# --------------------------------------------------------------------------- #
# Utilitários
# --------------------------------------------------------------------------- #
def _resolve_dtype(name: str, device: str) -> torch.dtype:
    if name == "auto":
        if device.startswith("cuda"):
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[name]


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def _mask_nms(instances: list[PlumeInstance], iou_thr: float) -> list[PlumeInstance]:
    """Remove instâncias duplicadas (vindas de prompts diferentes). Entrada ordenada por score."""
    kept: list[PlumeInstance] = []
    for inst in instances:
        if all(_mask_iou(inst.mask, k.mask) <= iou_thr for k in kept):
            kept.append(inst)
    return kept


def make_overlay(image: Image.Image, instances: list[PlumeInstance], alpha: float = 0.5) -> Image.Image:
    """Desenha as máscaras coloridas e semitransparentes sobre a imagem.

    Em vídeo a cor vem do ID de rastreamento, então cada pluma mantém a mesma
    cor em todos os quadros.
    """
    from PIL import ImageDraw

    def color_of(i: int, inst: PlumeInstance) -> np.ndarray:
        key = inst.obj_id if inst.obj_id is not None else i
        return PALETTE[key % len(PALETTE)]

    base = np.asarray(image.convert("RGB")).astype(np.float32)
    for i, inst in enumerate(instances):
        color = color_of(i, inst).astype(np.float32)
        base[inst.mask] = (1 - alpha) * base[inst.mask] + alpha * color
    out = Image.fromarray(base.clip(0, 255).astype(np.uint8))

    draw = ImageDraw.Draw(out)
    for i, inst in enumerate(instances):
        color = tuple(int(c) for c in color_of(i, inst))
        label_id = inst.obj_id if inst.obj_id is not None else i
        draw.rectangle(inst.box, outline=color, width=2)
        x0 = inst.box[0]
        # Rótulo acima da caixa; se não couber (caixa no topo), vai para dentro dela.
        y0 = inst.box[1] - 12 if inst.box[1] >= 12 else inst.box[1] + 2
        draw.text((x0 + 2, y0), f"#{label_id} {inst.score:.2f}", fill=color)
    return out


def reference_records(instances: list[PlumeInstance], width: int, height: int,
                      kinds: list[str] | None = None) -> list[dict]:
    """Geometria de cada objeto de referência a partir da máscara.

    top/bottom são a primeira e a última linha da máscara (o pé do objeto no
    chão); objetos que tocam a borda da imagem estão cortados e são marcados.
    """
    out = []
    for i, inst in enumerate(instances):
        rows = np.flatnonzero(inst.mask.any(axis=1))
        cols = np.flatnonzero(inst.mask.any(axis=0))
        top, bottom, left, right = int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])
        out.append({
            "id": i,
            "kind": kinds[i] if kinds else "object",
            "prompt": inst.prompt,
            "score": round(inst.score, 4),
            "box_xyxy": [left, top, right, bottom],
            "height_px": bottom - top + 1,
            "width_px": right - left + 1,
            "foot_xy": [round((left + right) / 2, 1), bottom],
            "area_px": inst.area,
            "touches_border": bool(top == 0 or left == 0 or bottom == height - 1 or right == width - 1),
        })
    return out


def detect_references(segmenter: "PlumeSegmenter", image: Image.Image, args) -> tuple[list, list[str]]:
    """Roda o SAM 3 para cada grupo de referências. Devolve (instâncias, tipos)."""
    instances, kinds = [], []
    groups = [("object", args.ref_prompts, 50), ("lane", args.lane_prompts, 30),
              ("structure", args.structure_prompts, 50)]
    for kind, prompts, min_area in groups:
        if not prompts:
            continue
        thr = args.lane_threshold if kind == "lane" else args.ref_threshold
        found = segmenter.segment(image, prompts=prompts, threshold=thr,
                                  mask_threshold=args.mask_threshold, min_area=min_area,
                                  nms_iou=args.nms_iou)
        instances += found
        kinds += [kind] * len(found)
    return instances, kinds


def save_references(image: Image.Image, instances: list[PlumeInstance], kinds: list[str],
                    out_dir: Path, extra: dict | None = None) -> list[dict]:
    """Grava references/references.json, masks.npz e references.png."""
    ref_dir = out_dir / "references"
    ref_dir.mkdir(parents=True, exist_ok=True)
    records = reference_records(instances, image.width, image.height, kinds)
    make_overlay(image, instances).save(ref_dir / "references.png")
    np.savez_compressed(ref_dir / "masks.npz", **{str(i): inst.mask for i, inst in enumerate(instances)})
    with open(ref_dir / "references.json", "w", encoding="utf-8") as f:
        json.dump({"width": image.width, "height": image.height, **(extra or {}), "objects": records},
                  f, indent=2, ensure_ascii=False)
    return records


def output_dir_for(path: Path, all_inputs: list[Path], root: Path) -> Path:
    """<root>/<nome>; se uma entrada anterior tem o mesmo nome base (pluma.jpeg e
    pluma.mp4) ou a pasta já pertence a outro arquivo, usa <nome>_<extensão>."""
    plain = root / path.stem
    alt = root / f"{path.stem}_{path.suffix.lstrip('.').lower()}"
    earlier = all_inputs[: all_inputs.index(path)] if path in all_inputs else []
    if any(p.stem == path.stem for p in earlier):  # a primeira (imagens vêm antes) fica com <nome>
        return alt
    for f in (plain / "result.json", plain / "references" / "references.json"):
        if f.exists():
            owner = json.loads(f.read_text(encoding="utf-8"))
            src = owner.get("image") or owner.get("video")
            if src and Path(src).resolve() != path.resolve():
                return alt
            break
    return plain


def collect_inputs(paths: list[Path]) -> tuple[list[Path], list[Path]]:
    """Separa as entradas em (imagens, vídeos). Diretórios são varridos (sem recursão)."""
    images: list[Path] = []
    videos: list[Path] = []

    def add(f: Path, explicit: bool) -> None:
        ext = f.suffix.lower()
        if ext in IMAGE_EXTS:
            images.append(f)
        elif ext in VIDEO_EXTS:
            videos.append(f)
        elif explicit:
            print(f"[aviso] extensão não reconhecida, ignorando: {f}", file=sys.stderr)

    for p in paths:
        if p.is_dir():
            for f in sorted(p.iterdir()):
                if f.is_file():
                    add(f, explicit=False)
        elif p.is_file():
            add(p, explicit=True)
        else:
            print(f"[aviso] caminho não encontrado: {p}", file=sys.stderr)
    return images, videos


def save_result(
    result: SegmentationResult,
    image: Image.Image,
    out_dir: Path,
    save_instances: bool,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result.union_mask.astype(np.uint8) * 255).save(out_dir / "mask.png")
    make_overlay(image, result.instances).save(out_dir / "overlay.png")

    if save_instances:
        inst_dir = out_dir / "instances"
        inst_dir.mkdir(exist_ok=True)
        for i, inst in enumerate(result.instances):
            Image.fromarray(inst.mask.astype(np.uint8) * 255).save(inst_dir / f"{i:02d}.png")

    with open(out_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)


def process_video(
    segmenter: VideoPlumeSegmenter,
    path: Path,
    out_dir: Path,
    prompts: list[str],
    stride: int = 1,
    max_frames: int | None = None,
    min_area: int = 0,
    save_instances: bool = False,
) -> dict:
    """Segmenta e rastreia as plumas de um vídeo, salvando overlay, máscaras e JSON."""
    import av

    out_dir.mkdir(parents=True, exist_ok=True)
    mask_dir = out_dir / "masks"
    mask_dir.mkdir(exist_ok=True)

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        src_fps = float(stream.average_rate or stream.guessed_rate or 30)
        total_src = stream.frames or None
        out_fps = src_fps / stride
        expected = (total_src + stride - 1) // stride if total_src else None
        if max_frames and expected:
            expected = min(expected, max_frames)

        session = segmenter.new_session(prompts)
        frames_info: list[dict] = []
        obj_stats: dict[int, dict] = {}
        writer = None
        width = height = 0
        n = 0

        for src_idx, frame in enumerate(container.decode(stream)):
            if src_idx % stride:
                continue
            if max_frames and n >= max_frames:
                break

            image = frame.to_image().convert("RGB")
            if writer is None:
                width, height = image.size
                writer = _VideoWriter(out_dir / "overlay.mp4", width, height, out_fps)

            instances = segmenter.segment_frame(session, image, n, min_area=min_area)

            union = union_mask(instances, height, width)
            Image.fromarray(union.astype(np.uint8) * 255).save(mask_dir / f"{n:06d}.png")
            if save_instances:
                for inst in instances:
                    d = out_dir / "instances" / f"{inst.obj_id:03d}"
                    d.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(inst.mask.astype(np.uint8) * 255).save(d / f"{n:06d}.png")
            writer.write(make_overlay(image, instances))

            total = width * height
            t = float(frame.time) if frame.time is not None else src_idx / src_fps
            area = int(union.sum())
            frames_info.append(
                {
                    "frame": n,
                    "source_frame": src_idx,
                    "time_s": round(t, 4),
                    "num_instances": len(instances),
                    "plume_area_px": area,
                    "plume_area_pct": 100.0 * area / total,
                    "instances": instances_to_dict(instances, total),
                }
            )
            for inst in instances:
                s = obj_stats.setdefault(
                    inst.obj_id,
                    {"id": inst.obj_id, "prompt": inst.prompt, "first_frame": n, "num_frames": 0,
                     "max_area_pct": 0.0, "_score_sum": 0.0},
                )
                s["last_frame"] = n
                s["num_frames"] += 1
                s["_score_sum"] += inst.score
                s["max_area_pct"] = max(s["max_area_pct"], 100.0 * inst.area / total)

            n += 1
            progress = f"{n}/{expected}" if expected else f"{n}"
            print(f"\r    quadro {progress} | {len(instances)} pluma(s) | {100.0 * area / total:5.2f}%",
                  end="", flush=True)

        print()
        if writer is not None:
            writer.close()

    if n == 0:
        raise RuntimeError("nenhum quadro decodificado")

    tracks = []
    for s in sorted(obj_stats.values(), key=lambda x: x["id"]):
        s["mean_score"] = round(s.pop("_score_sum") / s["num_frames"], 4)
        tracks.append(s)

    areas = [f["plume_area_pct"] for f in frames_info]
    result = {
        "video": str(path),
        "width": width,
        "height": height,
        "source_fps": src_fps,
        "stride": stride,
        "output_fps": out_fps,
        "num_frames": n,
        "prompts": prompts,
        "num_tracks": len(tracks),
        "frames_with_plume": sum(1 for f in frames_info if f["num_instances"] > 0),
        "plume_area_pct_mean": float(np.mean(areas)),
        "plume_area_pct_max": float(np.max(areas)),
        "tracks": tracks,
        "frames": frames_info,
    }
    with open(out_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return result


class _VideoWriter:
    """Grava quadros PIL em MP4 (H.264, com fallback para MPEG-4)."""

    def __init__(self, path: Path, width: int, height: int, fps: float) -> None:
        import av
        from fractions import Fraction

        self.av = av
        self.container = av.open(str(path), mode="w")
        rate = Fraction(fps).limit_denominator(1000)
        try:
            self.stream = self.container.add_stream("libx264", rate=rate)
            self.stream.options = {"crf": "20", "preset": "medium"}
        except Exception:
            self.stream = self.container.add_stream("mpeg4", rate=rate)
            self.stream.bit_rate = 8_000_000
        # yuv420p exige dimensões pares.
        self.stream.width = width - width % 2
        self.stream.height = height - height % 2
        self.stream.pix_fmt = "yuv420p"

    def write(self, image: Image.Image) -> None:
        w, h = self.stream.width, self.stream.height
        if image.size != (w, h):
            image = image.crop((0, 0, w, h))
        frame = self.av.VideoFrame.from_image(image)
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def close(self) -> None:
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


def _free_gpu() -> None:
    """Libera a memória da GPU depois que o chamador apagou o modelo (del)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Segmentação de plumas de fumaça com SAM 3 (imagens e vídeos).")
    ap.add_argument("inputs", nargs="+", type=Path, help="Imagens, vídeos ou diretórios.")
    ap.add_argument("-o", "--output", type=Path, default=Path("output/segmentation"),
                    help="Diretório de saída (padrão: output/segmentation).")
    ap.add_argument("-p", "--prompt", action="append", dest="prompts",
                    help='Prompt de texto (pode repetir). Padrão: "smoke plume".')
    ap.add_argument("--threshold", type=float, default=0.5, help="Score mínimo por instância.")
    ap.add_argument("--mask-threshold", type=float, default=0.5,
                    help="Limiar dos logits da máscara (só imagens).")
    ap.add_argument("--min-area", type=int, default=0, help="Área mínima (px) por instância.")
    ap.add_argument("--nms-iou", type=float, default=0.7,
                    help="IoU para remover duplicatas entre prompts (só imagens).")
    ap.add_argument("--save-instances", action="store_true", help="Salva máscaras individuais.")
    rg = ap.add_argument_group("objetos de referência (escala)")
    rg.add_argument("--no-references", action="store_true",
                    help="Não procura objetos de referência.")
    rg.add_argument("--ref-prompt", action="append", dest="ref_prompts",
                    help=f"Objeto de referência (pode repetir). Padrão: {', '.join(REFERENCE_PROMPTS)}.")
    rg.add_argument("--references-only", action="store_true",
                    help="Só procura as referências (não segmenta a pluma de novo).")
    rg.add_argument("--no-lanes", action="store_true", help="Não procura marcas viárias.")
    rg.add_argument("--no-structures", action="store_true", help="Não procura construções.")
    rg.add_argument("--ref-threshold", type=float, default=0.5, help="Score mínimo das referências.")
    rg.add_argument("--lane-threshold", type=float, default=0.4,
                    help="Score mínimo das marcas viárias (tracejados distantes têm score menor).")
    rg.add_argument("--ref-samples", type=int, default=5,
                    help="Quadros do vídeo (espaçados) onde os objetos são procurados.")
    vg = ap.add_argument_group("vídeo")
    vg.add_argument("--stride", type=int, default=1,
                    help="Processa 1 a cada N quadros (padrão: 1 = todos).")
    vg.add_argument("--max-frames", type=int, default=None,
                    help="Número máximo de quadros processados por vídeo.")
    ap.add_argument("--model", default=MODEL_ID, help=f"Checkpoint HF (padrão: {MODEL_ID}).")
    ap.add_argument("--device", default=None, help="cuda, cuda:0, cpu... (padrão: automático).")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    args = ap.parse_args()
    if args.stride < 1:
        ap.error("--stride deve ser >= 1")
    return args


def run_images(args, images: list[Path], prompts: list[str]) -> list[dict]:
    print(f"Carregando {args.model} (imagens)...")
    segmenter = PlumeSegmenter(args.model, device=args.device, dtype=args.dtype)
    print(f"Dispositivo: {segmenter.device} | dtype: {segmenter.dtype} | prompts: {prompts}")

    summary = []
    for idx, path in enumerate(images, 1):
        image = Image.open(path).convert("RGB")
        instances = segmenter.segment(
            image,
            prompts=prompts,
            threshold=args.threshold,
            mask_threshold=args.mask_threshold,
            min_area=args.min_area,
            nms_iou=args.nms_iou,
        )
        result = SegmentationResult(path, image.width, image.height, instances)
        save_result(result, image, output_dir_for(path, args.all_inputs, args.output), args.save_instances)

        info = result.to_dict()
        summary.append({"type": "image", **{k: v for k, v in info.items() if k != "instances"}})
        msg = (f"[img {idx}/{len(images)}] {path.name}: {info['num_instances']} pluma(s), "
               f"{info['plume_area_pct']:.2f}% da imagem")
        if args.references:
            refs, kinds = detect_references(segmenter, image, args)
            save_references(image, refs, kinds, output_dir_for(path, args.all_inputs, args.output), {"image": str(path)})
            msg += (f" | referências: {kinds.count('object')} objeto(s), {kinds.count('lane')} "
                    f"marca(s) viária(s), {kinds.count('structure')} construção(ões)")
        print(msg)

    del segmenter
    _free_gpu()
    return summary


def run_videos(args, videos: list[Path], prompts: list[str]) -> list[dict]:
    print(f"Carregando {args.model} (vídeo)...")
    segmenter = VideoPlumeSegmenter(args.model, device=args.device, dtype=args.dtype,
                                    threshold=args.threshold)
    print(f"Dispositivo: {segmenter.device} | dtype: {segmenter.dtype} | prompts: {prompts}")

    summary = []
    for idx, path in enumerate(videos, 1):
        print(f"[vid {idx}/{len(videos)}] {path.name}")
        try:
            info = process_video(
                segmenter, path, output_dir_for(path, args.all_inputs, args.output), prompts,
                stride=args.stride, max_frames=args.max_frames,
                min_area=args.min_area, save_instances=args.save_instances,
            )
        except Exception as e:  # um vídeo ruim não derruba o lote
            print(f"\n    [erro] {path.name}: {e}", file=sys.stderr)
            continue
        summary.append({"type": "video", **{k: v for k, v in info.items()
                                            if k not in ("frames", "tracks")}})
        print(f"    {info['num_tracks']} pluma(s) rastreada(s) | presente em "
              f"{info['frames_with_plume']}/{info['num_frames']} quadros | "
              f"área média {info['plume_area_pct_mean']:.2f}%, máx {info['plume_area_pct_max']:.2f}%")

    del segmenter
    _free_gpu()
    return summary


def run_video_references(args, videos: list[Path]) -> None:
    """Procura objetos de referência em quadros espaçados de cada vídeo (modelo de imagem)."""
    import av

    print(f"Carregando {args.model} (objetos de referência em vídeo)...")
    segmenter = PlumeSegmenter(args.model, device=args.device, dtype=args.dtype)
    for path in videos:
        with av.open(str(path)) as c:
            st = c.streams.video[0]
            total = st.frames or 0
            # Só quadros que a segmentação de vídeo processou (múltiplos do stride).
            usable = range(0, total, args.stride) if total else range(0, 10 ** 9, args.stride)
            if args.max_frames:
                usable = usable[: args.max_frames]
            n = max(1, args.ref_samples)
            picks = set(usable[int(round(k * (len(usable) - 1) / max(n - 1, 1)))] for k in range(n)) \
                if total else set(usable[:n])
            frames, masks = [], {}
            for i, fr in enumerate(c.decode(st)):
                if i > max(picks):
                    break
                if i not in picks:
                    continue
                image = fr.to_image().convert("RGB")
                refs, kinds = detect_references(segmenter, image, args)
                frames.append({"source_frame": i, "frame": i // args.stride,
                               "objects": reference_records(refs, image.width, image.height, kinds)})
                masks.update({f"{i}_{k}": inst.mask for k, inst in enumerate(refs)})
                last = (image, refs)
        out_dir = output_dir_for(path, args.all_inputs, args.output)
        ref_dir = out_dir / "references"
        ref_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ref_dir / "masks.npz", **masks)  # chave: <quadro>_<id>
        if frames:
            make_overlay(*last).save(ref_dir / "references.png")
            w, h = last[0].size
        else:
            w = h = None
        with open(ref_dir / "references.json", "w", encoding="utf-8") as f:
            json.dump({"video": str(path), "width": w, "height": h, "stride": args.stride,
                       "frames": frames}, f, indent=2, ensure_ascii=False)
        print(f"    {path.name}: {sum(len(fr['objects']) for fr in frames)} objeto(s) "
              f"em {len(frames)} quadro(s)")
    del segmenter
    _free_gpu()


def main() -> int:
    args = parse_args()
    prompts = args.prompts or DEFAULT_PROMPTS
    args.references = not args.no_references
    args.ref_prompts = args.ref_prompts or REFERENCE_PROMPTS
    args.lane_prompts = [] if args.no_lanes else LANE_PROMPTS
    args.structure_prompts = [] if args.no_structures else STRUCTURE_PROMPTS

    images, videos = collect_inputs(args.inputs)
    args.all_inputs = images + videos
    if not images and not videos:
        print("Nenhuma imagem ou vídeo encontrado.", file=sys.stderr)
        return 1

    # Os modelos são carregados um de cada vez para caber em GPUs pequenas.
    if args.references_only:
        if not args.references:
            print("--references-only com --no-references não faz nada.", file=sys.stderr)
            return 1
        if images:
            seg = PlumeSegmenter(args.model, device=args.device, dtype=args.dtype)
            for path in images:
                image = Image.open(path).convert("RGB")
                refs, kinds = detect_references(seg, image, args)
                save_references(image, refs, kinds, output_dir_for(path, args.all_inputs, args.output),
                                {"image": str(path)})
                print(f"{path.name}: {len(refs)} referência(s)")
            del seg
            _free_gpu()
        if videos:
            run_video_references(args, videos)
        return 0

    summary = []
    if images:
        summary += run_images(args, images, prompts)
    if videos:
        summary += run_videos(args, videos, prompts)
        if args.references:
            run_video_references(args, videos)

    args.output.mkdir(parents=True, exist_ok=True)
    with open(args.output / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Resultados salvos em {args.output}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
