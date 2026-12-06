# Trabalho-MODCOMP — Análise de plumas de fumaça por imagem

Projeto final de Modelagem Computacional (UNIFESP). A partir de uma foto ou vídeo
de uma pluma de fumaça, o pipeline segmenta a pluma com o **SAM 3** e estima
grandezas físicas: opacidade, difusividade turbulenta, escala da cena e taxa de
emissão.

## Pipeline

| Etapa | Script | O que faz | Saída (em `output/segmentation/<entrada>/`) |
|---|---|---|---|
| 1 | `segment.py` | Segmenta plumas (prompt de texto, SAM 3) e objetos de referência (carros, faixas, construções). Em vídeo, rastreia cada pluma com ID fixo. | `mask.png`, `overlay.png`, `result.json`, `references/` (vídeo: `masks/`, `overlay.mp4`) |
| 2 | `density.py` | Opacidade e profundidade óptica τ por Beer-Lambert, com o fundo reconstruído sob a pluma; equivalente Ringelmann. | `density/` |
| 3 | `scale.py` | Escala (m/px) na distância da pluma: calibra a câmera pelas faixas da rodovia (padrão DNIT) ou por objetos de tamanho conhecido. | `scale/` |
| 4 | `diffusion.py` | Coeficiente de difusão turbulenta K a partir do alargamento σ² ao longo do eixo da pluma (`K = U/2 · dσ²/ds`). | `diffusion/` |
| 5 | `emission.py` | Taxa de emissão Q (kg/s) por conservação de massa nas seções transversais (`Q = U · ∫τ dy / k_ext`). | `emission/` |

`diffusion.py` e `emission.py` leem `scale/scale.json` quando `--scale` não é dado.
Em vídeo, a velocidade do vento é medida por fluxo óptico; em imagem, informe `--wind`.

**Vento do ERA5 (opcional).** O `emission.py` aceita um arquivo do ERA5 (`--era5`, .nc ou o .zip
do Copernicus CDS) com o horário e a posição da fonte. O `wind.py` interpola o vento no local e
no horário e o leva à altura da pluma. Sem esses dados, tudo funciona como antes.

## Instalação

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

O modelo `facebook/sam3` é baixado do Hugging Face na primeira execução
(é preciso aceitar a licença e fazer `huggingface-cli login`). GPU é recomendada.

## Uso

```bash
python segment.py teste_1/pluma_1.jpeg            # ou um vídeo .mp4 / um diretório
python density.py output/segmentation/pluma_1
python scale.py output/segmentation/pluma_1
python diffusion.py output/segmentation/pluma_1 --wind 3
python emission.py output/segmentation/pluma_1 --wind 3 --smoke-type biomassa
```

Passar `output/segmentation` processa todas as entradas. Cada script tem
`--help` e um cabeçalho com o modelo físico, as hipóteses e exemplos.

## Limitações

- `emission.py` supõe fumaça escura/absorvente; vapor d'água ou fumaça branca invalida o resultado.
- A escala depende da geometria da cena (chão plano, câmera nivelada) ou de alturas supostas de construções; confira `scale/scale.json`.
- Resultados sem escala ou sem vento são relativos (em px).

## Arquivos de exemplo

- `teste_1/` — imagem de teste e resultados de cada etapa.
- `6534496-uhd_3840_2160_24fps.mp4` — vídeo de teste; resultados em `output/segmentation/`.
