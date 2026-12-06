# AGENTS.md

Guia para agentes de código neste repositório. Veja o `README.md` para a visão geral.

## Estrutura

- Scripts independentes na raiz, um por etapa: `segment.py` → `density.py` → `scale.py` → `diffusion.py` → `emission.py`.
- Cada script tem um docstring no topo com o modelo físico, as hipóteses, as saídas e exemplos. Mantenha-o atualizado ao mudar o comportamento.
- Saídas ficam em `output/segmentation/<entrada>/`; cada analisador grava na sua própria subpasta (`density/`, `scale/`, ...).
- `wind.py` é um módulo auxiliar, não uma etapa: lê o vento do ERA5 para o `emission.py --era5`. Dados georreferenciados (ERA5, posição, horário, azimute da câmera) são sempre **opcionais**: sem eles o pipeline deve rodar como antes, e o pacote `netCDF4` só é importado quando `--era5` é usado.

## Regras

- `segment.py` é a única etapa que roda o SAM 3. Novas análises devem ser **scripts separados** que leem `mask.png` / `masks/` e `result.json` do segment.py — não altere o `segment.py` para adicionar análises.
- Os scripts compartilham código importando uns dos outros (ex.: `diffusion.py` usa o τ do `density.py`). Antes de mudar uma função, procure quem a importa.
- Documentação, mensagens e comentários em português.
- Dependências em `requirements.txt`; não adicione nenhuma sem necessidade.
- Não versionar `sam3.pt`, `.venv/` nem `__pycache__/` (ver `.gitignore`).

## Executar

```bash
source .venv/bin/activate
python segment.py teste_1/pluma_1.jpeg
python density.py output/segmentation/pluma_1
python <script>.py --help
```

O SAM 3 precisa de GPU para rodar em tempo razoável e de login no Hugging Face (`facebook/sam3`).
Não há testes automatizados; valide rodando o pipeline na imagem de `teste_1/` e conferindo os PNG/JSON gerados.
