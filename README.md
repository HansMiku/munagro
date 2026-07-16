# MunAgro

Scripts e resultados da análise multicritério dos municípios agropecuários.

## Estrutura

- `data/`: planilhas usadas como entrada e arquivos de referência.
- `scripts/`: etapas executáveis do pipeline.
- `outputs/`: resultados tabulares e gráficos produzidos pelas análises.

## Requisitos

- Python 3.10 ou superior.

Crie um ambiente virtual e instale as dependências:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Execução

Execute os comandos a partir da raiz do projeto, nesta ordem:

```powershell
python scripts/mcda.py
python scripts/ranking_grupo.py
python scripts/ranking_metodo.py
python scripts/metricas.py
python scripts/sankey.py
```

O pipeline lê as planilhas de `data/` e grava os resultados em `outputs/`.

## Etapas

1. `mcda.py`: calcula os escores e rankings MCDA com pesos oficiais e CRITIC.
2. `ranking_grupo.py`: consolida os rankings por grupo de municípios.
3. `ranking_metodo.py`: organiza os rankings por método e grupo.
4. `metricas.py`: calcula as métricas de comparação e estabilidade.
5. `sankey.py`: gera os diagramas Sankey dos rankings por grupo.

## Dados e resultados

As planilhas de entrada e os resultados existentes fazem parte deste repositório. Antes de distribuir novas versões, confirme que os dados podem ser publicados.
