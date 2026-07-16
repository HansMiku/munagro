from pathlib import Path
import pandas as pd
import re
import unicodedata


# ======================
# UTIL: normalização tipo unidecode (sem depender de lib externa)
# ======================
def unidecode_like(s: str) -> str:
    s = "" if pd.isna(s) else str(s)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return s


def clean(s):
    """
    Usado SOMENTE para detectar a linha de cabeçalho (1..10).
    Normaliza strings e converte "2.0" -> "2".
    """
    s = unidecode_like(str(s)).strip().lower()
    if re.fullmatch(r"\d+\.0", s):
        s = s[:-2]
    return s


def norm_col(s):
    """Normaliza nomes de colunas: sem acento, minúsculo, espaços -> '_'."""
    s = unidecode_like(str(s)).strip().lower()
    s = re.sub(r"\s+", "_", s)
    return s


# ======================
# FUNÇÃO PRINCIPAL (IMPORTÁVEL)
# ======================
def carregar_df_validos(
    arquivo_nome: str = "Banco de dados pesquisa 23-24.xlsx",
    aba: str = "Planilha1",
    max_scan: int = 300,
    verbose: bool = False,
):
    """
    Lê a planilha (na MESMA pasta do .py), detecta a linha com 1..10,
    aplica cabeçalhos manuais, converte numéricos, filtra total_dir > 0
    e retorna:
      df_validos, criterios_13, criterios_10, col_id

    verbose=True -> imprime logs/diagnósticos.
    """

    # ======================
    # CONFIG (SÓ PASTA DO SCRIPT)
    # ======================
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    arquivo = (data_dir / arquivo_nome).resolve()

    if data_dir.resolve() not in arquivo.parents:
        raise ValueError(f"ARQUIVO fora da pasta do script: {arquivo}")
    if not arquivo.exists():
        raise FileNotFoundError(f"Excel não encontrado na pasta de dados: {arquivo}")

    if verbose:
        print(f"📌 Lendo Excel: {arquivo.name}")
        print(f"📌 Aba (sheet): {aba}")

    # ======================
    # LEITURA "ROBUSTA": pega a aba como matriz crua (sem header)
    # ======================
    raw = pd.read_excel(arquivo, sheet_name=aba, header=None, engine="openpyxl")
    vals = raw.fillna("").astype(str).values.tolist()

    # 1) detectar linha-cabeçalho: a que contém 1..10
    header_row_idx = None
    nums = {str(i) for i in range(1, 11)}

    scan_lim = min(len(vals), max_scan)
    for i, row in enumerate(vals[:scan_lim]):
        rset = {clean(x) for x in row if str(x).strip() != ""}
        if nums.issubset(rset):
            header_row_idx = i
            break

    if header_row_idx is None:
        if verbose:
            print(f"⚠️ Não achei a linha com 1..10 nas primeiras {scan_lim} linhas.")
            print("🔎 Amostra das primeiras 25 linhas (colunas 0..20):")
            for j in range(min(25, len(vals))):
                linha = vals[j][:21]
                if any(str(x).strip() for x in linha):
                    print(f"linha {j}: {linha}")
        raise AssertionError("Não encontrei a linha de cabeçalho com 1..10.")

    if verbose:
        print(f"✅ Cabeçalho 1..10 encontrado na linha: {header_row_idx}")

    # 2) cabeçalhos manuais (iguais ao Colab)
    headers = ["Prefeitura"] + [str(i) for i in range(1, 11)] + [
        "total dir", "proatividade", "capacitação", "javali", "total", "diretivas"
    ]

    # 3) dados começam na linha seguinte
    data_start = header_row_idx + 1
    rows = vals[data_start:]

    # garantir largura
    width = len(headers)
    rows = [
        row + [""] * (width - len(row)) if len(row) < width else row[:width]
        for row in rows
    ]

    df = pd.DataFrame(rows, columns=headers)

    # 4) normalizar nomes das colunas
    df = df.rename(columns={c: norm_col(c) for c in df.columns})

    # 5) identificar colunas
    col_id = "prefeitura"
    col_diretivas = [str(i) for i in range(1, 11)]
    col_bonus = ["proatividade", "capacitacao", "javali"]
    col_totaldir = "total_dir"

    # 6) converter numéricos (vírgula->ponto)
    num_cols = col_diretivas + col_bonus + [col_totaldir, "total", "diretivas"]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(
                df[c].astype(str).str.replace(",", ".", regex=False),
                errors="coerce"
            )

    # 7) filtro avaliados
    if col_totaldir not in df.columns:
        raise ValueError(f"Coluna '{col_totaldir}' não encontrada. Colunas: {list(df.columns)}")

    df_validos = df[df[col_totaldir] > 0].copy()

    # 8) listas de critérios
    criterios_13 = [c for c in col_diretivas + col_bonus if c in df_validos.columns]
    criterios_10 = [c for c in col_diretivas if c in df_validos.columns]

    if verbose:
        print(f"✅ Municípios avaliados (total_dir > 0): {len(df_validos)}")
        print(df_validos[[col_id, col_totaldir] + col_diretivas[:3]].head(10).to_string(index=False))
        print("Critérios para MCDA (com bônus):", criterios_13)
        print("Critérios para MCDA (somente diretivas):", criterios_10)

    return df_validos, criterios_13, criterios_10, col_id


# ======================
# TESTE RÁPIDO (SÓ RODA SE EXECUTAR ESTE ARQUIVO)
# ======================
if __name__ == "__main__":
    carregar_df_validos(verbose=True)
