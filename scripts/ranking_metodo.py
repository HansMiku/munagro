from pathlib import Path
import pandas as pd
import numpy as np
import unicodedata

from leitura import carregar_df_validos  # seu módulo


# ======================
# CONFIG (tudo na pasta do script)
# ======================
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 1) Ranking consolidado (saída do pipeline MCDA)
ARQ_RANKING = (PROJECT_ROOT / "outputs" / "mcda_oficial_critic.xlsx").resolve()
ABA_RANKING = "scores_ranks"

# 2) Arquivo com os grupos (abas grupo_1, grupo_2, grupo_3 com coluna mun_nome)
ARQ_GRUPOS = (PROJECT_ROOT / "data" / "MunAgro_2023_2024.xlsx").resolve()
COL_MUN_GRUPOS = "mun_nome"

# 3) Saída
OUT_DIR = PROJECT_ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)
ARQ_SAIDA = (OUT_DIR / "MunAgro_rankings_por_metodo.xlsx").resolve()


# ======================
# UTIL: normalização de nomes (equivalente ao unidecode)
# ======================
def unidecode_like(s: str) -> str:
    s = "" if pd.isna(s) else str(s)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return s

def norm_name(s: str) -> str:
    return unidecode_like(str(s)).strip().lower()


# ======================
# GRUPOS
# ======================
def ler_grupos(path_xlsx: Path, abas=("grupo_1", "grupo_2", "grupo_3")):
    if not path_xlsx.exists():
        raise FileNotFoundError(f"Arquivo de grupos não encontrado: {path_xlsx}")

    xls = pd.ExcelFile(path_xlsx, engine="openpyxl")
    sheets = xls.sheet_names

    grupos = {}
    for aba in abas:
        if aba not in sheets:
            raise ValueError(f"Aba '{aba}' não existe em {path_xlsx.name}. Abas: {sheets}")

        df_g = pd.read_excel(path_xlsx, sheet_name=aba, engine="openpyxl")

        if COL_MUN_GRUPOS not in df_g.columns:
            raise ValueError(
                f"Aba '{aba}' não tem coluna '{COL_MUN_GRUPOS}'. Colunas: {list(df_g.columns)}"
            )

        df_g = df_g[df_g[COL_MUN_GRUPOS].astype(str).str.strip() != ""].copy()
        df_g["mun_key"] = df_g[COL_MUN_GRUPOS].apply(norm_name)
        grupos[aba] = set(df_g["mun_key"].dropna().unique().tolist())

    for aba, s in grupos.items():
        print(f"✅ {aba}: {len(s)} municípios únicos")
    return grupos


# ======================
# RANKING MCDA (oficial+critic)
# ======================
def ler_ranking_mcda(path_xlsx: Path, sheet_name: str) -> pd.DataFrame:
    if not path_xlsx.exists():
        raise FileNotFoundError(f"Arquivo de ranking não encontrado: {path_xlsx}")

    df = pd.read_excel(path_xlsx, sheet_name=sheet_name, engine="openpyxl")

    if "municipio" not in df.columns:
        raise ValueError(f"Ranking precisa ter coluna 'municipio'. Colunas: {list(df.columns)}")

    df["municipio_key"] = df["municipio"].apply(norm_name)
    return df


# ======================
# RANKS ORIGINAIS 10/13
# ======================
def calcular_ranks_originais(df_validos: pd.DataFrame, col_id: str) -> pd.DataFrame:
    """
    Original 10 diretivas: total_dir
    Original 13 diretivas: total
    """
    if "total_dir" not in df_validos.columns:
        raise ValueError("df_validos não tem coluna 'total_dir' (original 10).")
    if "total" not in df_validos.columns:
        raise ValueError("df_validos não tem coluna 'total' (original 13).")

    base = df_validos[[col_id, "total_dir", "total"]].copy()
    base = base.rename(columns={col_id: "municipio"})

    base["of_10_score"] = pd.to_numeric(base["total_dir"], errors="coerce")
    base["of_13_score"] = pd.to_numeric(base["total"], errors="coerce")

    # rank global: maior score = melhor
    base["of_10_rank"] = base["of_10_score"].rank(ascending=False, method="min").astype("Int64")
    base["of_13_rank"] = base["of_13_score"].rank(ascending=False, method="min").astype("Int64")

    base["municipio_key"] = base["municipio"].apply(norm_name)

    return base[["municipio_key", "of_10_score", "of_10_rank", "of_13_score", "of_13_rank"]]


# ======================
# RANK INTERNO POR GRUPO (para cada coluna *_score)
# ======================
def adicionar_ranks_internos_por_grupo(df_sub: pd.DataFrame) -> pd.DataFrame:
    """
    Para cada coluna terminando com _score, cria uma coluna *_rank_g
    (rank dentro do grupo), onde maior score => rank 1.
    """
    score_cols = [c for c in df_sub.columns if c.endswith("_score")]

    for sc in score_cols:
        rk_g = sc.replace("_score", "_rank_g")
        df_sub[rk_g] = (
            pd.to_numeric(df_sub[sc], errors="coerce")
            .rank(ascending=False, method="min")
            .astype("Int64")
        )

    return df_sub


# ======================
# EXPORTAR POR MÉTODO E GRUPO
# ======================
def exportar_por_metodo_e_grupo(df_rank_all: pd.DataFrame, grupos: dict, out_path: Path):

    estruturas = {
        "TOPSIS_10": "topsis_of10_score",
        "TOPSIS_13": "topsis_of13_score",
        "PROMETHEE_10": "prom_of10_score",
        "PROMETHEE_13": "prom_of13_score",
        "CRITIC_TOPSIS_10": "topsis_cr10_score",
        "CRITIC_TOPSIS_13": "topsis_cr13_score",
        "CRITIC_PROMETHEE_10": "prom_cr10_score",
        "CRITIC_PROMETHEE_13": "prom_cr13_score",
    }

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:

        for nome_metodo, col_score in estruturas.items():

            if col_score not in df_rank_all.columns:
                print(f"⚠️ Coluna não encontrada: {col_score}")
                continue

            for nome_grupo, keys_set in grupos.items():

                # filtra grupo
                df_sub = df_rank_all[df_rank_all["municipio_key"].isin(keys_set)].copy()

                if df_sub.empty:
                    print(f"⚠️ {nome_metodo}_{nome_grupo} vazio")
                    continue

                df_sub = df_sub[["municipio", col_score]].copy()
                df_sub = df_sub.rename(columns={col_score: "score"})

                # 🔥 RANK RELATIVO DENTRO DO GRUPO
                df_sub["rank_relativo"] = (
                    pd.to_numeric(df_sub["score"], errors="coerce")
                    .rank(ascending=False, method="min")
                    .astype("Int64")
                )

                # ordenar
                df_sub["_mun_sort"] = df_sub["municipio"].apply(norm_name)
                df_sub = df_sub.sort_values(["rank_relativo", "_mun_sort"]).drop(columns=["_mun_sort"])

                # NaN -> vazio
                df_sub = df_sub.replace({np.nan: ""})

                # nome da aba
                nome_aba = f"{nome_metodo}_{nome_grupo.replace('grupo_', 'G')}"

                # Excel limita a 31 caracteres
                nome_aba = nome_aba[:31]

                df_sub.to_excel(writer, sheet_name=nome_aba, index=False)

                print(f"✅ Exportado {nome_aba}: {len(df_sub)} municípios")

    print(f"\n📄 Arquivo gerado: {out_path.resolve()}")


def main():
    # 1) ranking MCDA
    print("📌 Lendo ranking MCDA:", ARQ_RANKING)
    df_mcda = ler_ranking_mcda(ARQ_RANKING, ABA_RANKING)
    print("✅ Ranking MCDA carregado:", df_mcda.shape)

    # 2) ranks originais
    df_validos, _, _, col_id = carregar_df_validos(verbose=False)
    df_orig = calcular_ranks_originais(df_validos, col_id=col_id)
    print("✅ Ranks originais (10/13) calculados:", df_orig.shape)

    # 3) merge
    df_rank_all = df_mcda.merge(df_orig, on="municipio_key", how="left")

    if "municipio" not in df_rank_all.columns:
        raise ValueError("Após merge, não existe coluna 'municipio'.")

    # 4) grupos
    print("\n📌 Lendo grupos:", ARQ_GRUPOS)
    grupos = ler_grupos(ARQ_GRUPOS)

    # 5) exportação FINAL (única)
    print("\n📌 Exportando por método + grupo...")
    exportar_por_metodo_e_grupo(df_rank_all, grupos, ARQ_SAIDA)


if __name__ == "__main__":
    main()
