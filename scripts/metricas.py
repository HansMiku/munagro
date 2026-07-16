from pathlib import Path
from itertools import combinations
import re

import pandas as pd
import numpy as np

# =============================
# CONFIGURAÇÕES
# =============================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PASTA_SAIDA = (PROJECT_ROOT / "outputs").resolve()
PASTA_SAIDA.mkdir(parents=True, exist_ok=True)

# ✅ Base (fica no outputs)
ARQUIVO = (PASTA_SAIDA / "MunAgro_rankings_por_grupo.xlsx").resolve()

COL_MUNICIPIO = "municipio"

LIMIAR_MUDANCA_FORTE = 5
SCORE_MAIOR_MELHOR = True

# Escalonamento Top-K (dinâmico por grupo)
K_PASSO = 5
K_MIN = 5

LOG_TEXTO = []

# =============================
# VALIDAÇÕES
# =============================

if not ARQUIVO.exists():
    raise FileNotFoundError(
        f"Arquivo Excel não encontrado.\n"
        f"Esperado em: {ARQUIVO}"
    )

# =============================
# COLUNAS / OFICIAL
# =============================

def apenas_scores(cols: list[str]) -> list[str]:
    """Mantém somente colunas terminadas em _score (ignora *_rank e *_rank_g)."""
    return [c for c in cols if str(c).lower().endswith("_score")]


def e_oficial(col: str) -> bool:
    """
    Heurística: oficial costuma ser 'of_10_score'/'of_13_score' ou conter 'oficial'.
    """
    c = str(col).lower()
    return c.startswith("of_") or ("oficial" in c)


def obter_coluna_oficial(cols_scores: list[str]) -> str | None:
    """
    Retorna 1 coluna oficial (se houver).
    - Se tiver exatamente 1 candidato, usa ele.
    - Se tiver mais de 1, usa o menor nome (tende a ser 'of_10_score'/'of_13_score').
    """
    candidatos = [c for c in cols_scores if e_oficial(c)]
    if len(candidatos) == 1:
        return candidatos[0]
    if len(candidatos) > 1:
        return sorted(candidatos, key=len)[0]
    return None


def colunas_por_diretivas(df: pd.DataFrame):
    """
    Detecta colunas de score (apenas *_score) para 10 e 13 diretivas.
    Evita capturar *_rank por engano.

    ✅ Ajuste importante:
    - Agora captura também os "sem CRITIC" nomeados como *_of10_score / *_of13_score
      (ex.: topsis_of10_score, prom_of13_score), além de *_10_score e *_13_score.
    """
    cols = [c for c in df.columns if c != COL_MUNICIPIO]
    cols = apenas_scores(cols)

    c10 = []
    c13 = []

    for c in cols:
        cl = str(c).lower()

        # 10 diretivas: pega _10_score, ou contém of10/cr10
        if cl.endswith("_10_score") or ("of10" in cl) or ("cr10" in cl):
            c10.append(c)

        # 13 diretivas: pega _13_score, ou contém of13/cr13
        if cl.endswith("_13_score") or ("of13" in cl) or ("cr13" in cl):
            c13.append(c)

    c10 = list(dict.fromkeys(c10))
    c13 = list(dict.fromkeys(c13))
    return c10, c13


# =============================
# FUNÇÕES BÁSICAS
# =============================

def carregar_aba(nome_aba: str) -> pd.DataFrame:
    df = pd.read_excel(ARQUIVO, sheet_name=nome_aba, engine="openpyxl")
    if COL_MUNICIPIO not in df.columns:
        raise ValueError(f"A aba '{nome_aba}' não tem a coluna '{COL_MUNICIPIO}'.")
    df[COL_MUNICIPIO] = df[COL_MUNICIPIO].astype(str)
    return df


def scores_para_ranking(df: pd.DataFrame, col_score: str) -> pd.Series:
    """
    Converte score -> rank (1=melhor) com desempate determinístico por município.
    """
    s = pd.to_numeric(df[col_score], errors="coerce")
    asc = not SCORE_MAIOR_MELHOR

    ordem = (
        pd.DataFrame({COL_MUNICIPIO: df[COL_MUNICIPIO], "score": s})
        .dropna(subset=["score"])
        .sort_values(["score", COL_MUNICIPIO], ascending=[asc, True], kind="mergesort")
    )

    r = s.rank(ascending=asc, method="min")
    r = r.copy()
    r.attrs["pos_map"] = {m: i for i, m in enumerate(ordem[COL_MUNICIPIO].tolist())}
    return r


def montar_matriz_rank(df: pd.DataFrame, cols_scores: list[str]) -> pd.DataFrame:
    mat = pd.DataFrame({COL_MUNICIPIO: df[COL_MUNICIPIO]})
    for c in cols_scores:
        mat[c] = scores_para_ranking(df, c)
    return mat.set_index(COL_MUNICIPIO)


def matriz_correlacoes(rank_matrix: pd.DataFrame):
    return (
        rank_matrix.corr(method="spearman"),
        rank_matrix.corr(method=kendall_tau_b),
    )


def kendall_tau_b(a: np.ndarray, b: np.ndarray) -> float:
    """Calcula Kendall tau-b, incluindo a correção para empates."""
    concordantes = discordantes = empates_a = empates_b = 0

    for i, j in combinations(range(len(a)), 2):
        delta_a = np.sign(a[i] - a[j])
        delta_b = np.sign(b[i] - b[j])

        if delta_a == 0 and delta_b == 0:
            continue
        if delta_a == 0:
            empates_a += 1
        elif delta_b == 0:
            empates_b += 1
        elif delta_a == delta_b:
            concordantes += 1
        else:
            discordantes += 1

    base = concordantes + discordantes
    denominador = np.sqrt((base + empates_a) * (base + empates_b))
    return np.nan if denominador == 0 else (concordantes - discordantes) / denominador


def instabilidade_por_municipio(rank_matrix: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "media_rank": rank_matrix.mean(axis=1),
        "dp_rank": rank_matrix.std(axis=1),
        "min_rank": rank_matrix.min(axis=1),
        "max_rank": rank_matrix.max(axis=1),
    })
    out["range_rank"] = out["max_rank"] - out["min_rank"]
    return out.sort_values(["dp_rank", "range_rank"], ascending=False)


def metricas_par_a_par(rank_matrix: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for a, b in combinations(rank_matrix.columns, 2):
        diff = (rank_matrix[a] - rank_matrix[b]).abs()

        linhas.append({
            "comparacao": f"{a} vs {b}",
            "media_|Δ|": diff.mean(),
            "mediana_|Δ|": diff.median(),
            "max_|Δ|": diff.max(),
            "dp_|Δ|": diff.std(),
            "qtd_mudou_(Δ>0)": int((diff > 0).sum()),
            f"qtd_mudou_(Δ>={LIMIAR_MUDANCA_FORTE})": int((diff >= LIMIAR_MUDANCA_FORTE).sum()),
        })

    return pd.DataFrame(linhas).sort_values("media_|Δ|", ascending=False)


def filtrar_df_vs_oficial(df_pairwise: pd.DataFrame, cols_scores: list[str]) -> pd.DataFrame:
    """
    Filtra um DF com coluna 'comparacao' no formato 'A vs B' para manter apenas pares
    que envolvem a coluna oficial.
    """
    oficial = obter_coluna_oficial(cols_scores)
    if not oficial or df_pairwise.empty:
        return pd.DataFrame()

    def tem_oficial(comp: str) -> bool:
        comp = str(comp)
        return comp.startswith(f"{oficial} vs ") or comp.endswith(f" vs {oficial}")

    return df_pairwise[df_pairwise["comparacao"].apply(tem_oficial)].copy()


# =============================
# TOP-K
# =============================

def gerar_lista_k_por_grupo(n: int, passo: int = K_PASSO, k_min: int = K_MIN) -> list[int]:
    """
    Ex.: n=23 -> [5,10,15,20,23]
         n=12 -> [5,10,12]
         n=8  -> [5,8]
         n=4  -> [4]
    """
    if n <= 0:
        return []
    if n < k_min:
        return [n]

    max_mult = (n // passo) * passo
    ks = list(range(k_min, max_mult + 1, passo))
    if ks and ks[-1] != n:
        ks.append(n)
    ks = sorted(set(ks))
    return ks


def _top_k(rank_col: pd.Series, k: int) -> set[str]:
    pos = rank_col.attrs.get("pos_map", {})
    tmp = pd.DataFrame({
        "municipio": rank_col.index.astype(str),
        "rank": rank_col.values,
        "pos": rank_col.index.astype(str).map(pos).fillna(10**12).astype(int)
    }).sort_values(["rank", "pos"], kind="mergesort")
    return set(tmp.head(k)["municipio"].tolist())


def topk_pairwise(rank_matrix: pd.DataFrame, k_lista: list[int]) -> pd.DataFrame:
    linhas = []
    cols = list(rank_matrix.columns)

    for k in k_lista:
        tops = {c: _top_k(rank_matrix[c], k) for c in cols}
        for a, b in combinations(cols, 2):
            inter = tops[a] & tops[b]
            uni = tops[a] | tops[b]
            linhas.append({
                "K": k,
                "comparacao": f"{a} vs {b}",
                "intersecao_topK": len(inter),
                "uniao_topK": len(uni),
                "jaccard_topK": (len(inter) / len(uni)) if len(uni) else np.nan
            })

    return pd.DataFrame(linhas).sort_values(["K", "jaccard_topK"], ascending=[True, False])


def topk_summary(rank_matrix: pd.DataFrame, k_lista: list[int]) -> pd.DataFrame:
    cols = list(rank_matrix.columns)
    linhas = []

    for k in k_lista:
        sets = {c: _top_k(rank_matrix[c], k) for c in cols}

        inter_global = set.intersection(*sets.values()) if sets else set()
        uniao_global = set.union(*sets.values()) if sets else set()
        j_global = (len(inter_global) / len(uniao_global)) if len(uniao_global) else np.nan

        j_pairs = []
        for a, b in combinations(cols, 2):
            inter = sets[a] & sets[b]
            uni = sets[a] | sets[b]
            j = (len(inter) / len(uni)) if len(uni) else np.nan
            if not np.isnan(j):
                j_pairs.append(j)

        linhas.append({
            "K": k,
            "n_metodos": len(cols),
            "jaccard_medio_pares": float(np.mean(j_pairs)) if j_pairs else np.nan,
            "jaccard_min_pares": float(np.min(j_pairs)) if j_pairs else np.nan,
            "jaccard_max_pares": float(np.max(j_pairs)) if j_pairs else np.nan,
            "jaccard_dp_pares": float(np.std(j_pairs, ddof=1)) if len(j_pairs) >= 2 else (0.0 if len(j_pairs) == 1 else np.nan),
            "intersecao_global": len(inter_global),
            "uniao_global": len(uniao_global),
            "jaccard_global": j_global,
        })

    return pd.DataFrame(linhas).sort_values("K")


# =============================
# QUARTIS (Opção A)
# =============================

def rotular_quartis_por_rank(rank_col: pd.Series) -> pd.Series:
    pos = rank_col.attrs.get("pos_map", {})

    tmp = pd.DataFrame({
        "municipio": rank_col.index.astype(str),
        "rank": rank_col.values,
        "pos": rank_col.index.astype(str).map(pos).fillna(10**12).astype(int)
    }).sort_values(["rank", "pos"], kind="mergesort").reset_index(drop=True)

    n = tmp.shape[0]
    q = np.ceil(4 * (np.arange(n) + 1) / n).astype(int)
    q = np.clip(q, 1, 4)
    tmp["quartil"] = q

    map_q = dict(zip(tmp["municipio"], tmp["quartil"]))
    out = rank_col.index.astype(str).map(map_q)
    return pd.Series(out.values, index=rank_col.index, name=f"quartil_{rank_col.name}")


def quartis_por_metodo(rank_matrix: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=rank_matrix.index)
    for c in rank_matrix.columns:
        out[c] = rotular_quartis_por_rank(rank_matrix[c])
    return out


def quartil_jaccard_pairwise(quartis_df: pd.DataFrame) -> pd.DataFrame:
    cols = list(quartis_df.columns)
    linhas = []

    for a, b in combinations(cols, 2):
        for q in [1, 2, 3, 4]:
            set_a = set(quartis_df.index[quartis_df[a] == q])
            set_b = set(quartis_df.index[quartis_df[b] == q])

            inter = set_a & set_b
            uni = set_a | set_b

            linhas.append({
                "comparacao": f"{a} vs {b}",
                "quartil": f"Q{q}",
                "intersecao": len(inter),
                "uniao": len(uni),
                "jaccard": (len(inter) / len(uni)) if len(uni) else np.nan
            })

    return pd.DataFrame(linhas).sort_values(["quartil", "jaccard"], ascending=[True, False])


def quartil_shift_pairwise(quartis_df: pd.DataFrame) -> pd.DataFrame:
    cols = list(quartis_df.columns)
    linhas = []
    n = quartis_df.shape[0]

    for a, b in combinations(cols, 2):
        da = quartis_df[a].astype(float)
        db = quartis_df[b].astype(float)
        d = (da - db).abs()

        mesmo = int((d == 0).sum())
        mudou1 = int((d == 1).sum())
        mudou2p = int((d >= 2).sum())

        linhas.append({
            "comparacao": f"{a} vs {b}",
            "n_municipios": n,
            "qtd_mesmo_quartil": mesmo,
            "pct_mesmo_quartil": mesmo / n if n else np.nan,
            "qtd_mudou_1_quartil": mudou1,
            "pct_mudou_1_quartil": mudou1 / n if n else np.nan,
            "qtd_mudou_2+_quartis": mudou2p,
            "pct_mudou_2+_quartis": mudou2p / n if n else np.nan,
        })

    return pd.DataFrame(linhas).sort_values(
        ["pct_mudou_2+_quartis", "pct_mudou_1_quartil"],
        ascending=False
    )


def quartil_global(quartis_df: pd.DataFrame) -> pd.DataFrame:
    cols = list(quartis_df.columns)
    linhas = []

    for q in [1, 2, 3, 4]:
        sets = [set(quartis_df.index[quartis_df[c] == q]) for c in cols]
        inter_g = set.intersection(*sets) if sets else set()
        uniao_g = set.union(*sets) if sets else set()
        j_g = (len(inter_g) / len(uniao_g)) if len(uniao_g) else np.nan

        linhas.append({
            "quartil": f"Q{q}",
            "n_metodos": len(cols),
            "intersecao_global": len(inter_g),
            "uniao_global": len(uniao_g),
            "jaccard_global": j_g
        })

    return pd.DataFrame(linhas)


# =============================
# EXTRA: métricas "vs oficial" para correlação
# =============================

def correlacao_vs_oficial(rank_matrix: pd.DataFrame, cols_scores: list[str]) -> pd.DataFrame:
    oficial = obter_coluna_oficial(cols_scores)
    if not oficial or oficial not in rank_matrix.columns:
        return pd.DataFrame()

    linhas = []
    for c in rank_matrix.columns:
        if c == oficial:
            continue
        s = rank_matrix[[oficial, c]].corr(method="spearman").iloc[0, 1]
        k = rank_matrix[[oficial, c]].corr(method=kendall_tau_b).iloc[0, 1]
        linhas.append({
            "metodo": c,
            "spearman_vs_oficial": s,
            "kendall_vs_oficial": k
        })

    return pd.DataFrame(linhas).sort_values(
        ["spearman_vs_oficial", "kendall_vs_oficial"],
        ascending=False
    )


# =============================
# WRITER COMPACTO (blocos na mesma aba)
# =============================

def _write_block(
    writer: pd.ExcelWriter,
    sheet: str,
    title: str,
    df: pd.DataFrame,
    start_row: int,
    start_col: int = 0,
    index: bool | None = None
) -> int:
    """
    Escreve um bloco com título + tabela, retornando a próxima linha livre.
    """
    ws = writer.sheets.get(sheet)
    if ws is None:
        # cria a sheet escrevendo algo mínimo
        pd.DataFrame().to_excel(writer, sheet_name=sheet, index=False)
        ws = writer.sheets[sheet]

    ws.cell(row=start_row + 1, column=start_col + 1, value=title)

    if index is None:
        index = bool(df.index.names and any(n is not None for n in df.index.names))

    df.to_excel(
        writer,
        sheet_name=sheet,
        startrow=start_row + 2,
        startcol=start_col,
        index=index
    )

    # Próxima linha: título + 1 linha + df + respiro
    height = df.shape[0] + 3
    return start_row + 2 + height + 2


# =============================
# CORE: analisar um DataFrame (aba ou global)
# =============================

def analisar_df(nome_saida: str, df: pd.DataFrame) -> Path:
    cols_10, cols_13 = colunas_por_diretivas(df)

    resultados = {}

    for rotulo, cols_scores in [("10_diretivas", cols_10), ("13_diretivas", cols_13)]:
        if not cols_scores:
            continue

        ranks = montar_matriz_rank(df, cols_scores)
        n_municipios = int(ranks.shape[0])
        k_lista = gerar_lista_k_por_grupo(n_municipios)

        sp, kd = matriz_correlacoes(ranks)
        corr_vs_of = correlacao_vs_oficial(ranks, cols_scores)

        shifts = metricas_par_a_par(ranks)
        shifts_vs_of = filtrar_df_vs_oficial(shifts, cols_scores)

        instab = instabilidade_por_municipio(ranks)

        topk_pairs = topk_pairwise(ranks, k_lista)
        topk_pairs_vs_of = filtrar_df_vs_oficial(topk_pairs, cols_scores)
        topk_sum = topk_summary(ranks, k_lista)

        qdf = quartis_por_metodo(ranks)
        q_jacc = quartil_jaccard_pairwise(qdf)
        q_jacc_vs_of = filtrar_df_vs_oficial(q_jacc, cols_scores)

        q_shift = quartil_shift_pairwise(qdf)
        q_shift_vs_of = filtrar_df_vs_oficial(q_shift, cols_scores)

        q_global = quartil_global(qdf)

        resultados[rotulo] = {
            "cols_scores": cols_scores,
            "oficial": obter_coluna_oficial(cols_scores),
            "n_municipios": n_municipios,
            "k_lista": k_lista,

            # todas vs todas
            "ranks": ranks,
            "spearman": sp,
            "kendall": kd,
            "shifts": shifts,
            "instab": instab,
            "topk_pairs": topk_pairs,
            "topk_sum": topk_sum,
            "quartis": qdf,
            "q_jacc": q_jacc,
            "q_shift": q_shift,
            "q_global": q_global,

            # vs oficial
            "corr_vs_of": corr_vs_of,
            "shifts_vs_of": shifts_vs_of,
            "topk_pairs_vs_of": topk_pairs_vs_of,
            "q_jacc_vs_of": q_jacc_vs_of,
            "q_shift_vs_of": q_shift_vs_of,
        }

        LOG_TEXTO.append(
            f"[{nome_saida} | {rotulo}] N={n_municipios} | K={k_lista} | oficial={obter_coluna_oficial(cols_scores)}"
        )

    saida = PASTA_SAIDA / f"munagro_metricas_{nome_saida}.xlsx"

    with pd.ExcelWriter(saida, engine="openpyxl") as writer:
        # ✅ REMOVIDO: aba "meta"
        for rotulo, p in resultados.items():
            sheet = rotulo
            row = 0

            head = pd.DataFrame([
                {"campo": "oficial", "valor": p["oficial"]},
                {"campo": "n_municipios", "valor": p["n_municipios"]},
                {"campo": "k_lista", "valor": str(p["k_lista"])},
                {"campo": "cols_scores", "valor": ", ".join(p["cols_scores"])},
            ])
            row = _write_block(writer, sheet, "INFO", head, start_row=row, index=False)

            row = _write_block(writer, sheet, "RANKS (score->rank por método)", p["ranks"], start_row=row, index=True)

            row = _write_block(writer, sheet, "SPEARMAN (matriz)", p["spearman"], start_row=row, index=True)
            row = _write_block(writer, sheet, "KENDALL (matriz)", p["kendall"], start_row=row, index=True)

            row = _write_block(writer, sheet, "CORR_VS_OFICIAL (tabela)", p["corr_vs_of"], start_row=row, index=False)

            row = _write_block(writer, sheet, "SHIFTS (par-a-par |Δrank|)", p["shifts"], start_row=row, index=False)
            row = _write_block(writer, sheet, "SHIFTS_VS_OFICIAL", p["shifts_vs_of"], start_row=row, index=False)

            row = _write_block(writer, sheet, "INSTABILIDADE POR MUNICÍPIO", p["instab"], start_row=row, index=True)

            row = _write_block(writer, sheet, "TOPK_PAIRS (Jaccard par-a-par)", p["topk_pairs"], start_row=row, index=False)
            row = _write_block(writer, sheet, "TOPK_PAIRS_VS_OFICIAL", p["topk_pairs_vs_of"], start_row=row, index=False)
            row = _write_block(writer, sheet, "TOPK_SUMMARY", p["topk_sum"], start_row=row, index=False)

            row = _write_block(writer, sheet, "QUARTIS POR MÉTODO (1-4)", p["quartis"], start_row=row, index=True)
            row = _write_block(writer, sheet, "Q_JACC (Jaccard por quartil, par-a-par)", p["q_jacc"], start_row=row, index=False)
            row = _write_block(writer, sheet, "Q_JACC_VS_OFICIAL", p["q_jacc_vs_of"], start_row=row, index=False)

            row = _write_block(writer, sheet, "Q_SHIFT (migração de quartis, par-a-par)", p["q_shift"], start_row=row, index=False)
            row = _write_block(writer, sheet, "Q_SHIFT_VS_OFICIAL", p["q_shift_vs_of"], start_row=row, index=False)

            row = _write_block(writer, sheet, "Q_GLOBAL (interseção/união global por quartil)", p["q_global"], start_row=row, index=False)

    return saida


# =============================
# EXECUÇÃO
# =============================

def main():
    xls = pd.ExcelFile(ARQUIVO, engine="openpyxl")
    abas = xls.sheet_names

    # Analisa cada aba (grupo_1, grupo_2, grupo_3)
    saidas = []
    dfs = []
    for aba in abas:
        df = carregar_aba(aba)
        dfs.append(df)
        saidas.append(analisar_df(aba, df))

    # Analisa GLOBAL ("todos")
    df_all = pd.concat(dfs, ignore_index=True)

    # se por acaso existir repetição de município, mantém a 1ª ocorrência
    if df_all[COL_MUNICIPIO].duplicated().any():
        df_all = df_all.drop_duplicates(subset=[COL_MUNICIPIO], keep="first")

    saidas.append(analisar_df("todos", df_all))

    relatorio = PASTA_SAIDA / "relatorio_metricas.txt"
    with open(relatorio, "w", encoding="utf-8") as f:
        for linha in LOG_TEXTO:
            f.write(str(linha) + "\n")
        for s in saidas:
            f.write(f"Gerado: {s.relative_to(PROJECT_ROOT)}\n")

    print("Arquivos gerados:")
    for s in saidas:
        print(" -", s)
    print(f"\nRelatório: {relatorio}")


if __name__ == "__main__":
    main()
