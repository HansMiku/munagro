from pathlib import Path
import numpy as np
import pandas as pd

from leitura import carregar_df_validos


def normalizar_minmax(matrix: np.ndarray) -> np.ndarray:
    """Normaliza cada coluna para o intervalo [0, 1]."""
    matrix = np.asarray(matrix, dtype=float)
    minimo = np.nanmin(matrix, axis=0)
    amplitude = np.nanmax(matrix, axis=0) - minimo
    amplitude = np.where(amplitude == 0, 1.0, amplitude)
    return (matrix - minimo) / amplitude


# ------------------------------
# TOPSIS
# ------------------------------
def topsis_scores(matrix: np.ndarray, weights: np.ndarray) -> np.ndarray:
    M = np.asarray(matrix, dtype=float)
    w = np.asarray(weights, dtype=float)

    V = M * w
    ideal_best = V.max(axis=0)
    ideal_worst = V.min(axis=0)

    d_plus = np.linalg.norm(V - ideal_best, axis=1)
    d_minus = np.linalg.norm(V - ideal_worst, axis=1)

    return d_minus / (d_plus + d_minus + 1e-12)


# ------------------------------
# PROMETHEE II (linear simples)
# ------------------------------
def promethee_ii_scores(matrix: np.ndarray, weights: np.ndarray):
    M = np.asarray(matrix, dtype=float)
    w = np.asarray(weights, dtype=float)
    m, n = M.shape

    P = np.zeros((m, m), dtype=float)

    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            diffs = M[i, :] - M[j, :]
            prefs = np.maximum(0, diffs)
            P[i, j] = np.sum(w * prefs)

    phi_plus = P.sum(axis=1) / (m - 1)
    phi_minus = P.sum(axis=0) / (m - 1)
    phi = phi_plus - phi_minus

    return phi, phi_plus, phi_minus


# ------------------------------
# CRITIC
# ------------------------------
def calcular_critic(df_norm: pd.DataFrame) -> pd.DataFrame:
    X = df_norm.fillna(df_norm.median(numeric_only=True))

    stds = X.std(axis=0, ddof=0).to_numpy()

    corr = X.corr(method="pearson", numeric_only=True).to_numpy()
    corr = np.nan_to_num(corr, nan=0.0)
    corr = np.clip(corr, -1, 1)

    conflict = np.sum(1 - corr, axis=0)
    C = stds * conflict

    C_sum = C.sum()
    if C_sum == 0 or np.isnan(C_sum):
        raise ValueError("CRITIC: soma de Cj deu 0/NaN (dados sem variância ou correlação inválida).")

    w = C / C_sum

    return pd.DataFrame({
        "criterio": X.columns,
        "std": stds,
        "conflict": conflict,
        "Cj": C,
        "peso_critic": w,
        "peso_%": w * 100
    }).round(6)


def montar_pesos_oficiais(criterios_13, criterios_10):
    pesos_oficiais = {
        "1": 11, "2": 8, "3": 5, "4": 14, "5": 6,
        "6": 12, "7": 13, "8": 8, "9": 6, "10": 7,
        "proatividade": 4, "capacitacao": 4, "javali": 2,
    }

    w13 = np.array([pesos_oficiais[c] for c in criterios_13], dtype=float)
    w13 = w13 / w13.sum()

    w10 = np.array([pesos_oficiais[c] for c in criterios_10], dtype=float)
    w10 = w10 / w10.sum()

    return w13, w10


def main():
    # ======================
    # 0) carregar base limpa
    # ======================
    df_validos, criterios_13, criterios_10, col_id = carregar_df_validos(verbose=False)

    # ======================
    # 1) normalização MinMax (base para MCDA)
    # ======================
    X13 = df_validos[criterios_13].values
    Xn13 = normalizar_minmax(X13)

    df_norm_13 = pd.DataFrame(Xn13, columns=criterios_13, index=df_validos[col_id].values)
    df_norm_10 = df_norm_13[criterios_10].copy()

    norm13 = df_norm_13.fillna(df_norm_13.median(numeric_only=True))
    norm10 = df_norm_10.fillna(df_norm_10.median(numeric_only=True))

    M13 = norm13.to_numpy()
    M10 = norm10.to_numpy()
    municipios = norm13.index.to_list()

    # ======================
    # 2) pesos oficiais
    # ======================
    w_of_13, w_of_10 = montar_pesos_oficiais(criterios_13, criterios_10)

    # ======================
    # 3) CRITIC (13 e 10) — com fix do javali
    # ======================
    df_critic = df_validos.copy()
    if "javali" in df_critic.columns:
        df_critic["javali"] = df_critic["javali"].replace(2, 0)

    Xc13 = df_critic[criterios_13].values
    Xcn13 = normalizar_minmax(Xc13)

    df_norm_critic_13 = pd.DataFrame(Xcn13, columns=criterios_13, index=df_critic[col_id].values)
    df_norm_critic_10 = df_norm_critic_13[criterios_10].copy()

    pesos_critic_13 = calcular_critic(df_norm_critic_13)
    pesos_critic_10 = calcular_critic(df_norm_critic_10)

    w_cr_13 = pesos_critic_13.set_index("criterio").loc[criterios_13, "peso_critic"].to_numpy()
    w_cr_10 = pesos_critic_10.set_index("criterio").loc[criterios_10, "peso_critic"].to_numpy()

    print("✅ CRITIC calculado.")
    print("Soma w_cr_13:", round(float(w_cr_13.sum()), 6), "| Soma w_cr_10:", round(float(w_cr_10.sum()), 6))

    # ======================
    # 4) MCDA com oficiais (13 e 10)
    # ======================
    topsis_of13 = topsis_scores(M13, w_of_13)
    prom_of13, _, _ = promethee_ii_scores(M13, w_of_13)

    topsis_of10 = topsis_scores(M10, w_of_10)
    prom_of10, _, _ = promethee_ii_scores(M10, w_of_10)

    # ======================
    # 5) MCDA com CRITIC (13 e 10)
    # ======================
    topsis_cr13 = topsis_scores(M13, w_cr_13)
    prom_cr13, _, _ = promethee_ii_scores(M13, w_cr_13)

    topsis_cr10 = topsis_scores(M10, w_cr_10)
    prom_cr10, _, _ = promethee_ii_scores(M10, w_cr_10)

    # ======================
    # 6) montar DataFrame final
    # ======================
    out = pd.DataFrame({
        "municipio": municipios,

        "topsis_of13_score": topsis_of13,
        "prom_of13_score": prom_of13,
        "topsis_of10_score": topsis_of10,
        "prom_of10_score": prom_of10,

        "topsis_cr13_score": topsis_cr13,
        "prom_cr13_score": prom_cr13,

        "topsis_cr10_score": topsis_cr10,
        "prom_cr10_score": prom_cr10,
    })

    # ----------------------------------------------------------
    # ✅ GRUPO para rank interno: usa 'diretivas' com fallback 'total_dir'
    # ----------------------------------------------------------
    col_grupo = "diretivas"
    col_fallback = "total_dir"

    if col_grupo not in df_validos.columns:
        raise ValueError(f"Coluna de grupo '{col_grupo}' não existe. Colunas: {list(df_validos.columns)}")
    if col_fallback not in df_validos.columns:
        raise ValueError(f"Coluna fallback '{col_fallback}' não existe. Colunas: {list(df_validos.columns)}")

    map_grupo = df_validos.set_index(col_id)[col_grupo]
    map_fallback = df_validos.set_index(col_id)[col_fallback]

    out[col_grupo] = out["municipio"].map(map_grupo)
    out[col_grupo] = out[col_grupo].fillna(out["municipio"].map(map_fallback))

    # checagem correta: (A) chave não existe vs (B) grupo ainda NaN
    idx_keys = set(map_grupo.index.astype(str))
    missing_key = out["municipio"].astype(str).apply(lambda x: x not in idx_keys)
    missing_group = out[col_grupo].isna()

    if missing_key.any():
        exemplos = out.loc[missing_key, "municipio"].head(30).to_list()
        raise ValueError(
            f"Municípios NÃO encontrados em df_validos['{col_id}'] (chave não casou). Exemplos: {exemplos}"
        )

    if missing_group.any():
        exemplos = out.loc[missing_group, "municipio"].head(30).to_list()
        raise ValueError(
            f"Grupo ficou NaN mesmo após fallback ({col_grupo}->{col_fallback}). Exemplos: {exemplos}"
        )

    # ----------------------------------------------------------
    # ✅ ranks: global + interno por grupo (score maior = melhor)
    # ----------------------------------------------------------
    score_cols = [c for c in out.columns if c.endswith("_score")]

    for c in score_cols:
        base = c.replace("_score", "")

        out[f"{base}_rank_global"] = out[c].rank(ascending=False, method="min").astype(int)

        out[f"{base}_rank_grupo"] = (
            out.groupby(col_grupo, sort=False)[c]
               .rank(ascending=False, method="min")
               .astype(int)
        )

    # arredondar scores
    out[score_cols] = out[score_cols].round(6)

    # ======================
    # 7) export local
    # ======================
    project_root = Path(__file__).resolve().parents[1]
    out_dir = project_root / "outputs"
    out_dir.mkdir(exist_ok=True)

    out_xlsx = out_dir / "mcda_oficial_critic.xlsx"

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        out.to_excel(writer, sheet_name="scores_ranks", index=False)
        pesos_critic_13.to_excel(writer, sheet_name="critic_13", index=False)
        pesos_critic_10.to_excel(writer, sheet_name="critic_10", index=False)

    print("✅ Exportado:", out_xlsx.resolve())
    print("📌 Colunas geradas:", list(out.columns))


if __name__ == "__main__":
    main()
