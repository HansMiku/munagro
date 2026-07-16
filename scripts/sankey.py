from pathlib import Path
import re
import unicodedata

import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Rectangle


# =========================
# utils
# =========================
def read_excel_as_df(path: Path, sheet_name: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl")
    if isinstance(df, dict):
        df = next(iter(df.values()))
    return df

def norm_mun(s: str) -> str:
    s = "" if pd.isna(s) else str(s)
    s = unicodedata.normalize("NFKC", s).replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def mun_key(s: str) -> str:
    s = "" if pd.isna(s) else str(s)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s

def to_int_series(x: pd.Series) -> pd.Series:
    if x.dtype == "object":
        x = x.astype(str).str.strip()
    x = pd.to_numeric(x, errors="coerce").round(0)
    return x.astype("Int64")

def choose_col(df: pd.DataFrame, options: list[str]) -> str:
    for c in options:
        if c in df.columns:
            return c
    raise ValueError(f"Nenhuma das colunas {options} encontrada. Colunas: {list(df.columns)}")

def get_cols_map_rank_g(df: pd.DataFrame, n_dir: int) -> dict:
    if n_dir == 10:
        return {
            "OFICIAL": choose_col(df, ["of_10_rank_g"]),
            "TOPSIS": choose_col(df, ["topsis_of10_rank_g"]),
            "PROMETHEE II": choose_col(df, ["prom_of10_rank_g"]),
            "CRITIC-TOPSIS": choose_col(df, ["topsis_cr10_rank_g"]),
            "CRITIC-PROMETHEE II": choose_col(df, ["prom_cr10_rank_g"]),
        }
    if n_dir == 13:
        return {
            "OFICIAL": choose_col(df, ["of_13_rank_g"]),
            "TOPSIS": choose_col(df, ["topsis_of13_rank_g"]),
            "PROMETHEE II": choose_col(df, ["prom_of13_rank_g"]),
            "CRITIC-TOPSIS": choose_col(df, ["topsis_cr13_rank_g"]),
            "CRITIC-PROMETHEE II": choose_col(df, ["prom_cr13_rank_g"]),
        }
    raise ValueError("n_dir deve ser 10 ou 13")


# =========================
# desenho fixo (sankey manual)
# =========================
def bezier_band(ax, x0, y0, x1, y1, band_h, color, alpha=0.35, curvature=0.35, z=1):
    """
    Desenha uma “faixa” (band) entre (x0,y0) e (x1,y1) com altura band_h em coords do eixo (0..1).
    y0,y1 são centros.
    """
    # topo e base
    y0t, y0b = y0 + band_h/2, y0 - band_h/2
    y1t, y1b = y1 + band_h/2, y1 - band_h/2

    cx0 = x0 + curvature*(x1-x0)
    cx1 = x1 - curvature*(x1-x0)

    verts = [
        (x0, y0t),
        (cx0, y0t),
        (cx1, y1t),
        (x1, y1t),
        (x1, y1b),
        (cx1, y1b),
        (cx0, y0b),
        (x0, y0b),
        (x0, y0t),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CLOSEPOLY
    ]
    path = MplPath(verts, codes)
    patch = PathPatch(path, facecolor=color, edgecolor="none", alpha=alpha, zorder=z)
    ax.add_patch(patch)

def draw_fixed_sankey_rank_g(
    df: pd.DataFrame,
    etapas: list[tuple[str, str]],
    municipio_col="municipio",
    cmap_name="coolwarm",
    gradient_reference_stage=0,
    eps=0.04,
    node_w=0.03,
    fontsize=9,
    title=None
):
    d = df.copy()
    d[municipio_col] = d[municipio_col].apply(norm_mun)
    d["mk"] = d[municipio_col].apply(mun_key)

    # ranks por etapa
    ranks = {col: to_int_series(d[col]) for _, col in etapas}

    # referência para cor
    ref_col = etapas[gradient_reference_stage][1]
    ref_order = (
        pd.DataFrame({"mk": d["mk"], "rk": ranks[ref_col]})
        .dropna()
        .sort_values(["rk", "mk"])
        .reset_index(drop=True)
    )
    mk_to_posref = {row.mk: i+1 for i, row in enumerate(ref_order.itertuples(index=False))}
    norm_ref = mpl.colors.Normalize(vmin=1, vmax=max(2, len(ref_order)))
    cmap = mpl.colormaps.get_cmap(cmap_name)

    # layout
    k = len(etapas)
    xs = [i/(k-1) if k > 1 else 0.0 for i in range(k)]
    # preparar posições y por etapa: estritamente rank_g
    pos_y = {}  # (etapa_idx, mk) -> y_center
    pos_rank = {}  # (etapa_idx, mk) -> rank_g

    for etapa_idx, (nome, col) in enumerate(etapas):
        ordem = (
            pd.DataFrame({"mk": d["mk"], "mun": d[municipio_col], "rk": ranks[col]})
            .dropna()
            .sort_values(["rk", "mk"])
            .reset_index(drop=True)
        )
        n = len(ordem)
        # passo útil
        y_step = (1 - 2*eps) / max(1, n)
        for i, row in enumerate(ordem.itertuples(index=False)):
            # centro do slot i
            y = 1 - eps - (i + 0.5)*y_step
            pos_y[(etapa_idx, row.mk)] = y
            pos_rank[(etapa_idx, row.mk)] = int(row.rk)

    # figura
    fig = plt.figure(figsize=(16, 9), dpi=200)
    ax = plt.gca()
    ax.set_xlim(-0.08, 1.02)
    ax.set_ylim(0, 1)
    ax.axis("off")

    if title:
        ax.text(0.5, 1.02, title, ha="center", va="bottom", fontsize=12)

    # desenhar links primeiro (atrás)
    # band_h proporcional ao número de municípios da etapa 0
    n0 = sum(1 for key in pos_y.keys() if key[0] == 0)
    band_h = (1 - 2*eps) / max(1, n0) * 0.55  # espessura visual constante

    mk_list = d["mk"].dropna().unique().tolist()

    for etapa_idx in range(k-1):
        x0, x1 = xs[etapa_idx], xs[etapa_idx+1]
        for mk in mk_list:
            if (etapa_idx, mk) not in pos_y or (etapa_idx+1, mk) not in pos_y:
                continue
            y0, y1 = pos_y[(etapa_idx, mk)], pos_y[(etapa_idx+1, mk)]

            t01 = norm_ref(mk_to_posref.get(mk, 1))
            color = cmap(float(t01))
            bezier_band(ax, x0+node_w, y0, x1-node_w, y1, band_h, color=color, alpha=0.30, z=1)

    # desenhar nós + labels (na frente)
    for etapa_idx, (nome, col) in enumerate(etapas):
        x = xs[etapa_idx]
        # header
        ax.text(x, 1.00, nome, ha="center", va="top", fontsize=11)

        # nós dessa coluna em ordem de rank
        items = [(mk, y) for (ei, mk), y in pos_y.items() if ei == etapa_idx]
        # ordenar por y desc
        items.sort(key=lambda t: -t[1])

        for mk, y in items:
            rk = pos_rank[(etapa_idx, mk)]
            mun = d.loc[d["mk"] == mk, municipio_col].iloc[0]

            t01 = norm_ref(mk_to_posref.get(mk, 1))
            color = cmap(float(t01))

            rect = Rectangle((x-node_w, y-band_h/2), 2*node_w, band_h,
                             facecolor=color, edgecolor=(0,0,0,0.15), linewidth=0.6, zorder=3)
            ax.add_patch(rect)

            # label: rank + nome (você pode tirar o rank aqui se não quiser)
            ax.text(x-node_w-0.01, y, f"{rk}", ha="right", va="center", fontsize=fontsize, color="black")
            ax.text(x+node_w+0.005, y, mun, ha="left", va="center", fontsize=fontsize, color="black")

    return fig


# =========================
# MAIN
# =========================
def main():
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    ARQUIVO = (PROJECT_ROOT / "outputs" / "MunAgro_rankings_por_grupo.xlsx").resolve()

    ABAS = ["grupo_1", "grupo_2", "grupo_3"]
    out_dir = (PROJECT_ROOT / "outputs" / "sankey_grupos_fixed").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ETAPAS_ORDER = ["OFICIAL", "TOPSIS", "PROMETHEE II", "CRITIC-TOPSIS", "CRITIC-PROMETHEE II"]

    for n_dir in [10, 13]:
        for aba in ABAS:
            df = read_excel_as_df(ARQUIVO, aba)
            cols = get_cols_map_rank_g(df, n_dir=n_dir)
            etapas = [(name, cols[name]) for name in ETAPAS_ORDER]

            title = " → ".join([n for n, _ in etapas])

            fig = draw_fixed_sankey_rank_g(
                df=df,
                etapas=etapas,
                municipio_col="municipio",
                cmap_name="coolwarm",
                gradient_reference_stage=0,
                title=title
            )

            out_png = out_dir / f"sankey_fixed_{aba}_{n_dir}dir.png"
            fig.savefig(out_png, bbox_inches="tight")
            plt.close(fig)

            print(f"✅ Gerado: {out_png}")


if __name__ == "__main__":
    main()
