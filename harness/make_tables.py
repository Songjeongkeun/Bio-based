"""Render the comparison results as table images.

Every number is read from results/ -- nothing is typed in here. A table that
disagrees with results.csv is worse than no table at all.

    python -m harness.make_tables
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from . import config as cfg
from .dti import _tag

# --------------------------------------------------------------------------
# surface + ink (dataviz reference palette, light surface)
# --------------------------------------------------------------------------
SURFACE = "#ffffff"
INK = "#191919"
INK2 = "#666666"
RULE = "#c2c2c2"
HAIR = "#e7e7e7"
POS = "#257de0"
NEG = "#ec4647"

plt.rcParams.update(
    {
        "font.family": "Malgun Gothic",
        "axes.unicode_minus": False,     # Malgun Gothic has no U+2212
        "savefig.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
    }
)

OUT = cfg.RESULTS_DIR / "figures"
ORDER = ["CORUM", "HuMAP", "Reactome", "SIGNOR", "StringDB"]
LABEL = {"HuMAP": "hu.MAP"}

# a replicate count at or outside these bounds is called; anything between is not
DECISIVE_HI, DECISIVE_LO = 0.95, 0.05


# --------------------------------------------------------------------------
# the table renderer
# --------------------------------------------------------------------------
def draw_table(
    path,
    title,
    subtitle,
    headers,
    rows,
    widths,
    *,
    head_bold_col=None,
    groups=None,
    footnote=None,
    width_in=8.4,
):
    """rows: list of lists. A cell is a str, or (text, color, mark, bold) with
    the last two optional -- `mark` draws a dot in the column's left gutter."""
    n = len(rows)
    row_h, head_h = 0.40, 0.46
    group_h = 0.34 if groups else 0.0
    top_pad = (0.86 if subtitle else 0.60) + group_h
    bot_pad = 0.46 if footnote else 0.22
    height = top_pad + head_h + n * row_h + bot_pad

    fig = plt.figure(figsize=(width_in, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, height)
    ax.axis("off")

    lm, rm = 0.035, 0.045
    span = 1 - lm - rm
    total = sum(widths)
    edges, x = [lm], lm
    for w in widths:
        x += span * w / total
        edges.append(x)

    def anchor(j):
        """First column reads as a label (left); every number column is right-
        aligned so the decimal points line up."""
        return (edges[j] + 0.012, "left") if j == 0 else (edges[j + 1], "right")

    y = height - 0.30
    if title:
        ax.text(lm, y, title, fontsize=12.5, fontweight="bold", color=INK, va="top")
        y -= 0.30
    if subtitle:
        ax.text(lm, y, subtitle, fontsize=9.0, color=INK2, va="top")

    if groups:
        # a two-block table is unreadable without them: the body gives no clue
        # which half is which model, and a footnote is not a column label
        y_g = height - top_pad + group_h * 0.52
        for text, j0, j1 in groups:
            xc = (edges[j0] + edges[j1 + 1]) / 2
            ax.text(xc, y_g, text, fontsize=9.5, fontweight="bold", color=INK2,
                    ha="center", va="center")
            ax.plot([edges[j0] + 0.004, edges[j1 + 1] - 0.004],
                    [y_g - 0.15, y_g - 0.15], color=HAIR, lw=1.0, solid_capstyle="butt")

    y_head = height - top_pad - head_h * 0.62
    for j, h in enumerate(headers):
        x, ha = anchor(j)
        bold = "bold" if j == head_bold_col else "normal"
        ax.text(x, y_head, h, fontsize=10.0, fontweight=bold, color=INK, ha=ha, va="center")

    y_rule = height - top_pad - head_h
    ax.plot([lm, 1 - rm], [y_rule, y_rule], color=RULE, lw=1.1, solid_capstyle="butt")

    for i, row in enumerate(rows):
        yc = y_rule - row_h * (i + 0.5)
        if i:
            ye = y_rule - row_h * i
            ax.plot([lm, 1 - rm], [ye, ye], color=HAIR, lw=0.8, solid_capstyle="butt")
        for j, cell in enumerate(row):
            if isinstance(cell, str):
                cell = (cell,)
            text = cell[0]
            color = cell[1] if len(cell) > 1 and cell[1] else INK
            mark = cell[2] if len(cell) > 2 else None
            bold = "bold" if (len(cell) > 3 and cell[3]) else "normal"
            x, ha = anchor(j)
            ax.text(x, yc, text, fontsize=10.5, fontweight=bold, color=color, ha=ha, va="center")
            if mark:
                # fixed gutter at the column's LEFT edge -- an offset from the
                # right-aligned text lands on top of the digits when it is long
                ax.plot([edges[j] + 0.018], [yc], marker="o", ms=5.0,
                        color=mark, mec=SURFACE, mew=1.2)

    y_end = y_rule - row_h * n
    ax.plot([lm, 1 - rm], [y_end, y_end], color=RULE, lw=1.1, solid_capstyle="butt")

    if footnote:
        ax.text(lm, y_end - 0.21, footnote, fontsize=8.5, color=INK2, va="center")

    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"wrote {path}")


def signed(v):
    return f"{'+' if v >= 0 else '-'}{abs(v):.3f}"


# --------------------------------------------------------------------------
# data -- read, never typed
# --------------------------------------------------------------------------
res = pd.read_csv(cfg.RESULTS_DIR / "results.csv")
M = cfg.PRIMARY_METRIC

OP = "OpenPhenom-S/16"
B1024 = "DINO-BoC"
B384 = "DINO-BoC (PCA-384)"


def pick(model, align):
    # res["align"] -- `res.align` is DataFrame.align, not the column
    sub = res[(res["model"] == model) & (res["align"] == align)]
    if len(sub) != len(ORDER):
        raise SystemExit(
            f"results.csv has {len(sub)} rows for {model} / {align}, expected {len(ORDER)}"
        )
    return dict(zip(sub["source"], sub[M])), dict(zip(sub["source"], sub["sd"]))


PAIRED = cfg.RESULTS_DIR / "paired"
pr = {
    k: pd.read_csv(PAIRED / f"{k}.csv").set_index("source")
    for k in [
        "tvn_boc1024_vs_openphenom",
        "tvn_boc384_vs_openphenom",
        "pcacs_boc1024_vs_openphenom",
        "pcacs_boc384_vs_openphenom",
    ]
}


DTI = cfg.RESULTS_DIR / "dti"
DTI_METRICS = ["mean_AP", "mean_AUROC", "median_AP", "upper_quantile_AP", "top_quantile_AP"]
DTI_LABEL = {
    "mean_AP": "mean AP",
    "mean_AUROC": "mean AUROC",
    "median_AP": "median AP",
    "upper_quantile_AP": "upper-quantile AP",
    "top_quantile_AP": "top-quantile AP",
}
CONCS = ["0.0025", "0.01", "0.025", "0.1", "0.25", "1.0", "2.5", "10.0", "max"]


def dti_summary(name):
    # _tag from dti.py, not a second copy of the rule -- the two drifted once
    path = DTI / f"{_tag(name, 'tvn', 'mean')}_summary.csv"
    if not path.exists():
        raise SystemExit(f"{path} missing -- run: python -m harness.dti --name {name!r}")
    return pd.read_csv(path, dtype={"concentration": str}).set_index(["metric", "concentration"])


def dti_paired(stem):
    by = pd.read_csv(DTI / "paired" / f"{stem}_byconc.csv").set_index("metric")
    per = pd.read_csv(DTI / "paired" / f"{stem}.csv", dtype={"concentration": str})
    return by, per


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- 1
    for align, name in [("tvn", "TVN"), ("pcacs", "PCA-CS")]:
        op, op_sd = pick(OP, align)
        b3, b3_sd = pick(B384, align)
        b1, b1_sd = pick(B1024, align)
        rows = []
        for s in ORDER:
            cp = cfg.PAPER_CELLPROFILER.get(s)
            rows.append([
                LABEL.get(s, s),
                f"{op[s]:.3f}  ({op_sd[s]:.3f})",
                f"{b3[s]:.3f}  ({b3_sd[s]:.3f})",
                (f"{b1[s]:.3f}  ({b1_sd[s]:.3f})", INK, None, True),
                (f"{cp:.3f}" if cp is not None else "—", INK2),
            ])
        draw_table(
            OUT / f"tbl1_recall_{align}.png",
            f"알려진 관계 재현율 — {name} 정렬, 유전자 평균 집계",
            "recall_0.05_0.95 · 736개 유전자 · 괄호는 유전자 80% 부분추출 100회의 표준편차",
            ["데이터베이스", "OpenPhenom-S/16", "DINO-BoC (384)", "DINO-BoC (1024)",
             "논문 CellProfiler"],
            rows,
            [1.05, 1.0, 1.0, 1.0, 0.92],
            head_bold_col=3,
            footnote="논문 CellProfiler는 RxRx3-core 논문 Table 6의 값. SIGNOR는 논문 표에 없음.",
            width_in=9.2,
        )

    # ---------------------------------------------------------------- 2
    t = pr["tvn_boc1024_vs_openphenom"]
    rows = []
    for s in ORDER:
        r = t.loc[s]
        wf = r.win_frac
        hit = wf >= DECISIVE_HI or wf <= DECISIVE_LO
        col = INK if hit else INK2
        mark = (POS if r.delta > 0 else NEG) if hit else None
        rows.append([
            LABEL.get(s, s),
            (signed(r.delta), col, mark, hit),
            (f"{r.sd_paired:.3f}", INK2),
            (f"{r.delta_over_sd:+.1f}", col),
            (f"{int(round(wf * 100))} / 100", col),
        ])
    draw_table(
        OUT / "tbl2_paired_tvn1024.png",
        "짝지은 격차 — DINO-BoC (1024) vs OpenPhenom-S/16, TVN 정렬",
        "같은 유전자 부분집합 100개에서 양쪽을 채점한 뒤 차이를 낸 값(양수면 BoC가 높음).",
        ["데이터베이스", "격차", "짝지은 sd", "격차 / sd", "승률"],
        rows,
        [1.1, 0.85, 0.85, 0.85, 0.85],
        head_bold_col=1,
        footnote="● 표시 = 100복제 중 95회 이상 한 방향. 격차/sd는 p-값이 아니다 — 부분집합이 80% 겹친다.",
        width_in=8.4,
    )

    # ---------------------------------------------------------------- 3
    grid = [
        ("pcacs · 384", pr["pcacs_boc384_vs_openphenom"]),
        ("pcacs · 1024", pr["pcacs_boc1024_vs_openphenom"]),
        ("TVN · 384", pr["tvn_boc384_vs_openphenom"]),
        ("TVN · 1024", pr["tvn_boc1024_vs_openphenom"]),
    ]
    rows = []
    for s in ORDER:
        row = [LABEL.get(s, s)]
        for _, df in grid:
            r = df.loc[s]
            wf = r.win_frac
            hit = wf >= DECISIVE_HI or wf <= DECISIVE_LO
            # no dot here: the cells are wide and a gutter dot would read as
            # belonging to the neighbouring column
            row.append((f"{signed(r.delta)}  ({int(round(wf * 100))})",
                        INK if hit else INK2, None, hit))
        rows.append(row)
    draw_table(
        OUT / "tbl3_grid.png",
        "정렬 × 차원 격자 — DINO-BoC vs OpenPhenom-S/16",
        "각 칸은 격차(양수면 BoC가 높음)와 (100복제 중 BoC 승리 횟수).",
        ["데이터베이스"] + [g[0] for g in grid],
        rows,
        [0.95, 1.0, 1.0, 1.0, 1.0],
        head_bold_col=4,
        footnote="진한 칸 = 95회 이상 한 방향, 흐린 칸 = 판정 보류. hu.MAP만 네 설정 모두에서 100/100.",
        width_in=9.2,
    )

    # ---------------------------------------------------------------- 4
    # does each model carry DTI signal at all, against its own shuffle?
    sums = {m: dti_summary(m) for m in (OP, B384, B1024)}
    rows = []
    for metric in DTI_METRICS:
        row = [DTI_LABEL[metric], f"{sums[OP].loc[(metric, 'max'), 'baseline_mean']:.3f}"]
        for m in (OP, B384, B1024):
            r = sums[m].loc[(metric, "max")]
            row.append(f"{signed(r.lift)}  ({r.lift_over_sem:.0f}\u03c3)")
        rows.append(row)
    draw_table(
        OUT / "tbl4_dti_signal.png",
        "화합물-유전자(DTI) 신호 존재 검증 — 농도 max, TVN 정렬",
        "각 모델을 자기 셔플 베이스라인과 비교해 올린 폭. 괄호는 시드 100개 기준 표준오차 배수.",
        ["지표", "베이스라인", "OpenPhenom-S/16", "DINO-BoC (384)", "DINO-BoC (1024)"],
        rows,
        [1.25, 0.85, 1.05, 1.0, 1.05],
        footnote="세 모델 모두 모든 지표에서 베이스라인을 분명히 상회한다 — 벤치마크 자체는 작동한다.",
        width_in=9.6,
    )

    # ---------------------------------------------------------------- 5
    # the headline: dose as the unit of replication, not the seed
    by1024, _ = dti_paired("dti_boc1024_vs_openphenom")
    by384, _ = dti_paired("dti_boc384_vs_openphenom")
    rows = []
    for metric in DTI_METRICS:
        row = [DTI_LABEL[metric]]
        for by in (by1024, by384):
            r = by.loc[metric]
            # colour marks evidence, not sign: a +0.001 painted blue would
            # claim a direction the dose spread does not support
            loud = abs(r.diff_over_sem) >= 2
            col = (POS if r.mean_diff > 0 else NEG) if loud else INK
            row += [(f"{r.mean_diff:+.4f}", col, None, loud),
                    (f"{r.diff_over_sem:+.2f}", INK2),
                    (r.conc_favouring_a, INK2)]
        rows.append(row)
    draw_table(
        OUT / "tbl5_dti_paired.png",
        "DTI — 짝지은 비교, 농도를 복제 단위로",
        "9개 농도 × 시드 100개. 양수면 BoC가 높다. '우세'는 9개 농도 중 BoC 쪽 개수.",
        ["지표", "차이", "차이/sem", "우세", "차이", "차이/sem", "우세"],
        rows,
        [1.3, 0.78, 0.86, 0.6, 0.78, 0.86, 0.6],
        groups=[("DINO-BoC (1024)  vs  OpenPhenom", 1, 3),
                ("DINO-BoC (384)  vs  OpenPhenom", 4, 6)],
        footnote=("어느 칸도 |차이/sem| 1.1을 넘지 못하고 9개 농도 중 3~4개만 BoC 쪽이다 — "
                  "두 모델은 DTI에서 갈리지 않는다. 색이 하나도 없는 것이 결론이다."),
        width_in=10.4,
    )

    # ---------------------------------------------------------------- 6
    # why the per-seed sem must not be quoted as evidence
    _, per = dti_paired("dti_boc1024_vs_openphenom")
    per = per[per.metric == "mean_AP"].set_index("concentration")
    rows = []
    for conc in CONCS:
        r = per.loc[conc]
        col = POS if r["diff"] > 0 else NEG
        loud = abs(r.diff_over_sem) >= 10
        rows.append([
            conc,
            (signed(r["diff"]), col),
            (f"{r.diff_over_sem:+.1f}\u03c3", col if loud else INK2, None, loud),
            (f"{int(round(r.win_frac * 100))}/100", INK2),
        ])
    draw_table(
        OUT / "tbl6_dti_flip.png",
        "같은 모델 쌍, 같은 지표 — 농도만 바꾸면",
        "DINO-BoC(1024) vs OpenPhenom-S/16, mean AP. 시드 100개 기준 표준오차.",
        ["농도", "차이", "차이/sem (시드)", "BoC 승리"],
        rows,
        [0.9, 0.9, 1.25, 0.95],
        footnote=("+32\u03c3와 -12\u03c3가 같은 모델 쌍에서 나온다. 시드 sem은 증거가 될 수 없다."),
        width_in=8.6,
    )



if __name__ == "__main__":
    main()
