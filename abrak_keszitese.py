from __future__ import annotations

import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import valodi_kotveny_hozamfelbontas as M
import portfolio_elemzes as P

OUT = Path(__file__).resolve().parent / "abrak"
M.CHART_TITLES = False


CURVE_DATES = [date(2014, 10, 1), date(2016, 8, 1), date(2019, 9, 2), date(2022, 1, 3), date(2024, 8, 1)]
CURVE_COLORS = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
CURVE_STYLES = ["-", "--", ":", "-.", (0, (6, 1.5, 1.5, 1.5, 1.5, 1.5))]

FACTOR_CHART_FROM = date(2022, 9, 1)
FACTOR_COLORS = {
    "t": "#9aa0a6",
    "shift": "#2a78d6",
    "shift_twist": "#eb6834",
    "t1": "#1d1d1b",
    "butterfly": "#e87ba4",
}


def curve_chart(curves, fname):
    by_date = {c.asof: c for c in curves}
    m = np.linspace(0.25, 30, 300)
    fig, ax = plt.subplots(figsize=(11, 5.8))
    for d, color, style in zip(CURVE_DATES, CURVE_COLORS, CURVE_STYLES):
        ax.plot(m, [M.svensson_annual_pct(by_date[d].params, x) for x in m], color=color, linewidth=2.2, linestyle=style,
                label=f"{d:%Y. %m.}")
    ax.axhline(0, color=M.INK, linewidth=0.8)
    ax.set_xlim(0, 30)
    ax.set_xlabel("Hátralévő futamidő (év)")
    ax.set_ylabel("Zérókupon (spot) hozam, éves kamatozás")
    M._fmt_pct(ax, 1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=5, frameon=False, fontsize=10,
              handlelength=3.5)
    fig.tight_layout()
    fig.savefig(fname, dpi=M.CHART_DPI, bbox_inches="tight")
    plt.close(fig)
    import csv
    grid = [0.5] + list(range(1, 31))
    with open(Path(fname).with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Lejárat (év)"] + [f"{d:%Y-%m-%d}" for d in CURVE_DATES])
        for x in grid:
            w.writerow([x] + [round(M.svensson_annual_pct(by_date[d].params, x), 2) for d in CURVE_DATES])


def bond_component_chart(bond, curves, key, fname, single_axis=False, show_linked=True):
    cs = [c for c in curves if bond.issuance_date <= c.asof < bond.maturity_date]
    monthly = [M.decompose(cs[i], cs[i + 1], bond) for i in range(len(cs) - 1)]
    path_dates = [c.asof for c in cs]
    model_clean = [M.pv_remaining(c, bond, c.asof) - bond.accrued_interest(c.asof) for c in cs]
    spot_path = [math.expm1(c.spot(M.years_between(c.asof, bond.maturity_date))) for c in cs]
    label = M.chart_label(key)
    market = M.load_market(bond)
    market = market[(market["date"] >= cs[0].asof) & (market["date"] <= cs[-1].asof)]
    M.component_chart(bond, monthly, key, label, "", path_dates, model_clean, spot_path, market, fname,
                      single_axis=single_axis, show_linked=show_linked)


def _factor_setup(curves, d0):
    idx = next(i for i, c in enumerate(curves) if c.asof == d0)
    c0, c1 = curves[idx], curves[idx + 1]
    delta = {m: c1.spot(m) - c0.spot(m) for m in M.FACTOR_MATURITIES}
    level = sum(delta.values()) / len(delta)
    s = (delta[M.FACTOR_MATURITIES[-1]] - delta[M.FACTOR_MATURITIES[0]]) / 2.0
    g_shift = M.shifted_curve(c0, level=level)
    g_shift_twist = M.shifted_curve(c0, level=level, twist_slope=s)
    return c0, c1, level, s, g_shift, g_shift_twist


def factor_curves_chart(curves, d0, fname):
    c0, c1, level, s, g_shift, g_st = _factor_setup(curves, d0)
    m = np.linspace(0.25, 30, 300)
    pct = lambda g: [g.spot(x) * 100 for x in m]
    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.plot(m, pct(c0), color=FACTOR_COLORS["t"], linewidth=2.2, label=f"t-beli görbe ({c0.asof:%Y. %m. %d.})")
    ax.plot(m, pct(g_shift), color=FACTOR_COLORS["shift"], linewidth=2, linestyle="--",
            label="1. szintetikus görbe: párhuzamos eltolás (shift)")
    ax.plot(m, pct(g_st), color=FACTOR_COLORS["shift_twist"], linewidth=2, linestyle="-.",
            label="2. szintetikus görbe: eltolás + lineáris dőlés (twist)")
    ax.plot(m, pct(c1), color=FACTOR_COLORS["t1"], linewidth=2.2, label=f"t+1-beli görbe ({c1.asof:%Y. %m. %d.})")
    ax.set_xlim(0, 30)
    ax.set_xlabel("Hátralévő futamidő (év)")
    ax.set_ylabel("Zérókupon (spot) hozam, folytonos kamatozás")
    M._fmt_pct(ax, 1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(fname, dpi=M.CHART_DPI, bbox_inches="tight")
    plt.close(fig)


def factor_changes_chart(curves, d0, fname):
    c0, c1, level, s, g_shift, g_st = _factor_setup(curves, d0)
    m = np.linspace(0.25, 30, 300)
    actual = np.array([(c1.spot(x) - c0.spot(x)) * 1e4 for x in m])
    shift = np.full_like(m, level * 1e4)
    shift_twist = np.array([(g_st.spot(x) - c0.spot(x)) * 1e4 for x in m])
    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.fill_between(m, shift_twist, actual, color=FACTOR_COLORS["butterfly"], alpha=0.25, linewidth=0,
                    label="Görbület (butterfly): a dőlés által nem magyarázott maradék")
    ax.plot(m, shift, color=FACTOR_COLORS["shift"], linewidth=2, linestyle="--",
            label=f"Szintváltozás (shift): az 1–30 éves változások átlaga = {level * 1e4:+.1f} bp".replace(".", ","))
    ax.plot(m, shift_twist, color=FACTOR_COLORS["shift_twist"], linewidth=2, linestyle="-.",
            label=f"Szint + lineáris dőlés (twist): s = {s * 1e4:+.1f} bp".replace(".", ","))
    ax.plot(m, actual, color=FACTOR_COLORS["t1"], linewidth=2.2, label="Tényleges hozamváltozás, Δz(m)")
    for x in (M.FACTOR_MATURITIES[0], M.FACTOR_MATURITIES[-1]):
        y = (c1.spot(x) - c0.spot(x)) * 1e4
        ax.plot([x], [y], marker="o", color=FACTOR_COLORS["t1"], markersize=6, zorder=5)
        ax.annotate(f"Δz({x}) = {y:+.1f} bp".replace(".", ","), (x, y), textcoords="offset points",
                    xytext=(8 if x < 15 else -8, 10), ha="left" if x < 15 else "right", fontsize=9.5, color=M.INK)
    ax.axhline(0, color=M.INK, linewidth=0.8)
    ax.set_xlim(0, 30)
    ax.set_xlabel("Hátralévő futamidő (év)")
    ax.set_ylabel(f"Spot hozamváltozás, {c0.asof:%Y. %m.} → {c1.asof:%Y. %m.} (bázispont)")
    ax.yaxis.set_major_formatter(M.mticker.FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1, frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(fname, dpi=M.CHART_DPI, bbox_inches="tight")
    plt.close(fig)
    return level, s


def factor_returns_chart(curves, d0, fname):
    import csv
    c0, c1, level, s, _, _ = _factor_setup(curves, d0)
    rows = []
    for b in M.BONDS:
        if b.issuance_date <= c0.asof and c1.asof < b.maturity_date:
            r = M.decompose(c0, c1, b)
            rows.append((b.short_name, r.remaining_years, r.shift_return * 100, r.twist_return * 100,
                         r.butterfly_return * 100, r.yield_curve_return * 100))
    rows.sort(key=lambda x: x[1])
    labels = [f"{n}\n({m:.1f} év)".replace(".", ",") for n, m, *_ in rows]
    xs = np.arange(len(rows))
    w = 0.26
    series = [("Szinthatás (shift)", 2, FACTOR_COLORS["shift"]),
              ("Meredekséghatás (twist)", 3, FACTOR_COLORS["shift_twist"]),
              ("Görbülethatás (butterfly)", 4, FACTOR_COLORS["butterfly"])]
    fig, ax = plt.subplots(figsize=(11, 5.8))
    for k, (name, col, color) in enumerate(series):
        vals = [r[col] for r in rows]
        bars = ax.bar(xs + (k - 1) * w, vals, width=w, color=color, label=name, zorder=3)
        for bar, v in zip(bars, vals):
            ax.annotate(f"{v:+.2f}".replace(".", ","), (bar.get_x() + bar.get_width() / 2, v),
                        textcoords="offset points", xytext=(0, 3 if v >= 0 else -3),
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5, color=M.INK)
    ax.scatter(xs, [r[5] for r in rows], marker="D", s=46, color=FACTOR_COLORS["t1"], zorder=4,
               label="Hozamgörbe-változásból eredő hozam (a három hatás összege)")
    ax.axhline(0, color=M.INK, linewidth=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(f"Havi hozam, {c0.asof:%Y. %m.} → {c1.asof:%Y. %m.}")
    M._fmt_pct(ax, 1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(fname, dpi=M.CHART_DPI, bbox_inches="tight")
    plt.close(fig)

    csv_path = Path(fname).with_suffix(".csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["Kötvény", "Hátralévő futamidő (év)", "Szinthatás (shift) (%)", "Meredekséghatás (twist) (%)",
                     "Görbülethatás (butterfly) (%)", "Hozamgörbe-változásból eredő hozam (%)"])
        for r in rows:
            wr.writerow([r[0], round(r[1], 2), *(round(v, 4) for v in r[2:])])
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    curves = M.load_curves()
    bonds = {b.short_name: b for b in M.BONDS}

    curve_chart(curves, OUT / "abra01_hozamgorbe.png")
    print("1. ábra kész")

    import pandas as pd
    df = pd.read_csv(M.OUT_DIR / "atlagido_osszes_kotveny.csv", parse_dates=["date"])
    paths = {}
    for col in df.columns[1:]:
        sub = df[["date", col]].dropna()
        paths[col] = ([d.date() for d in sub["date"]], list(sub[col]))
    M.duration_chart(paths, OUT / "abra02_atlagido_kotvenyek.png")
    print("2. ábra kész")

    bond_component_chart(bonds["Bund 2,5% 2044"], curves, "yield_curve_return", OUT / "abra03_bund2044_yield_curve.png",
                         single_axis=True, show_linked=False)
    print("3. ábra kész")
    bond_component_chart(bonds["Bund 1% 2024"], curves, "convergence_return", OUT / "abra04_bund2024_convergence.png")
    print("4. ábra kész")

    data = P.bond_months(curves)
    results = {}
    for name, spec in P.PORTFOLIOS.items():
        pdf = P.build_portfolio(spec, data)
        results[name] = {"df": pdf, "linked": P.linked(pdf)}
    P.chart_cumulative(results, OUT / "abra05_portfolio_kumulalt.png")
    P.chart_duration(results, OUT / "abra06_portfolio_atlagido.png")
    P.chart_components(results, OUT / "abra07_portfolio_komponensek.png")
    P.chart_barbell_weights(results, OUT / "abra08_barbell_sulyok.png")
    P.chart_pair_difference(results, OUT / "abra09_bullet_vs_barbell.png")
    print("5–9. ábra kész")

    factor_curves_chart(curves, FACTOR_CHART_FROM, OUT / "abra10_szintetikus_gorbek.png")
    factor_changes_chart(curves, FACTOR_CHART_FROM, OUT / "abra11_gorbevaltozas_felbontasa.png")
    factor_returns_chart(curves, FACTOR_CHART_FROM, OUT / "abra12_gorbetenyezok_kotvenyhozam.png")
    print("10–12. ábra kész")


if __name__ == "__main__":
    main()
