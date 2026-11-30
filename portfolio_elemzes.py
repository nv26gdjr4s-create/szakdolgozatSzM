from __future__ import annotations

import math
import sys
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

import valodi_kotveny_hozamfelbontas as M

OUT_DIR = M.SCRIPT_DIR / "eredmenyek_portfoliok"
KEYS = [k for k, _, _ in M.COMPONENTS]
LABELS = {k: label for k, label, _ in M.COMPONENTS}
BONDS_BY_NAME = {b.short_name: b for b in M.BONDS}


def convexity(bond, asof, y_cont: float) -> float:
    pvs = [(M.years_between(asof, d), a * math.exp(-y_cont * M.years_between(asof, d)))
           for d, a in bond.cashflows() if d > asof]
    return sum(t * t * v for t, v in pvs) / sum(v for _, v in pvs)


def bond_months(curves) -> dict:
    out = {}
    for b in M.BONDS:
        cs = [c for c in curves if WINDOW_START <= c.asof <= WINDOW_END and c.asof < b.maturity_date]
        months = {}
        for c0, c1 in zip(cs[:-1], cs[1:]):
            r = M.decompose(c0, c1, b)
            months[r.date_from] = SimpleNamespace(
                r=r, D=M.macaulay_duration(b, r.date_from, r.ytm_cont),
                C=convexity(b, r.date_from, r.ytm_cont), ytm=math.expm1(r.ytm_cont),
                poly=M.curve_factors_polynomial(c0, c1, b))
        out[b.short_name] = months
        print(f"  {b.short_name}: {len(months)} hónap felbontva")
    return out


def target_weights(spec: dict, month: dict) -> dict:
    if spec["tipus"] == "fix":
        total = sum(spec["sulyok"].values())
        return {name: w / total for name, w in spec["sulyok"].items() if w}
    if spec["tipus"] == "barbell":
        d_s, d_l = month[spec["rovid"]].D, month[spec["hosszu"]].D
        d_target = month[spec["cel_kotveny"]].D
        w_s = (d_l - d_target) / (d_l - d_s)
        return {spec["rovid"]: w_s, spec["hosszu"]: 1.0 - w_s}
    raise ValueError(f"ismeretlen portfoliotipus: {spec['tipus']}")


POLY_KEYS = ["shift", "twist", "curvature", "residual"]
CSV_OSZLOPNEVEK = {"date": "honap_eleje", "date_to": "honap_vege", "total_return": "teljes_hozam",
                   **{k: label for k, label, _ in M.COMPONENTS},
                   "poly_shift": "polinom_szinthatas", "poly_twist": "polinom_meredekseghatas",
                   "poly_curvature": "polinom_gorbulet", "poly_residual": "polinom_maradek"}


def build_portfolio(spec: dict, data: dict, market: dict | None = None) -> pd.DataFrame:
    dates = sorted(set.intersection(*(set(m) for m in data.values())))
    rows = []
    for d in dates:
        month = {name: data[name][d] for name in data}
        w = target_weights(spec, month)
        row = {"date": d, "date_to": next(iter(month.values())).r.date_to,
               **{f"suly: {name}": w.get(name, 0.0) for name in data}}
        row["atlagido"] = sum(wi * month[n].D for n, wi in w.items())
        row["konvexitas"] = sum(wi * month[n].C for n, wi in w.items())
        row["ytm"] = sum(wi * month[n].ytm for n, wi in w.items())
        row["total_return"] = sum(wi * month[n].r.total_return for n, wi in w.items())
        for k in KEYS:
            row[k] = sum(wi * getattr(month[n].r, k) for n, wi in w.items())
        for k in POLY_KEYS:
            row[f"poly_{k}"] = sum(wi * month[n].poly[k] for n, wi in w.items())
        if market is not None:
            have = all(d in market[n] for n in w)
            row["piaci_hozam"] = sum(wi * market[n][d] for n, wi in w.items()) if have else np.nan
            row["piaci_maradek"] = row["piaci_hozam"] - row["total_return"]
        rows.append(row)
    return pd.DataFrame(rows)


def linked(df: pd.DataFrame) -> dict:
    return M.carino_link([SimpleNamespace(**r) for r in df[["total_return", *KEYS]].to_dict("records")])


def link_columns(df: pd.DataFrame, total_col: str, cols: list[str]) -> dict:
    total = float(np.prod(1 + df[total_col]) - 1)
    K = math.log1p(total) / total if abs(total) > 1e-14 else 1.0
    r = df[total_col].values
    k = np.where(np.abs(r) > 1e-14, np.log1p(r) / np.where(r == 0, 1, r), 1.0)
    out = {c: float(np.sum(df[c].values * k) / K) for c in cols}
    out[total_col] = total
    return out


def t_stats(x: np.ndarray, lag: int) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    n, mu = len(x), x.mean()
    t_simple = mu / (x.std(ddof=1) / math.sqrt(n))
    e = x - mu
    s = e @ e / n
    for l in range(1, lag + 1):
        s += 2 * (1 - l / (lag + 1)) * (e[l:] @ e[:-l] / n)
    t_nw = mu / math.sqrt(s / n)
    p_nw = math.erfc(abs(t_nw) / math.sqrt(2))
    return t_simple, t_nw, p_nw


def bond_window_table(single: dict) -> pd.DataFrame:
    table = {}
    for name, s in single.items():
        df = s["df"]
        first, second = df[df["date"] < SUBPERIOD_SPLIT], df[df["date"] >= SUBPERIOD_SPLIT]
        L, L1, L2 = linked(df), linked(first), linked(second)
        col = {"Teljes hozam": L["total_return"], **{LABELS[k]: L[k] for k in KEYS},
               f"Teljes hozam, {df['date'].iloc[0]:%Y.%m}–{first['date'].iloc[-1]:%Y.%m}": L1["total_return"],
               f"Teljes hozam, {second['date'].iloc[0]:%Y.%m}–{second['date_to'].iloc[-1]:%Y.%m}": L2["total_return"],
               "Havi teljes hozam szórása": risk_stats(df)["havi_szoras"],
               "Kamatjövedelem havi szórása": df["income_return"].std(),
               "Hozamgörbe-változás részesedése a havi szórásnégyzetből":
                   df["yield_curve_return"].cov(df["total_return"]) / df["total_return"].var()}
        rs, best = risk_stats(df), df["total_return"].idxmax()
        table[name] = {k: round(v * 100, 2) for k, v in col.items()} | {
            "Negatív hónapok (db)": rs["negativ_honapok"],
            "Legrosszabb hónap": round(rs["legrosszabb_honap"] * 100, 2),
            "Legrosszabb hónap dátuma": f"{rs['legrosszabb_honap_datum']:%Y-%m}",
            "Legjobb hónap": round(df.loc[best, "total_return"] * 100, 2),
            "Legjobb hónap dátuma": f"{df.loc[best, 'date']:%Y-%m}"}
    return pd.DataFrame(table)


def benchmark_diff_table(results: dict) -> pd.DataFrame:
    base = results[BENCHMARK]["linked"]
    return pd.DataFrame({name: {"Teljes hozam": round((res["linked"]["total_return"] - base["total_return"]) * 100, 2),
                                **{LABELS[k]: round((res["linked"][k] - base[k]) * 100, 2) for k in KEYS}}
                         for name, res in results.items() if name != BENCHMARK})


def comparison_table(results: dict) -> pd.DataFrame:
    bul_name, bar_name = COMPARISON_PAIR
    dfb = results[bul_name]["df"]
    first, second = dfb[dfb["date"] < SUBPERIOD_SPLIT], dfb[dfb["date"] >= SUBPERIOD_SPLIT]
    periods = {"Teljes időablak": "linked",
               f"{first['date'].iloc[0]:%Y.%m}–{first['date'].iloc[-1]:%Y.%m}": "I",
               f"{second['date'].iloc[0]:%Y.%m}–{second['date_to'].iloc[-1]:%Y.%m}": "II"}
    out = {}
    for label, key in periods.items():
        a, b = results[bar_name][key], results[bul_name][key]
        d = {k: (a[k] - b[k]) * 100 for k in ["total_return", *KEYS]}
        col = {"Teljes hozam": d["total_return"],
               "Hozamelőny (kamatjövedelem + időhatás)": d["income_return"] + d["time_return"],
               "Konvexitás (szinthatás)": d["shift_return"],
               "Görbeforma (meredekség- + görbülethatás)": d["twist_return"] + d["butterfly_return"],
               **{LABELS[k]: d[k] for k in KEYS}}
        out[label] = {k: round(v, 2) for k, v in col.items()}
    return pd.DataFrame(out)


def risk_return_table(results: dict) -> pd.DataFrame:
    bench = results[BENCHMARK]["df"]["total_return"].values
    rows = []
    pairs = [(n, BENCHMARK) for n in results if n != BENCHMARK] + [(COMPARISON_PAIR[1], COMPARISON_PAIR[0])]
    for name, res in results.items():
        r = res["df"]["total_return"].values
        n = len(r)
        geo = float(np.prod(1 + r) - 1)
        rows.append({
            "Portfólió": name, "Összehasonlítás": "önmagában",
            "Számtani átlag (bp/hó)": round(r.mean() * 1e4, 2),
            "Havi szórás (%)": round(r.std(ddof=1) * 100, 2),
            "Összetett teljes hozam (%)": round(geo * 100, 2),
            "Évesített hozam (%)": round(((1 + geo) ** (12 / n) - 1) * 100, 2),
            "Évesített szórás (%)": round(r.std(ddof=1) * math.sqrt(12) * 100, 2),
            "Ingadozási veszteség, σ²/2 (bp/hó)": round(r.var(ddof=1) / 2 * 1e4, 2),
        })
    for a_name, b_name in pairs:
        a = results[a_name]["df"]["total_return"].values - results[b_name]["df"]["total_return"].values
        ts, tnw, p = t_stats(a, NEWEY_WEST_LAG)
        ra, rb = (results[x]["df"]["total_return"].values for x in (a_name, b_name))
        rows.append({
            "Portfólió": a_name, "Összehasonlítás": f"− {b_name}",
            "Számtani átlag (bp/hó)": round(a.mean() * 1e4, 2),
            "Havi szórás (%)": round(a.std(ddof=1) * 100, 2),
            "Összetett teljes hozam (%)": round((np.prod(1 + ra) - np.prod(1 + rb)) * 100, 2),
            "Ingadozási veszteség, σ²/2 (bp/hó)": round((ra.var(ddof=1) - rb.var(ddof=1)) / 2 * 1e4, 2),
            "t-érték": round(ts, 2), "t-érték (Newey–West)": round(tnw, 2), "p-érték (Newey–West)": round(p, 3),
        })
    return pd.DataFrame(rows)


def robustness_table(results: dict) -> pd.DataFrame:
    cols = ["shift_return", "twist_return", "butterfly_return"] + [f"poly_{k}" for k in POLY_KEYS]
    names = {"shift_return": "Alap: szinthatás", "twist_return": "Alap: meredekséghatás",
             "butterfly_return": "Alap: görbülethatás",
             "poly_shift": "Polinom: szinthatás", "poly_twist": "Polinom: meredekséghatás",
             "poly_curvature": "Polinom: görbület", "poly_residual": "Polinom: maradék"}
    rows = {}
    for name, res in results.items():
        L = link_columns(res["df"], "total_return", cols)
        rows[name] = {names[c]: L[c] * 100 for c in cols}
        rows[name]["Alap: meredekség + görbület"] = rows[name]["Alap: meredekséghatás"] + rows[name]["Alap: görbülethatás"]
        rows[name]["Polinom: meredekség + görbület + maradék"] = (
            rows[name]["Polinom: meredekséghatás"] + rows[name]["Polinom: görbület"] + rows[name]["Polinom: maradék"])
    bul, bar = COMPARISON_PAIR
    rows[f"{bar} − {bul}"] = {k: rows[bar][k] - rows[bul][k] for k in rows[bar]}
    return pd.DataFrame(rows).T.round(2).rename_axis("Portfólió").reset_index()


def market_residual_table(results: dict, single_bonds: dict) -> pd.DataFrame:
    rows = []
    for kind, group in (("portfólió", results), ("kötvény", single_bonds)):
        for name, res in group.items():
            df = res["df"]
            ok = df["piaci_hozam"].notna()
            sub = df[ok]
            L = link_columns(sub, "piaci_hozam", [*KEYS, "piaci_maradek"])
            resid = sub["piaci_maradek"].values
            ts, tnw, p = t_stats(resid, NEWEY_WEST_LAG)
            rows.append({
                "Típus": kind, "Név": name, "Hónapok piaci adattal": f"{int(ok.sum())}/{len(df)}",
                "Modell teljes hozam (%)": round((np.prod(1 + sub["total_return"]) - 1) * 100, 2),
                "Piaci teljes hozam (%)": round(L["piaci_hozam"] * 100, 2),
                **{f"{LABELS[k]} (%)": round(L[k] * 100, 2) for k in KEYS},
                "Piaci maradék (%)": round(L["piaci_maradek"] * 100, 2),
                "Havi maradék átlaga (bp)": round(resid.mean() * 1e4, 2),
                "Havi maradék szórása (bp)": round(resid.std(ddof=1) * 1e4, 2),
                "Havi maradék t-értéke": round(ts, 2),
                "Havi maradék t-értéke (Newey–West)": round(tnw, 2),
                "Havi maradék p-értéke (Newey–West)": round(p, 2),
                "Havi korreláció (modell–piac)": round(float(np.corrcoef(sub["total_return"], sub["piaci_hozam"])[0, 1]), 4),
                "Ellenőrzés: komponensek összege − piaci hozam": L["income_return"] + L["price_return"]
                    + L["piaci_maradek"] - L["piaci_hozam"],
            })
    return pd.DataFrame(rows)


def risk_stats(df: pd.DataFrame) -> dict:
    wealth = (1 + df["total_return"]).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    worst = df["total_return"].idxmin()
    return {
        "havi_szoras": df["total_return"].std(),
        "legrosszabb_honap": df.loc[worst, "total_return"],
        "legrosszabb_honap_datum": df.loc[worst, "date"],
        "max_visszaeses": drawdown.min(),
        "max_visszaeses_datum": df.loc[drawdown.idxmin(), "date"],
        "negativ_honapok": int((df["total_return"] < 0).sum()),
        "csucs": wealth.max() - 1,
        "csucs_datum": df.loc[wealth.idxmax(), "date_to"],
    }


def market_monthly_returns(data: dict) -> dict:
    out = {}
    for name, months in data.items():
        b = BONDS_BY_NAME[name]
        mk = M.load_market(b)
        res = {}
        for d0, m in months.items():
            d1 = m.r.date_to
            a, z = M.market_price_on(mk, d0), M.market_price_on(mk, d1)
            if a is None or z is None:
                continue
            p0 = a[1] + b.accrued_interest(d0)
            p1 = z[1] + b.accrued_interest(d1)
            res[d0] = (p1 + M.cash_received(b, d0, d1)) / p0 - 1
        out[name] = res
    return out


def verify(name: str, spec: dict, df: pd.DataFrame, data: dict, market: dict, bullet_df: pd.DataFrame | None) -> dict:
    checks = {}
    wcols = [c for c in df.columns if c.startswith("suly: ")]
    checks["sulyok_osszege_max_elteres"] = (df[wcols].sum(axis=1) - 1).abs().max()
    checks["legkisebb_suly"] = df[wcols].min().min()
    ids = [
        (df["total_return"] - df["income_return"] - df["price_return"]).abs().max(),
        (df["price_return"] - df["time_return"] - df["yield_curve_return"]).abs().max(),
        (df["time_return"] - df["convergence_return"] - df["roll_return"]).abs().max(),
        (df["yield_curve_return"] - df["shift_return"] - df["twist_return"] - df["butterfly_return"]).abs().max(),
    ]
    checks["azonossagok_max_elteres"] = max(ids)
    value, sim = 100.0, []
    for _, row in df.iterrows():
        units = {n: row[f"suly: {n}"] * value / data[n][row["date"]].r.p0 for n in data if row[f"suly: {n}"]}
        new_value = sum(u * data[n][row["date"]].r.v_new for n, u in units.items())
        sim.append(new_value / value - 1)
        value = new_value
    checks["darabszam_szimulacio_max_elteres"] = np.max(np.abs(np.array(sim) - df["total_return"].values))
    if spec["tipus"] == "barbell" and bullet_df is not None:
        checks["atlagido_elteres_bullettol_max"] = np.abs(df["atlagido"].values - bullet_df["atlagido"].values).max()
    mk, mdl = [], []
    for _, row in df.iterrows():
        d = row["date"]
        held = [n for n in data if row[f"suly: {n}"]]
        if all(d in market[n] for n in held):
            mk.append(sum(row[f"suly: {n}"] * market[n][d] for n in held))
            mdl.append(row["total_return"])
    mk, mdl = np.array(mk), np.array(mdl)
    checks["piaci_honapok"] = len(mk)
    checks["piac_modell_korrelacio"] = np.corrcoef(mk, mdl)[0, 1]
    checks["kumulalt_piaci"] = np.prod(1 + mk) - 1
    checks["kumulalt_modell_ugyanazon_honapokra"] = np.prod(1 + mdl) - 1
    return checks


def _finish(fig, title: str, subtitle: str, fname):
    top = M._chart_titles(fig, title, subtitle)
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(fname, dpi=M.CHART_DPI, bbox_inches="tight")
    plt.close(fig)


def chart_cumulative(results: dict, fname):
    fig, ax = plt.subplots(figsize=CHART_FIGSIZE)
    if SHOW_SUBPERIOD_LINE:
        ax.axvline(SUBPERIOD_SPLIT, color=M.INK, linewidth=0.9, linestyle=":")
        ax.annotate(" 2022. január:\n a második alidőszak kezdete", xy=(SUBPERIOD_SPLIT, 1), xycoords=("data", "axes fraction"),
                    va="top", fontsize=9, color=M.INK)
    for name, res in results.items():
        df = res["df"]
        dates = [df["date"].iloc[0]] + list(df["date_to"])
        wealth = [100.0] + list(100 * (1 + df["total_return"]).cumprod())
        ax.plot(dates, wealth, color=PORTFOLIO_COLORS[name], linewidth=LINEWIDTH,
                label=f"{name}: {wealth[-1] - 100:+.2f}%".replace(".", ","),
                linestyle="--" if PORTFOLIOS[name]["tipus"] == "barbell" else "-")
    ax.axhline(100, color=M.INK, linewidth=0.8)
    ax.set_ylabel("Portfólió értéke (kezdet = 100)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False, fontsize=9)
    fig.autofmt_xdate()
    _finish(fig, "A portfóliók kumulált teljes hozama", f"{WINDOW_START:%Y-%m} – {WINDOW_END:%Y-%m}, havi "
            "újrasúlyozással; a jelmagyarázatban a teljes időszak hozama", fname)


def chart_duration(results: dict, fname):
    fig, ax = plt.subplots(figsize=CHART_FIGSIZE)
    for name, res in results.items():
        df = res["df"]
        is_barbell = PORTFOLIOS[name]["tipus"] == "barbell"
        ax.plot(df["date"], df["atlagido"], color=PORTFOLIO_COLORS[name], linewidth=LINEWIDTH + (0 if is_barbell else 1.5),
                linestyle="--" if is_barbell else "-", label=name, zorder=3 if is_barbell else 2)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Átlagidő (Macaulay, év)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False, fontsize=9)
    fig.autofmt_xdate()
    _finish(fig, "A portfóliók átlagideje", "Piaci értékkel súlyozott Macaulay-átlagidő; a barbell (szaggatott) "
            "átlagideje havonta megegyezik a bulletével", fname)


def chart_components(results: dict, fname):
    comps = ["total_return", *CHART_COMPONENTS]
    names = list(results)
    fig, ax = plt.subplots(figsize=(CHART_FIGSIZE[0], 1.0 + 0.55 * len(comps) * len(names) / 3))
    height = 0.8 / len(names)
    y = np.arange(len(comps))
    for i, name in enumerate(names):
        vals = [results[name]["linked"][k] * 100 for k in comps]
        ax.barh(y + (i - (len(names) - 1) / 2) * height, vals, height=height * 0.9,
                color=PORTFOLIO_COLORS[name], label=name)
    ax.axvline(0, color=M.INK, linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([M.TOTAL_RETURN_LABEL if k == "total_return" else M.chart_label(k) for k in comps])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False, fontsize=9)
    _finish(fig, "A portfóliók hozamkomponensei", f"{WINDOW_START:%Y-%m} – {WINDOW_END:%Y-%m}, Carino-linkelt, %", fname)


def chart_pair_difference(results: dict, fname):
    bullet, barbell = COMPARISON_PAIR
    comps = ["total_return", *CHART_COMPONENTS]
    diffs = [(results[barbell]["linked"][k] - results[bullet]["linked"][k]) * 100 for k in comps]
    fig, ax = plt.subplots(figsize=(CHART_FIGSIZE[0], 5.5))
    y = np.arange(len(comps))
    ax.barh(y, diffs, color=DIFFERENCE_COLOR, height=0.6)
    for yi, v in zip(y, diffs):
        ax.annotate(f"{v:+.2f}".replace(".", ","), xy=(v, yi), xytext=(4 if v >= 0 else -4, 0),
                    textcoords="offset points", ha="left" if v >= 0 else "right", va="center", fontsize=9, color=M.INK)
    ax.axvline(0, color=M.INK, linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([M.TOTAL_RETURN_LABEL if k == "total_return" else M.chart_label(k) for k in comps])
    ax.invert_yaxis()
    lim = max(abs(v) for v in diffs) * 1.3
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("Barbell − bullet (százalékpont)")
    ax.grid(axis="y", visible=False)
    _finish(fig, f"{barbell} kontra {bullet}", "Pozitív érték: a barbell többet hozott az adott komponensből; "
            "azonos átlagidő mellett", fname)


def chart_barbell_weights(results: dict, fname):
    name = COMPARISON_PAIR[1]
    spec, df = PORTFOLIOS[name], results[name]["df"]
    fig, ax = plt.subplots(figsize=(CHART_FIGSIZE[0], 5))
    legs = [spec["rovid"], spec["hosszu"]]
    colors = [M.BOND_COLORS[list(BONDS_BY_NAME).index(n)] for n in legs]
    ax.stackplot(df["date"], *[df[f"suly: {n}"] * 100 for n in legs], labels=legs, colors=colors, alpha=0.85)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Súly a portfólióban (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=9)
    fig.autofmt_xdate()
    _finish(fig, f"A barbell portfólió súlyai: {' + '.join(legs)}",
            f"Havonta úgy választva, hogy az átlagidő megegyezzen a {spec['cel_kotveny']} átlagidejével", fname)


def slug(name: str) -> str:
    tr = str.maketrans("áéíóöőúüűÁÉÍÓÖŐÚÜŰ ,()+", "aeiooouuuAEIOOOUUU_____")
    return "_".join(p for p in name.translate(tr).lower().split("_") if p)


def main() -> None:
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    OUT_DIR.mkdir(exist_ok=True)
    print(f"Kötvényszintű felbontás {WINDOW_START} – {WINDOW_END}:")
    data = bond_months(M.load_curves())
    market = market_monthly_returns(data)

    results = {}
    for name, spec in PORTFOLIOS.items():
        df = build_portfolio(spec, data, market)
        results[name] = {"df": df, "linked": linked(df),
                         "I": linked(df[df["date"] < SUBPERIOD_SPLIT]),
                         "II": linked(df[df["date"] >= SUBPERIOD_SPLIT]),
                         "risk": risk_stats(df)}
        df.rename(columns=CSV_OSZLOPNEVEK).to_csv(OUT_DIR / f"havi_{slug(name)}.csv", index=False)

    bullet_df = results[COMPARISON_PAIR[0]]["df"]
    rows, checks_rows = [], []
    for name, res in results.items():
        df, L = res["df"], res["linked"]
        rows.append({
            "Portfólió": name,
            "Átlagidő kezdet (év)": round(df["atlagido"].iloc[0], 2),
            "Átlagidő átlag (év)": round(df["atlagido"].mean(), 2),
            "Konvexitás kezdet": round(df["konvexitas"].iloc[0], 1),
            "YTM kezdet (%)": round(df["ytm"].iloc[0] * 100, 2),
            "Teljes hozam (%)": round(L["total_return"] * 100, 2),
            **{f"{LABELS[k]} (%)": round(L[k] * 100, 2) for k in KEYS},
            f"Teljes hozam {WINDOW_START:%Y-%m}–{SUBPERIOD_SPLIT:%Y-%m} (%)": round(res["I"]["total_return"] * 100, 2),
            f"Teljes hozam {SUBPERIOD_SPLIT:%Y-%m}–{WINDOW_END:%Y-%m} (%)": round(res["II"]["total_return"] * 100, 2),
            "Havi szórás (%)": round(res["risk"]["havi_szoras"] * 100, 2),
            "Legrosszabb hónap (%)": round(res["risk"]["legrosszabb_honap"] * 100, 2),
            "Legrosszabb hónap": res["risk"]["legrosszabb_honap_datum"],
            "Max. visszaesés (%)": round(res["risk"]["max_visszaeses"] * 100, 2),
            "Negatív hónapok": res["risk"]["negativ_honapok"],
            "Legmagasabb kumulált hozam (%)": round(res["risk"]["csucs"] * 100, 2),
            "Legmagasabb kumulált hozam időpontja": res["risk"]["csucs_datum"],
        })
        c = verify(name, PORTFOLIOS[name], df, data, market, bullet_df)
        checks_rows.append({"Portfólió": name, **c})

    summary = pd.DataFrame(rows)
    checks = pd.DataFrame(checks_rows)
    summary.to_csv(OUT_DIR / "portfolio_osszefoglalo.csv", index=False)
    checks.to_csv(OUT_DIR / "ellenorzesek.csv", index=False)

    single = {b.short_name: {"df": build_portfolio({"tipus": "fix", "sulyok": {b.short_name: 1}}, data, market)}
              for b in M.BONDS}
    risk = risk_return_table(results)
    robust = robustness_table(results)
    resid = market_residual_table(results, single)
    risk.to_csv(OUT_DIR / "hozam_kockazat_szignifikancia.csv", index=False)
    robust.to_csv(OUT_DIR / "robusztussag_gorbetenyezok.csv", index=False)
    resid.to_csv(OUT_DIR / "piaci_maradek.csv", index=False)
    bond_window_table(single).to_csv(OUT_DIR / "kotvenyek_kozos_idoablak.csv", index_label="Komponens (%)")
    benchmark_diff_table(results).to_csv(OUT_DIR / "elteres_a_benchmarktol.csv", index_label="Komponens (százalékpont)")
    comparison_table(results).to_csv(OUT_DIR / "bullet_barbell_kulonbseg.csv",
                                     index_label="Hatás (barbell − bullet, százalékpont)")

    bul, bar = (results[n]["df"] for n in COMPARISON_PAIR)
    ref = next(iter(data))
    level = np.array([data[ref][d].r.level_change for d in bul["date"]])
    shift_diff = bar["shift_return"].values - bul["shift_return"].values
    conv = {
        "Szinthatás-különbség (barbell − bullet) és a szintváltozás² korrelációja": np.corrcoef(shift_diff, level ** 2)[0, 1],
        "A szinthatás havi korrelációja (barbell vs. bullet)": np.corrcoef(bar["shift_return"], bul["shift_return"])[0, 1],
        "Hónapok aránya, ahol a barbell szinthatása nagyobb (|Δszint| > 10 bp)":
            float(np.mean(shift_diff[np.abs(level) > 0.001] > 0)),
        "Szinthatás-különbség és a (konvexitáskülönbség × szintváltozás²) korrelációja":
            np.corrcoef(shift_diff, (bar["konvexitas"].values - bul["konvexitas"].values) * level ** 2)[0, 1],
        "Átlagos YTM-különbség (bullet − barbell, bp)": float((bul["ytm"] - bar["ytm"]).mean() * 1e4),
        "Bullet konvexitása az időablak elején": bul["konvexitas"].iloc[0],
        "Bullet konvexitása az időablak végén": bul["konvexitas"].iloc[-1],
        "Barbell konvexitása az időablak elején": bar["konvexitas"].iloc[0],
        "Barbell konvexitása az időablak végén": bar["konvexitas"].iloc[-1],
        "Barbell: a rövid kötvény súlya az időablak elején": bar[f"suly: {PORTFOLIOS[COMPARISON_PAIR[1]]['rovid']}"].iloc[0],
        "Barbell: a rövid kötvény súlya az időablak végén": bar[f"suly: {PORTFOLIOS[COMPARISON_PAIR[1]]['rovid']}"].iloc[-1],
    }
    pd.DataFrame({"Mutató": list(conv), "Érték": [round(float(v), 4) for v in conv.values()]}).to_csv(
        OUT_DIR / "bullet_barbell_konvexitas.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print("\n" + "=" * 100 + "\nÖSSZEFOGLALÓ\n" + "=" * 100)
    print(summary.T.to_string(header=False))
    print("\n" + "=" * 100 + "\nELLENŐRZÉSEK\n" + "=" * 100)
    print(checks.T.to_string(header=False))
    print("\nBullet vs. barbell – konvexitás:")
    for k, v in conv.items():
        print(f"  {k}: {v:.4f}")
    print("\n" + "=" * 100 + "\nHOZAM, KOCKÁZAT, SZIGNIFIKANCIA\n" + "=" * 100)
    print(risk.to_string(index=False))
    print("\n" + "=" * 100 + "\nROBUSZTUSSÁG: GÖRBETÉNYEZŐK KÉT DEFINÍCIÓVAL (Carino-linkelt, %)\n" + "=" * 100)
    print(robust.T.to_string(header=False))
    print("\n" + "=" * 100 + "\nFELBONTÁS A PIACI HOZAMRA (modellkomponensek + piaci maradék)\n" + "=" * 100)
    print(resid.T.to_string(header=False))

    if CHARTS_ENABLED["kumulalt_hozam"]:
        chart_cumulative(results, OUT_DIR / "kumulalt_hozam.png")
    if CHARTS_ENABLED["atlagido"]:
        chart_duration(results, OUT_DIR / "atlagido.png")
    if CHARTS_ENABLED["komponensek"]:
        chart_components(results, OUT_DIR / "komponensek.png")
    if CHARTS_ENABLED["bullet_vs_barbell"]:
        chart_pair_difference(results, OUT_DIR / "bullet_vs_barbell.png")
    if CHARTS_ENABLED["barbell_sulyok"]:
        chart_barbell_weights(results, OUT_DIR / "barbell_sulyok.png")
    print(f"\nKimenetek: {OUT_DIR.relative_to(M.SCRIPT_DIR)}/")


WINDOW_START = date(2014, 10, 1)
WINDOW_END = date(2024, 8, 1)
SUBPERIOD_SPLIT = date(2022, 1, 3)

PORTFOLIOS = {
    "Egyenlő súlyú": {"tipus": "fix", "sulyok": {
        "Bund 1% 2024": 20, "Bund 5,5% 2031": 20, "Bund 4,75% 2034": 20, "Bund 4,25% 2039": 20, "Bund 2,5% 2044": 20}},
    "Rövid-súlyozott": {"tipus": "fix", "sulyok": {
        "Bund 1% 2024": 40, "Bund 5,5% 2031": 30, "Bund 4,75% 2034": 15, "Bund 4,25% 2039": 10, "Bund 2,5% 2044": 5}},
    "Hosszú-súlyozott": {"tipus": "fix", "sulyok": {
        "Bund 1% 2024": 5, "Bund 5,5% 2031": 10, "Bund 4,75% 2034": 15, "Bund 4,25% 2039": 30, "Bund 2,5% 2044": 40}},
    "Bullet (2034)": {"tipus": "fix", "sulyok": {
        "Bund 4,75% 2034": 100}},
    "Barbell (2024 + 2044)": {"tipus": "barbell",
        "rovid": "Bund 1% 2024", "hosszu": "Bund 2,5% 2044",
        "cel_kotveny": "Bund 4,75% 2034"},
}
COMPARISON_PAIR = ("Bullet (2034)", "Barbell (2024 + 2044)")
BENCHMARK = "Egyenlő súlyú"
NEWEY_WEST_LAG = 3

CHARTS_ENABLED = {
    "kumulalt_hozam": True,
    "atlagido": True,
    "komponensek": True,
    "bullet_vs_barbell": True,
    "barbell_sulyok": True,
}
CHART_COMPONENTS = ["income_return", "convergence_return", "roll_return",
                    "shift_return", "twist_return", "butterfly_return"]
PORTFOLIO_COLORS = {
    "Egyenlő súlyú": "#4a3aa7",
    "Rövid-súlyozott": "#1baf7a",
    "Hosszú-súlyozott": "#eda100",
    "Bullet (2034)": "#2a78d6",
    "Barbell (2024 + 2044)": "#eb6834",
}
DIFFERENCE_COLOR = "#4a3aa7"
CHART_FIGSIZE = (11, 6.5)
LINEWIDTH = 2
SHOW_SUBPERIOD_LINE = True


if __name__ == "__main__":
    main()
