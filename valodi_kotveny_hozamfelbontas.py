from __future__ import annotations

import csv
import math
import sys
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


SCRIPT_DIR = Path(__file__).resolve().parent
CSV_PATH = SCRIPT_DIR / "nemet_hozamgorbe.csv"
MARKET_DIR = SCRIPT_DIR / "piaci_adatok"
OUT_DIR = SCRIPT_DIR / "eredmenyek_valodi_kotvenyek"

DATA_END = date(2026, 9, 30)

FACTOR_MATURITIES = tuple(range(1, 31))
TOL = 1e-9
YEAR_DAYS = 365.25


def _add_years(d: date, k: int) -> date:
    return date(d.year + k, d.month, d.day)


@dataclass
class RealBond:
    isin: str
    short_name: str
    name: str
    country: str
    coupon_rate: float
    dated_date: date
    first_coupon_date: date
    maturity_date: date
    issuance_date: date
    issuance_volume_bn_eur: float
    source_url: str
    market_file: str
    face: float = 100.0

    @property
    def annual_coupon(self) -> float:
        return self.coupon_rate * self.face

    def _next_anchor(self, x: date) -> date:
        d = date(x.year, self.maturity_date.month, self.maturity_date.day)
        return d if d > x else _add_years(d, 1)

    def icma_fraction(self, a: date, b: date) -> float:
        total, cur = 0.0, a
        while cur < b:
            end = self._next_anchor(cur)
            start = _add_years(end, -1)
            seg_end = min(end, b)
            total += (seg_end - cur).days / (end - start).days
            cur = seg_end
        return total

    def cashflows(self) -> list[tuple[date, float]]:
        out, d, i = [], self.first_coupon_date, 0
        while d <= self.maturity_date:
            amt = (self.annual_coupon * self.icma_fraction(self.dated_date, d) if i == 0
                   else self.annual_coupon)
            if d == self.maturity_date:
                amt += self.face
            out.append((d, amt))
            d, i = _add_years(d, 1), i + 1
        assert out[-1][0] == self.maturity_date, "a kuponnaptar nem a lejaratra fut ki"
        return out

    def accrued_interest(self, asof: date) -> float:
        past = [d for d, _ in self.cashflows() if d <= asof]
        last = past[-1] if past else self.dated_date
        return self.annual_coupon * self.icma_fraction(last, asof)


BONDS = [
    RealBond(
        isin="DE0001102366", short_name="Bund 1% 2024",
        name="1.00% Federal bond 2014 (2024)", country="Németország",
        coupon_rate=0.01, dated_date=date(2014, 8, 15), first_coupon_date=date(2015, 8, 15),
        maturity_date=date(2024, 8, 15), issuance_date=date(2014, 9, 10), issuance_volume_bn_eur=22.5,
        source_url="https://www.deutsche-finanzagentur.de/en/federal-securities/factsheet/isin/DE0001102366",
        market_file="DE0001102366_napi_arfolyam.csv",
    ),
    RealBond(
        isin="DE0001135176", short_name="Bund 5,5% 2031",
        name="5.50% Federal bond 2000 (2031)", country="Németország",
        coupon_rate=0.055, dated_date=date(2000, 10, 27), first_coupon_date=date(2002, 1, 4),
        maturity_date=date(2031, 1, 4), issuance_date=date(2000, 10, 25), issuance_volume_bn_eur=21.5,
        source_url="https://www.deutsche-finanzagentur.de/en/federal-securities/factsheet/isin/DE0001135176",
        market_file="DE0001135176_napi_arfolyam.csv",
    ),
    RealBond(
        isin="DE0001135226", short_name="Bund 4,75% 2034",
        name="4.75% Federal bond 2003 (2034)", country="Németország",
        coupon_rate=0.0475, dated_date=date(2003, 1, 31), first_coupon_date=date(2004, 7, 4),
        maturity_date=date(2034, 7, 4), issuance_date=date(2003, 1, 29), issuance_volume_bn_eur=24.5,
        source_url="https://www.deutsche-finanzagentur.de/en/federal-securities/factsheet/isin/DE0001135226",
        market_file="DE0001135226_napi_arfolyam.csv",
    ),
    RealBond(
        isin="DE0001135325", short_name="Bund 4,25% 2039",
        name="4.25% Federal bond 2007 (2039)", country="Németország",
        coupon_rate=0.0425, dated_date=date(2007, 1, 26), first_coupon_date=date(2008, 7, 4),
        maturity_date=date(2039, 7, 4), issuance_date=date(2007, 1, 24), issuance_volume_bn_eur=19.25,
        source_url="https://www.deutsche-finanzagentur.de/en/federal-securities/factsheet/isin/DE0001135325",
        market_file="DE0001135325_napi_arfolyam.csv",
    ),
    RealBond(
        isin="DE0001135481", short_name="Bund 2,5% 2044",
        name="2.50% Federal bond 2012 (2044)", country="Németország",
        coupon_rate=0.025, dated_date=date(2012, 4, 27), first_coupon_date=date(2013, 7, 4),
        maturity_date=date(2044, 7, 4), issuance_date=date(2012, 4, 25), issuance_volume_bn_eur=34.5,
        source_url="https://www.deutsche-finanzagentur.de/en/federal-securities/factsheet/isin/DE0001135481",
        market_file="DE0001135481_napi_arfolyam.csv",
    ),
]


SVENSSON_PARAMS = ("beta0", "beta1", "beta2", "beta3", "tau1", "tau2")


def svensson_annual_pct(params: tuple, m: float) -> float:
    b0, b1, b2, b3, t1, t2 = params
    m = max(m, 1e-9)
    x1, x2 = m / t1, m / t2
    g1 = -math.expm1(-x1) / x1
    g2 = -math.expm1(-x2) / x2
    return b0 + b1 * g1 + b2 * (g1 - math.exp(-x1)) + b3 * (g2 - math.exp(-x2))


@dataclass(frozen=True)
class YieldCurve:
    asof: date
    params: tuple | None = None
    flat_rate: float = 0.0
    level: float = 0.0
    twist_slope: float = 0.0
    curvature: float = 0.0

    def spot(self, m: float) -> float:
        base = self.flat_rate if self.params is None else math.log1p(svensson_annual_pct(self.params, m) / 100)
        x = factor_x(m)
        return base + self.level + self.twist_slope * x + self.curvature * (x * x - X2_MEAN)

    def discount_factor(self, t: float) -> float:
        return 1.0 if t <= 0 else math.exp(-self.spot(t) * t)


def factor_x(m: float) -> float:
    w = min(max((m - FACTOR_MATURITIES[0]) / (FACTOR_MATURITIES[-1] - FACTOR_MATURITIES[0]), 0.0), 1.0)
    return 2 * w - 1


X2_MEAN = sum(factor_x(m) ** 2 for m in FACTOR_MATURITIES) / len(FACTOR_MATURITIES)


def flat_curve(y: float, asof: date) -> YieldCurve:
    return YieldCurve(asof=asof, flat_rate=y)


def shifted_curve(base: YieldCurve, level: float = 0.0, twist_slope: float = 0.0, curvature: float = 0.0) -> YieldCurve:
    return replace(base, level=base.level + level, twist_slope=base.twist_slope + twist_slope,
                   curvature=base.curvature + curvature)


def years_between(a: date, b: date) -> float:
    return (b - a).days / YEAR_DAYS


def pv_remaining(curve: YieldCurve, bond: RealBond, asof: date) -> float:
    return sum(a * curve.discount_factor(years_between(asof, d)) for d, a in bond.cashflows() if d > asof)


def cash_received(bond: RealBond, t0: date, t1: date) -> float:
    return sum(a for d, a in bond.cashflows() if t0 < d <= t1)


def value_at(curve: YieldCurve, bond: RealBond, t0: date, t1: date) -> float:
    return pv_remaining(curve, bond, t1) + cash_received(bond, t0, t1)


def continuous_ytm(bond: RealBond, asof: date, dirty_price: float) -> float:
    lo, hi = -0.10, 0.20
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if pv_remaining(flat_curve(mid, asof), bond, asof) > dirty_price:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def macaulay_duration(bond: RealBond, asof: date, y_cont: float) -> float:
    pvs = [(years_between(asof, d), a * math.exp(-y_cont * years_between(asof, d)))
           for d, a in bond.cashflows() if d > asof]
    return sum(t * v for t, v in pvs) / sum(v for _, v in pvs)


def effective_duration(curve: YieldCurve, bond: RealBond, asof: date, h: float = 1e-4) -> float:
    up = pv_remaining(shifted_curve(curve, level=h), bond, asof)
    dn = pv_remaining(shifted_curve(curve, level=-h), bond, asof)
    return -(up - dn) / (2 * h * pv_remaining(curve, bond, asof))


COMPONENTS = [
    ("income_return", "Kamatjövedelem", "időarányos kuponjövedelem (kupon × Δt / P0)"),
    ("price_return", "Árfolyamváltozásból eredő hozam", "= időhatás + hozamgörbe-változásból eredő hozam"),
    ("time_return", "Időhatás", "változatlan görbe mellett, pusztán az idő múlásából"),
    ("convergence_return", "Konvergencia-hozam", "a névértékhez való közeledés (pull to par): sík görbe a kötvény saját YTM-jén"),
    ("roll_return", "Legördülési hozam", "legördülés a (nem sík) hozamgörbén (roll-down)"),
    ("yield_curve_return", "Hozamgörbe-változásból eredő hozam", "= szinthatás + meredekséghatás + görbülethatás"),
    ("shift_return", "Szinthatás (shift)", "párhuzamos szinteltolódás (az 1–30 éves változások átlaga)"),
    ("twist_return", "Meredekséghatás (twist)", "a görbe meredekségének változása (30 éves − 1 éves pont)"),
    ("butterfly_return", "Görbülethatás (butterfly)", "a görbe görbületének változása (maradék)"),
]


def chart_label(key: str) -> str:
    return CHART_LABELS.get(key, next(label for k, label, _ in COMPONENTS if k == key))


@dataclass
class Decomposition:
    date_from: date
    date_to: date
    dt: float
    remaining_years: float
    p0: float
    v_new: float
    coupon_paid: float
    ytm_cont: float
    level_change: float
    duration: float
    total_return: float
    income_return: float
    price_return: float
    time_return: float
    yield_curve_return: float
    convergence_return: float
    roll_return: float
    shift_return: float
    twist_return: float
    butterfly_return: float

    def identities(self) -> tuple[bool, bool, bool, bool]:
        return (
            abs(self.total_return - (self.income_return + self.price_return)) < TOL,
            abs(self.price_return - (self.time_return + self.yield_curve_return)) < TOL,
            abs(self.time_return - (self.convergence_return + self.roll_return)) < TOL,
            abs(self.yield_curve_return - (self.shift_return + self.twist_return + self.butterfly_return)) < TOL,
        )


def decompose(curve_from: YieldCurve, curve_to: YieldCurve, bond: RealBond) -> Decomposition:
    t0, t1 = curve_from.asof, curve_to.asof
    k_months = (t1.year - t0.year) * 12 + (t1.month - t0.month)
    dt = k_months / 12.0
    c = bond.annual_coupon

    p0 = pv_remaining(curve_from, bond, t0)
    v_new = value_at(curve_to, bond, t0, t1)
    v_old = value_at(curve_from, bond, t0, t1)

    income = c * dt / p0
    total = (v_new - p0) / p0
    price = total - income
    time_ = (v_old - c * dt - p0) / p0
    ycr = (v_new - v_old) / p0

    y_star = continuous_ytm(bond, t0, p0)
    v_flat = value_at(flat_curve(y_star, t0), bond, t0, t1)
    convergence = (v_flat - c * dt - p0) / p0
    roll = (v_old - v_flat) / p0

    delta = {m: curve_to.spot(m) - curve_from.spot(m) for m in FACTOR_MATURITIES}
    level = sum(delta.values()) / len(delta)
    twist_slope = (delta[FACTOR_MATURITIES[-1]] - delta[FACTOR_MATURITIES[0]]) / 2.0
    v_shift = value_at(shifted_curve(curve_from, level=level), bond, t0, t1)
    v_shift_twist = value_at(shifted_curve(curve_from, level=level, twist_slope=twist_slope), bond, t0, t1)

    return Decomposition(
        date_from=t0, date_to=t1, dt=dt, remaining_years=years_between(t0, bond.maturity_date),
        p0=p0, v_new=v_new, coupon_paid=cash_received(bond, t0, t1), ytm_cont=y_star,
        level_change=level, duration=effective_duration(curve_from, bond, t1),
        total_return=total, income_return=income, price_return=price, time_return=time_,
        yield_curve_return=ycr, convergence_return=convergence, roll_return=roll,
        shift_return=(v_shift - v_old) / p0, twist_return=(v_shift_twist - v_shift) / p0,
        butterfly_return=(v_new - v_shift_twist) / p0,
    )


def curve_factors_polynomial(curve_from: YieldCurve, curve_to: YieldCurve, bond: RealBond) -> dict:
    t0, t1 = curve_from.asof, curve_to.asof
    xs = np.array([factor_x(m) for m in FACTOR_MATURITIES])
    X = np.column_stack([np.ones_like(xs), xs, xs ** 2 - X2_MEAN])
    dz = np.array([curve_to.spot(m) - curve_from.spot(m) for m in FACTOR_MATURITIES])
    a, b, c = np.linalg.lstsq(X, dz, rcond=None)[0]
    p0 = pv_remaining(curve_from, bond, t0)
    v_old = value_at(curve_from, bond, t0, t1)
    v_new = value_at(curve_to, bond, t0, t1)
    v1 = value_at(shifted_curve(curve_from, level=a), bond, t0, t1)
    v2 = value_at(shifted_curve(curve_from, level=a, twist_slope=b), bond, t0, t1)
    v3 = value_at(shifted_curve(curve_from, level=a, twist_slope=b, curvature=c), bond, t0, t1)
    return {"shift": (v1 - v_old) / p0, "twist": (v2 - v1) / p0,
            "curvature": (v3 - v2) / p0, "residual": (v_new - v3) / p0}


def carino_link(monthly: list[Decomposition]) -> dict:
    total = math.prod(1.0 + r.total_return for r in monthly) - 1.0
    K = math.log(1.0 + total) / total if abs(total) > 1e-14 else 1.0
    out = {key: 0.0 for key, _, _ in COMPONENTS}
    for r in monthly:
        k_t = math.log(1.0 + r.total_return) / r.total_return if abs(r.total_return) > 1e-14 else 1.0
        for key in out:
            out[key] += getattr(r, key) * k_t / K
    out["total_return"] = total
    return out


def load_curves() -> list[YieldCurve]:
    curves = []
    with open(CSV_PATH, newline="") as f:
        for row in csv.DictReader(f):
            curves.append(YieldCurve(
                asof=datetime.strptime(row["date"], "%Y-%m-%d").date(),
                params=tuple(float(row[k]) for k in SVENSSON_PARAMS),
            ))
    return sorted((c for c in curves if c.asof <= DATA_END), key=lambda c: c.asof)


def load_market(bond: RealBond):
    path = MARKET_DIR / bond.market_file
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df[df["clean_price"] > 0].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df = df[df["date"] <= DATA_END]
    return df[["date", "clean_price", "yield_pct"]]


def market_price_on(market: pd.DataFrame, asof: date, max_gap_days: int = 7):
    sub = market[(market["date"] <= asof) & (market["date"] > asof - timedelta(days=max_gap_days))]
    if sub.empty:
        return None
    row = sub.iloc[-1]
    return row["date"], float(row["clean_price"]), float(row["yield_pct"])


def annual_ytm_from_cont(y: float) -> float:
    return math.exp(y) - 1.0


def _chart_titles(fig, title: str, subtitle: str) -> float:
    if not CHART_TITLES:
        return 1.0
    h = fig.get_figheight()
    fig.suptitle(title, fontsize=13, fontweight="bold", x=0.02, y=1.0, ha="left", va="top")
    fig.text(0.02, 1 - 0.36 / h, subtitle, fontsize=10, color=INK, ha="left", va="top")
    return 1 - 0.62 / h


def _fmt_pct(ax, decimals=2):
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.{decimals}f}%".replace(".", ",")))


def _draw_price_panel(ax, path_dates, model_clean, market):
    ax.plot(path_dates, model_clean, color=MODEL_COLOR, linewidth=2,
            label="Modell (Bundesbank-görbéből számolt) nettó ár")
    if market is not None:
        ax.plot(market["date"], market["clean_price"], color=MARKET_COLOR, linewidth=1.2, alpha=0.9,
                label="Piaci nettó ár (Bundesbank referenciaár)")
    ax.axhline(100, color=INK, linewidth=0.8, linestyle=":")
    ax.set_ylabel("Árfolyam\n(100 = névérték)")
    ax.legend(loc="best", frameon=False, fontsize=9)


def _set_comparison_title(ax, label, comp_vals, total_vals, show_linked=True):
    title = f"{label}, {TOTAL_RETURN_LABEL.lower()} és spot hozam havonta"
    if show_linked:
        tr = np.array(total_vals) / 100
        total_linked = float(np.prod(1 + tr) - 1)
        K = math.log1p(total_linked) / total_linked if abs(total_linked) > 1e-14 else 1.0
        k = np.array([math.log1p(r) / r if abs(r) > 1e-14 else 1.0 for r in tr])
        comp_linked = float(np.sum(np.array(comp_vals) / 100 * k) / K)
        title += (f"\nA teljes időszakra (Carino-linkelt): {label.lower()} {comp_linked * 100:+.2f}%, "
                  f"{TOTAL_RETURN_LABEL.lower()} {total_linked * 100:+.2f}%").replace(".", ",")
    ax.set_title(title, loc="left", fontsize=10, color=INK)


def _draw_return_comparison_panel(ax_left, dates, comp_vals, total_vals, spot_vals, label,
                                  single_axis=False, show_linked=True):
    if single_axis:
        ax_left.plot(dates, comp_vals, color=BAR_COLOR, linewidth=2, marker="o", markersize=3.5,
                     label=f"{label} (havi)")
        ax_left.plot(dates, total_vals, color=TOTAL_RETURN_COLOR, linewidth=1.8,
                     label=f"{TOTAL_RETURN_LABEL} (havi)")
        ax_left.plot(dates, spot_vals, color=SPOT_COLOR, linewidth=1.8, linestyle="--", label="Spot hozam")
        ax_left.axhline(0, color=INK, linewidth=0.6)
        ax_left.set_ylabel("Hozam (%)")
        _fmt_pct(ax_left, 2)
        ax_left.legend(loc="best", frameon=False, fontsize=9)
        _set_comparison_title(ax_left, label, comp_vals, total_vals, show_linked)
        return

    if COMPONENT_CHART_TYPE == "vonal":
        line_comp, = ax_left.plot(dates, comp_vals, color=BAR_COLOR, linewidth=2,
                                   marker="o", markersize=3.5, label=f"{label} (bal tengely)")
    else:
        ax_left.bar(dates, comp_vals, width=22, color=BAR_COLOR, edgecolor="white",
                    linewidth=0.5, alpha=0.85, label=f"{label} (bal tengely)")
        line_comp = None
    ax_left.axhline(0, color=BAR_COLOR, linewidth=0.7, linestyle=":")
    ax_left.set_ylabel(f"{label} (havi, %)\n[BAL tengely]", color=BAR_COLOR)
    ax_left.tick_params(axis="y", labelcolor=BAR_COLOR)
    _fmt_pct(ax_left, 2)

    ax_right = ax_left.twinx()
    line_total, = ax_right.plot(dates, total_vals, color=TOTAL_RETURN_COLOR, linewidth=1.8,
                                 label=f"{TOTAL_RETURN_LABEL} (havi, jobb tengely)")
    line_spot, = ax_right.plot(dates, spot_vals, color=SPOT_COLOR, linewidth=1.8, linestyle="--",
                                label="Spot hozam (jobb tengely)")
    ax_right.axhline(0, color=INK, linewidth=0.6)
    ax_right.set_ylabel(f"{TOTAL_RETURN_LABEL} / Spot hozam (%)\n[JOBB tengely]", color=INK)
    ax_right.grid(False)
    _fmt_pct(ax_right, 2)

    handles = ([line_comp] if line_comp is not None else []) + [line_total, line_spot]
    handle_labels = [h.get_label() for h in handles]
    if line_comp is None:
        bars_handle, bars_label = ax_left.get_legend_handles_labels()
        handles = bars_handle + [line_total, line_spot]
        handle_labels = bars_label + [line_total.get_label(), line_spot.get_label()]
    ax_left.legend(handles, handle_labels, loc="best", frameon=False, fontsize=9)

    _set_comparison_title(ax_left, label, comp_vals, total_vals, show_linked)


def component_chart(bond, monthly, key, label, desc, path_dates, model_clean, spot_path, market, fname,
                    single_axis=False, show_linked=True):
    panels = []
    if COMPONENT_PANELS["ar"]:
        panels.append("ar")
    if COMPONENT_PANELS["hozamok"]:
        panels.append("hozamok")
    if not panels:
        return

    height_ratios = [PANEL_HEIGHT_RATIOS[p] for p in panels]
    fig_height = COMPONENT_PANEL_HEIGHT_UNIT * sum(height_ratios)
    fig, axes = plt.subplots(len(panels), 1, figsize=(COMPONENT_FIGURE_WIDTH, fig_height), sharex=True,
                              gridspec_kw={"height_ratios": height_ratios})
    axes = [axes] if len(panels) == 1 else list(axes)

    dates = [r.date_from for r in monthly]
    comp_vals = [getattr(r, key) * 100 for r in monthly]
    total_vals = [r.total_return * 100 for r in monthly]
    spot_by_date = dict(zip(path_dates, spot_path))
    spot_vals = [spot_by_date[d] * 100 for d in dates]

    for ax, p in zip(axes, panels):
        if p == "ar":
            _draw_price_panel(ax, path_dates, model_clean, market)
        else:
            _draw_return_comparison_panel(ax, dates, comp_vals, total_vals, spot_vals, label,
                                          single_axis=single_axis, show_linked=show_linked)

    top = _chart_titles(fig, f"{bond.short_name} ({bond.isin}) – {label}", desc)
    fig.autofmt_xdate()
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(fname, dpi=CHART_DPI)
    plt.close(fig)


def validation_chart(bond, val_df, market, path_dates, model_clean, fname):
    panels = []
    if VALIDATION_PANELS["ar"]:
        panels.append("ar")
    if VALIDATION_PANELS["hozamfelar"]:
        panels.append("hozamfelar")
    if not panels:
        return

    height_ratios = [PANEL_HEIGHT_RATIOS[p] for p in panels]
    fig_height = COMPONENT_PANEL_HEIGHT_UNIT * sum(height_ratios)
    fig, axes = plt.subplots(len(panels), 1, figsize=(COMPONENT_FIGURE_WIDTH, fig_height), sharex=True,
                              gridspec_kw={"height_ratios": height_ratios})
    axes = [axes] if len(panels) == 1 else list(axes)

    for ax, p in zip(axes, panels):
        if p == "ar":
            _draw_price_panel(ax, path_dates, model_clean, market)
        else:
            ax.plot(val_df["date"], val_df["spread_bp"], color=SPOT_COLOR, linewidth=1.8)
            ax.axhline(0, color=INK, linewidth=0.9)
            ax.set_ylabel("Piaci YTM − modell YTM\n(bázispont)")

    top = _chart_titles(fig, f"{bond.short_name} ({bond.isin}) – modell vs. piac",
                        "A különbség a kötvény saját felára/diszkontja a Bundesbank német állampapír-hozamgörbéjéhez képest")
    fig.autofmt_xdate()
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(fname, dpi=CHART_DPI)
    plt.close(fig)


def duration_chart(paths: dict, fname):
    fig, ax = plt.subplots(figsize=DURATION_FIGSIZE)
    start = max(d[0] for d, _ in paths.values())
    end = min(d[-1] for d, _ in paths.values())
    if DURATION_SHOW_COMMON_WINDOW and start < end:
        ax.axvspan(start, end, color=COMMON_WINDOW_COLOR, zorder=0,
                   label=f"Mind az {len(paths)} kötvény forgalomban ({start:%Y-%m} – {end:%Y-%m})")
    for i, (name, (dates, durs)) in enumerate(paths.items()):
        ax.plot(dates, durs, color=BOND_COLORS[i], linewidth=DURATION_LINEWIDTH, label=name)
        ax.annotate(name, xy=(dates[-1], durs[-1]), xytext=(4, 6), textcoords="offset points",
                    fontsize=9, color=INK, va="bottom")
    ax.set_xlim(right=max(d[-1] for d, _ in paths.values()) + timedelta(days=DURATION_LABEL_SPACE_DAYS))
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Átlagidő (Macaulay-duráció, év)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, fontsize=9)
    top = _chart_titles(fig, "A vizsgált német szövetségi kötvények átlagideje",
                        "Macaulay-féle átlagidő: a hátralévő pénzáramlások időpontjainak jelenértékkel súlyozott "
                        "átlaga (a kötvény saját lejáratig számított hozamával)")
    fig.autofmt_xdate()
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(fname, dpi=CHART_DPI, bbox_inches="tight")
    plt.close(fig)


def print_section(title: str) -> None:
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def analyse_bond(bond: RealBond, all_curves: list[YieldCurve]) -> dict:
    curves = [c for c in all_curves if bond.issuance_date <= c.asof < bond.maturity_date]
    monthly = [decompose(curves[i], curves[i + 1], bond) for i in range(len(curves) - 1)]
    out_dir = OUT_DIR / bond.isin
    out_dir.mkdir(parents=True, exist_ok=True)

    print_section(f"{bond.short_name} – {bond.name} ({bond.country}), ISIN {bond.isin}")
    first_cf = bond.cashflows()[0]
    print(f"Kupon {bond.coupon_rate*100:.2f}% évente | kamatozás {bond.dated_date} | első kupon {first_cf[0]} "
          f"({first_cf[1]:.4f}) | lejárat {bond.maturity_date} | első aukció {bond.issuance_date} "
          f"| {bond.issuance_volume_bn_eur:.1f} Mrd EUR")
    print(f"Forrás: {bond.source_url}")
    print(f"Vizsgált időszak: {curves[0].asof} – {curves[-1].asof} ({len(monthly)} hónap)")

    ids = np.array([r.identities() for r in monthly])
    print("\n[1] Számviteli azonosságok (minden hónapban, tolerancia 1e-9):")
    for j, name in enumerate(["Teljes hozam = kamatjövedelem + árfolyamhozam",
                              "Árfolyamhozam = időhatás + hozamgörbe-hatás",
                              "Időhatás = konvergencia + legördülés",
                              "Hozamgörbe-hatás = szint + meredekség + görbület"]):
        print(f"    {name:50s}: {ids[:, j].sum()}/{len(monthly)} OK")
    id_dev = max(max(abs(r.total_return - r.income_return - r.price_return),
                     abs(r.price_return - r.time_return - r.yield_curve_return),
                     abs(r.time_return - r.convergence_return - r.roll_return),
                     abs(r.yield_curve_return - r.shift_return - r.twist_return - r.butterfly_return))
                 for r in monthly)
    checks = {"Kötvény": bond.short_name, "Időszak": f"{curves[0].asof:%Y-%m} – {curves[-1].asof:%Y-%m}",
              "Hónap": len(monthly),
              "Azonosságok: teljesülő hónapok": f"{int(ids.all(axis=1).sum())}/{len(monthly)}",
              "Azonosságok: legnagyobb eltérés": id_dev}

    shift = np.array([r.shift_return for r in monthly])
    approx = np.array([-r.duration * r.level_change * (r.v_new - r.yield_curve_return * r.p0 - r.coupon_paid) / r.p0
                       for r in monthly])
    corr = np.corrcoef(shift, approx)[0, 1]
    print("\n[2] Független közelítés: szinthatás ≈ −(effektív duráció) × (átlagos hozamváltozás)")
    print(f"    korreláció = {corr:.5f} | legnagyobb eltérés = {np.max(np.abs(shift - approx))*1e4:.2f} bp "
          f"(ez a konvexitás, a pontos érték mindig kicsit nagyobb)")
    checks["Szinthatás és −D·Δszint korrelációja"] = round(corr, 5)
    checks["Szinthatás: legnagyobb eltérés a közelítéstől (bp)"] = round(float(np.max(np.abs(shift - approx))) * 1e4, 2)

    conv_err = []
    for r in monthly:
        y, t0, t1 = r.ytm_cont, r.date_from, r.date_to
        recv = [(d, a) for d, a in bond.cashflows() if t0 < d <= t1]
        pv_t1 = math.exp(y * years_between(t0, t1)) * (r.p0 - sum(a * math.exp(-y * years_between(t0, d)) for d, a in recv))
        closed = (pv_t1 + sum(a for _, a in recv) - bond.annual_coupon * r.dt - r.p0) / r.p0
        conv_err.append(abs(closed - r.convergence_return))
    print("\n[3] Konvergencia-hozam zárt képlettel: (P0·e^(y·Δt) − P0 − C·Δt)/P0 (+ kifizetett kupon korrekció)")
    print(f"    legnagyobb eltérés a numerikus értéktől = {max(conv_err):.2e}")
    checks["Konvergencia-hozam: eltérés a zárt képlettől"] = max(conv_err)

    market = load_market(bond)
    val_rows = []
    if market is not None:
        for curve in curves:
            asof = curve.asof
            mp = market_price_on(market, asof)
            if mp is None:
                continue
            _, clean_mkt, y_mkt = mp
            dirty_model = pv_remaining(curve, bond, asof)
            clean_model = dirty_model - bond.accrued_interest(asof)
            y_model = annual_ytm_from_cont(continuous_ytm(bond, asof, dirty_model)) * 100
            val_rows.append({"date": asof, "gorbe_datum": curve.asof, "modell_tiszta_ar": clean_model,
                             "piaci_tiszta_ar": clean_mkt, "arkulonbseg": clean_mkt - clean_model,
                             "modell_ytm_pct": y_model, "piaci_ytm_pct": y_mkt, "spread_bp": (y_mkt - y_model) * 100})
    val_df = pd.DataFrame(val_rows)
    if not val_df.empty:
        val_df.to_csv(out_dir / "validacio_modell_vs_piac.csv", index=False)
        print("\n[4] Modell vs. piac (tiszta ár és lejáratig számított hozam):")
        print(f"    összevetett időpontok: {len(val_df)} (havi, napi piaci árból)")
        print(f"    árkülönbség (piac − modell): átlag {val_df['arkulonbseg'].mean():+.3f}, "
              f"medián abszolút {val_df['arkulonbseg'].abs().median():.3f}")
        print(f"    hozamfelár (piaci YTM − modell YTM): átlag {val_df['spread_bp'].mean():+.1f} bp, "
              f"szórás {val_df['spread_bp'].std():.1f} bp")

        mkt = {r["date"]: r for r in val_rows}
        model_tr, market_tr = [], []
        for r in monthly:
            a, b = mkt.get(r.date_from), mkt.get(r.date_to)
            if a is None or b is None:
                continue
            d0 = a["piaci_tiszta_ar"] + bond.accrued_interest(r.date_from)
            d1 = b["piaci_tiszta_ar"] + bond.accrued_interest(r.date_to)
            market_tr.append((d1 + r.coupon_paid - d0) / d0)
            model_tr.append(r.total_return)
        model_tr, market_tr = np.array(model_tr), np.array(market_tr)
        print(f"    havi teljes hozam: modell vs. piac korreláció = {np.corrcoef(model_tr, market_tr)[0, 1]:.4f}, "
              f"átlagos abszolút eltérés = {np.mean(np.abs(model_tr - market_tr))*100:.3f} százalékpont/hó")
        print(f"    kumulált teljes hozam: modell {(np.prod(1+model_tr)-1)*100:+.2f}% | "
              f"piac {(np.prod(1+market_tr)-1)*100:+.2f}%")
        checks |= {"Piaci összevetés: időpontok": len(val_df),
                   "Árkülönbség átlaga (piac − modell)": round(val_df["arkulonbseg"].mean(), 3),
                   "Hozamfelár átlaga (bp)": round(val_df["spread_bp"].mean(), 1),
                   "Hozamfelár szórása (bp)": round(val_df["spread_bp"].std(), 1),
                   "Havi hozam korrelációja (modell–piac)": round(float(np.corrcoef(model_tr, market_tr)[0, 1]), 4),
                   "Havi hozam átlagos abszolút eltérése (százalékpont)": round(float(np.mean(np.abs(model_tr - market_tr))) * 100, 3),
                   "Kumulált teljes hozam, modell (%)": round((np.prod(1 + model_tr) - 1) * 100, 2),
                   "Kumulált teljes hozam, piac (%)": round((np.prod(1 + market_tr) - 1) * 100, 2)}

    rows = []
    for r in monthly:
        d_mac = macaulay_duration(bond, r.date_from, r.ytm_cont)
        row = {"Datum (t)": r.date_from, "Datum (t+1)": r.date_to,
               "Hatralevo futamido (ev)": round(r.remaining_years, 3),
               "Elmeleti bruttó ar (t)": round(r.p0, 4), "Kifizetett kupon": round(r.coupon_paid, 4),
               "YTM folytonos (%)": round(r.ytm_cont * 100, 4),
               "Atlagido - Macaulay (ev)": round(d_mac, 4),
               "Modositott atlagido (ev)": round(d_mac * math.exp(-r.ytm_cont), 4)}
        rows.append(row | {f"{label} (%)": round(getattr(r, key) * 100, 5) for key, label, _ in COMPONENTS}
                    | {"Teljes hozam (%)": round(r.total_return * 100, 5),
                       "Ellenorzes": "OK" if all(r.identities()) else "HIBA"})
    pd.DataFrame(rows).to_csv(out_dir / "havi_hozamfelbontas.csv", index=False)

    linked = carino_link(monthly)
    print("\nTeljes vizsgált időszak – Carino-linkelt (geometriailag helyes) összesítés:")
    print(f"    {'Teljes hozam':38s}= {linked['total_return']*100:+8.3f}%")
    for key, label, _ in COMPONENTS:
        indent = "      " if key in ("convergence_return", "roll_return", "shift_return", "twist_return", "butterfly_return") \
            else ("    " if key in ("time_return", "yield_curve_return") else "  ")
        print(f"  {indent}{label:{40 - len(indent)}s}= {linked[key]*100:+8.3f}%")

    path_dates = [c.asof for c in curves]
    model_clean = [pv_remaining(c, bond, c.asof) - bond.accrued_interest(c.asof) for c in curves]
    spot_path = [math.expm1(c.spot(years_between(c.asof, bond.maturity_date))) for c in curves]
    for i, (key, label, desc) in enumerate(COMPONENTS, start=1):
        if key not in CHARTS_TO_GENERATE:
            continue
        component_chart(bond, monthly, key, chart_label(key), desc, path_dates, model_clean, spot_path, market,
                        out_dir / f"{i:02d}_{key}.png")
    if not val_df.empty and VALIDATION_CHART_ENABLED:
        validation_chart(bond, val_df, market, path_dates, model_clean, out_dir / "00_validacio_modell_vs_piac.png")
    print(f"\nKimenetek: {out_dir.relative_to(SCRIPT_DIR)}/ (havi CSV, validációs CSV, 10 grafikon)")

    durations = [macaulay_duration(bond, c.asof, continuous_ytm(bond, c.asof, pv_remaining(c, bond, c.asof)))
                 for c in curves]
    print(f"Átlagidő (Macaulay): kezdet {durations[0]:.2f} év ({curves[0].asof}), vég {durations[-1]:.2f} év ({curves[-1].asof})")
    return {"bond": bond, "months": len(monthly), "from": curves[0].asof, "to": curves[-1].asof,
            "duration_path": (path_dates, durations), "monthly": monthly, "checks": checks, **linked}


def yearly_table(results: list[dict]) -> pd.DataFrame:
    rows = []
    for res in results:
        by_year = {}
        for m in res["monthly"]:
            by_year.setdefault(m.date_from.year, []).append(m)
        for year, months in sorted(by_year.items()):
            L = carino_link(months)
            rows.append({"Kötvény": res["bond"].short_name, "Év": year, "Hónap": len(months),
                         "Teljes hozam": round(L["total_return"] * 100, 2),
                         **{label: round(L[key] * 100, 2) for key, label, _ in COMPONENTS}})
    return pd.DataFrame(rows)


def factor_fit_table(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        m = r["monthly"]
        ycr = np.array([x.yield_curve_return for x in m])
        shift = np.array([x.shift_return for x in m])
        bfly = np.array([x.butterfly_return for x in m])
        var = ycr.var()
        rows.append({
            "Kötvény": r["bond"].short_name,
            "Időszak": f"{r['from']:%Y-%m} – {r['to']:%Y-%m}",
            "Hónap": len(m),
            "R² szint": round(1 - (ycr - shift).var() / var, 3),
            "R² szint + meredekség": round(1 - bfly.var() / var, 3),
            "Átlagos havi |görbülethatás| (bp)": round(np.abs(bfly).mean() * 1e4, 1),
        })
    return pd.DataFrame(rows)


def main() -> None:
    if not CSV_PATH.exists():
        print(f"HIBA: nem talalom a '{CSV_PATH.name}' fajlt.")
        return
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    missing = [b.market_file for b in BONDS if not (MARKET_DIR / b.market_file).exists()]
    if missing:
        print("!" * 100)
        print("FIGYELEM: hianyoznak a piaci adatok, a modell-vs-piac validacio ([4]) es a grafikonokon a")
        print("piaci arfolyam ezeknel a kotvenyeknel KIMARAD:")
        for f in missing:
            print(f"   - {MARKET_DIR / f}")
        print("Megoldas: futtasd elobb a 'kotveny_adatok_letoltese.py'-t (ugyanebbol a mappabol),")
        print("vagy masold be a GitHub-repo 'piaci_adatok' mappajat ide.")
        print("!" * 100)
    curves = load_curves()
    results = [analyse_bond(b, curves) for b in BONDS]

    print_section("ÖSSZEFOGLALÓ – a kötvények teljes vizsgált időszakra (Carino-linkelt, %)")
    summary = pd.DataFrame([{
        "Kötvény": r["bond"].short_name, "Időszak": f"{r['from']:%Y-%m} – {r['to']:%Y-%m}", "Hónap": r["months"],
        "Átlagidő kezdet (év)": round(r["duration_path"][1][0], 2),
        "Teljes hozam": round(r["total_return"] * 100, 2),
        **{label: round(r[key] * 100, 2) for key, label, _ in COMPONENTS},
    } for r in results])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.to_string(index=False))
    OUT_DIR.mkdir(exist_ok=True)
    summary.to_csv(OUT_DIR / "osszefoglalo.csv", index=False)
    pd.DataFrame([r["checks"] for r in results]).to_csv(OUT_DIR / "ellenorzesek.csv", index=False)
    yearly_table(results).to_csv(OUT_DIR / "eves_felbontas.csv", index=False)

    print_section("A görbetényezők (1–30 éves rács) magyarázó ereje – havi adatok")
    fit = factor_fit_table(results)
    print(fit.to_string(index=False))
    fit.to_csv(OUT_DIR / "gorbetenyezok_magyarazo_ereje.csv", index=False)

    paths = {r["bond"].short_name: r["duration_path"] for r in results}
    durations = pd.DataFrame({name: pd.Series(d, index=dates) for name, (dates, d) in paths.items()})
    durations.index.name = "date"
    durations.round(4).to_csv(OUT_DIR / "atlagido_osszes_kotveny.csv")
    if DURATION_CHART_ENABLED:
        duration_chart(paths, OUT_DIR / "atlagido_osszes_kotveny.png")
    print(f"\nÁtlagidők: {(OUT_DIR / 'atlagido_osszes_kotveny.csv').relative_to(SCRIPT_DIR)} "
          f"és {(OUT_DIR / 'atlagido_osszes_kotveny.png').relative_to(SCRIPT_DIR)}")


CHARTS_TO_GENERATE = [key for key, _, _ in COMPONENTS]

COMPONENT_PANELS = {
    "ar": True,
    "hozamok": True,
}
COMPONENT_CHART_TYPE = "vonal"

VALIDATION_CHART_ENABLED = True
VALIDATION_PANELS = {
    "ar": True,
    "hozamfelar": True,
}

PANEL_HEIGHT_RATIOS = {
    "ar": 3,
    "hozamok": 4,
    "hozamfelar": 2,
}
COMPONENT_PANEL_HEIGHT_UNIT = 1.15
COMPONENT_FIGURE_WIDTH = 11
CHART_DPI = 150
CHART_TITLES = True

MODEL_COLOR = "#2a78d6"
MARKET_COLOR = "#eb6834"
BAR_COLOR = "#2a78d6"
TOTAL_RETURN_COLOR = "#c0392b"
TOTAL_RETURN_LABEL = "Teljes hozam"
CHART_LABELS = {
    "price_return": "Árfolyamhozam",
    "roll_return": "Legördülés",
    "yield_curve_return": "Hozamgörbe-hatás",
    "shift_return": "Szint (shift)",
    "twist_return": "Meredekség (twist)",
    "butterfly_return": "Görbület (butterfly)",
}
SPOT_COLOR = "#4a3aa7"
INK = "#52514e"

DURATION_CHART_ENABLED = True
DURATION_FIGSIZE = (11, 6.5)
DURATION_LINEWIDTH = 2
DURATION_LABEL_SPACE_DAYS = 900
DURATION_SHOW_COMMON_WINDOW = True
COMMON_WINDOW_COLOR = "#EDEDED"
BOND_COLORS = [
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
]

plt.rcParams.update({
    "font.size": 10.5,
    "axes.edgecolor": "#BFBFBF",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#EAEAEA",
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


if __name__ == "__main__":
    main()
