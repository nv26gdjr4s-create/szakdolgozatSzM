from __future__ import annotations

import csv
import importlib
import io
import json
import re
import shutil
import ssl
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "piaci_adatok"
CURVE_OUT = SCRIPT_DIR / "nemet_hozamgorbe.csv"

FINANZAGENTUR_URL = "https://www.deutsche-finanzagentur.de/en/federal-securities/factsheet/isin/{isin}"
BUNDESBANK_API = "https://api.statistiken.bundesbank.de/rest/data/BBSIS/{key}?format=csv&lang=en&startPeriod={start}"
CURVE_START = "2014-01-01"
SVENSSON_KEY = "D.I.ZST.B0+B1+B2+B3+T1+T2.EUR.S1311.B.A604._Z.R.A.A._Z._Z.A"
SPOT_KEY = ("D.I.ZST.ZI.EUR.S1311.B.A604."
            + "+".join(f"R{m:02d}XX" for m in range(1, 11))
            + ".R.A.A._Z._Z.A")
SVENSSON_COLUMNS = {"B0": "beta0", "B1": "beta1", "B2": "beta2", "B3": "beta3", "T1": "tau1", "T2": "tau2"}

GERMAN_ISINS = ["DE0001102366", "DE0001135176", "DE0001135226", "DE0001135325", "DE0001135481"]


def _is_cert_error(e: Exception) -> bool:
    reason = getattr(e, "reason", e)
    return isinstance(reason, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(e)


USER_AGENT = "Mozilla/5.0 (szakdolgozat adatletoltes)"


def _certifi_bundle() -> str | None:
    for mod in ("certifi", "pip._vendor.certifi"):
        try:
            return importlib.import_module(mod).where()
        except Exception:
            continue
    return None


def _fetch_with_curl(url: str) -> bytes:
    curl = shutil.which("curl")
    if curl is None:
        raise RuntimeError("a 'curl' program nem talalhato")
    res = subprocess.run([curl, "-sSL", "--fail", "--max-time", "90", "-A", USER_AGENT, url],
                         capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"curl hiba: {res.stderr.decode(errors='replace').strip()}")
    return res.stdout


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()
    except urllib.error.URLError as e:
        first_error = e

    if _is_cert_error(first_error):
        bundle = _certifi_bundle()
        if bundle:
            try:
                ctx = ssl.create_default_context(cafile=bundle)
                with urllib.request.urlopen(req, timeout=60, context=ctx) as r:
                    return r.read()
            except urllib.error.URLError:
                pass
    try:
        return _fetch_with_curl(url)
    except Exception as curl_error:
        hint = (" Megoldas: 'python3 -m pip install certifi' (Windows-on: 'py -m pip install certifi'), "
                "Mac-en alternativa: Alkalmazasok > Python 3.x > 'Install Certificates.command'."
                if _is_cert_error(first_error) else "")
        raise RuntimeError(f"Python: {first_error} | {curl_error}.{hint}") from first_error


def _extract_series(html: str, name: str) -> list[dict]:
    m = re.search(r'"series":\[\{"name":"' + re.escape(name) + r'","data":\[', html)
    if not m:
        raise ValueError(f"Nem talalhato '{name}' idosor az oldalon.")
    start = m.end() - 1
    depth = 0
    for j in range(start, len(html)):
        if html[j] == "[":
            depth += 1
        elif html[j] == "]":
            depth -= 1
            if depth == 0:
                break
    return json.loads(html[start:j + 1])


def _page_lines(html: str) -> list[str]:
    t = re.sub(r"<script.*?</script>", " ", html, flags=re.S)
    t = re.sub(r"<[^>]+>", "\n", t)
    return [l.strip() for l in t.split("\n") if l.strip()]


def download_german_bond(isin: str) -> None:
    url = FINANZAGENTUR_URL.format(isin=isin)
    html = fetch(url).decode("utf-8", errors="ignore")

    lines = _page_lines(html)

    def after(label: str) -> str:
        return lines[lines.index(label) + 1] if label in lines else "?"

    title = next((l for l in lines if re.match(r"^\d+\.\d+% Federal", l)), "?")
    torzsadat = {
        "isin": isin,
        "nev": title,
        "tipus": after("Type"),
        "kibocsatas_datuma": after("Issuance date"),
        "kibocsatasi_volumen": after("Issuance volume"),
        "kupon_szazalek": after("Coupon in %"),
        "kamatfizetes": after("Payable"),
        "kamatozas_kezdete": after("Interest calculated from"),
        "elso_kamatfizetes": after("First interest payment"),
        "lejarat": after("Maturity"),
        "kamatszamitas": after("Interest calculation"),
        "forras": url,
        "letoltve": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    }

    prices = _extract_series(html, "Price")
    yields = {p["x"]: p["y"] for p in _extract_series(html, "Yield")}

    out_csv = OUT_DIR / f"{isin}_napi_arfolyam.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "clean_price", "yield_pct"])
        for p in prices:
            d = datetime.fromtimestamp(p["x"] / 1000, tz=timezone.utc).date()
            w.writerow([d.isoformat(), p["y"], yields.get(p["x"], "")])

    with open(OUT_DIR / f"{isin}_torzsadatok.json", "w", encoding="utf-8") as f:
        json.dump(torzsadat, f, ensure_ascii=False, indent=2)

    print(f"{isin}: {title}")
    for k, v in torzsadat.items():
        if k not in ("isin", "nev"):
            print(f"    {k:22s}: {v}")
    print(f"    -> {len(prices)} napi arfolyam elmentve: {out_csv.name}")


def _bundesbank_daily(key: str) -> dict[str, dict[str, float]]:
    text = fetch(BUNDESBANK_API.format(key=key, start=CURVE_START)).decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text)))
    codes = rows[0]
    out = {}
    for r in rows[1:]:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", r[0]):
            continue
        vals = {codes[i]: r[i] for i in range(1, len(r), 2)}
        if any(v in ("", ".") for v in vals.values()):
            continue
        out[r[0]] = {c: float(v) for c, v in vals.items()}
    return out


def download_german_yield_curve() -> None:
    params = _bundesbank_daily(SVENSSON_KEY)
    spots = _bundesbank_daily(SPOT_KEY)

    first_day_of_month = {}
    for d in sorted(params):
        if d in spots:
            first_day_of_month.setdefault(d[:7], d)

    spot_cols = [f"spot_{m}y_pct" for m in range(1, 11)]
    with open(CURVE_OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", *SVENSSON_COLUMNS.values(), *spot_cols])
        for d in first_day_of_month.values():
            p = {SVENSSON_COLUMNS[c.split(".")[4]]: v for c, v in params[d].items()}
            s = {int(c.split(".")[9][1:3]): v for c, v in spots[d].items()}
            w.writerow([d, *(p[k] for k in SVENSSON_COLUMNS.values()), *(s[m] for m in range(1, 11))])

    months = list(first_day_of_month.values())
    print("Nemet hozamgorbe (Deutsche Bundesbank, Svensson-modell, szovetsegi allampapirok)")
    print(f"    forras: {BUNDESBANK_API.format(key=SVENSSON_KEY, start=CURVE_START)}")
    print(f"    -> {len(months)} havi gorbe ({months[0]} - {months[-1]}) elmentve: {CURVE_OUT.name}")


def main() -> None:
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    OUT_DIR.mkdir(exist_ok=True)
    print(f"Mentes helye: {SCRIPT_DIR}\n")

    jobs = [("nemet hozamgorbe", download_german_yield_curve)]
    jobs += [(isin, lambda i=isin: download_german_bond(i)) for isin in GERMAN_ISINS]
    failed = []
    for name, job in jobs:
        try:
            job()
        except Exception as e:
            failed.append(name)
            print(f"HIBA: {name} letoltese nem sikerult: {type(e).__name__}: {e}")
        print()

    ok = len(jobs) - len(failed)
    print(f"KESZ: {ok}/{len(jobs)} adatcsomag letoltve.")
    if failed:
        print("Sikertelen: " + ", ".join(failed))
        print("Tipp: ellenorizd az internetkapcsolatot (ceges halozat / proxy / VPN?), es a fenti hibauzenetet.")
        print("Alternativa: a GitHub-repoban mar megvannak a letoltott fajlok ('nemet_hozamgorbe.csv',")
        print("'piaci_adatok' mappa) - azokat is bemasolhatod ide.")
        sys.exit(1)


if __name__ == "__main__":
    main()
