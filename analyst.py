"""
analyst.py - Analistenmodule voor de aandelen-one-pager.

Haalt per ticker op (yfinance, onofficieel):
  - koersdoelen (avg / median / low / high) + upside t.o.v. huidige koers
  - rating-verdeling (strong buy ... strong sell) en een score van 1-5
  - recente analistenacties (firma, van -> naar, koersdoel oud -> nieuw)
En slaat bij elke run een snapshot op in SQLite, zodat je na verloop van tijd
zelf revisiemomentum kunt berekenen (gratis bronnen hebben geen point-in-time historie).

Gebruik (Windows CMD/PowerShell):
    pip install yfinance pandas
    python analyst.py DUOL TTWO AAPL
    python analyst.py --watchlist watchlist.txt        (1 ticker per regel)
    python analyst.py AAPL --json                       (machineleesbaar)
    python analyst.py AAPL --no-save                    (geen snapshot schrijven)

Als module in je bestaande tool:
    from analyst import analyse_ticker, render_block
    data = analyse_ticker("AAPL")
    print(render_block(data))
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).with_name("analyst_snapshots.db")
RATING_COLS = ["strongBuy", "buy", "hold", "sell", "strongSell"]
RATING_WEIGHTS = [1, 2, 3, 4, 5]  # 1 = strong buy, 5 = strong sell


# --------------------------------------------------------------------------
# Ophalen
# --------------------------------------------------------------------------
def _safe(fn, default=None):
    """yfinance is onofficieel en kan per ticker/versie breken: nooit crashen."""
    try:
        out = fn()
        return default if out is None else out
    except Exception:
        return default


def fetch_raw(ticker: str) -> dict:
    import yfinance as yf

    t = yf.Ticker(ticker)
    info = _safe(lambda: t.info, {})
    price = info.get("currentPrice") or info.get("regularMarketPrice")
    if price is None:
        price = _safe(lambda: float(t.history(period="5d")["Close"].dropna().iloc[-1]))
    return {
        "ticker": ticker.upper(),
        "price": price,
        "n_analysts": info.get("numberOfAnalystOpinions"),
        "targets": _safe(lambda: t.analyst_price_targets, {}) or {},
        "rec_summary": _safe(lambda: t.recommendations, None),
        "actions": _safe(lambda: t.upgrades_downgrades, None),
        "history": _safe(lambda: [[i.strftime("%Y-%m-%d"), round(float(c), 2)] for i, c in
                         t.history(period="2y", interval="1wk")["Close"].dropna().items()], []),
    }


# --------------------------------------------------------------------------
# Berekenen
# --------------------------------------------------------------------------
def _pct(a, b):
    try:
        return (a / b - 1) * 100 if a and b else None
    except Exception:
        return None


def rating_distribution(rec: pd.DataFrame | None) -> dict | None:
    """Neemt de meest recente periode ('0m') uit de recommendations-tabel."""
    if rec is None or len(rec) == 0 or not set(RATING_COLS).issubset(rec.columns):
        return None
    row = rec.iloc[0]
    counts = {c: int(row[c]) for c in RATING_COLS}
    total = sum(counts.values())
    if total == 0:
        return None
    score = sum(counts[c] * w for c, w in zip(RATING_COLS, RATING_WEIGHTS)) / total
    return {"counts": counts, "total": total, "score": round(score, 2)}


def action_stats(actions: pd.DataFrame | None, days: int = 90) -> dict:
    """Netto upgrades/downgrades en mediane target-wijziging over de laatste N dagen."""
    out = {"days": days, "n_actions": 0, "upgrades": 0, "downgrades": 0,
           "net": 0, "n_target_changes": 0, "raises": 0, "cuts": 0, "flat": 0,
           "median_target_change_pct": None, "firms": [],
           "recent": []}
    if actions is None or len(actions) == 0:
        return out
    df = actions.copy()
    df.index = pd.to_datetime(df.index, utc=True, errors="coerce")
    df = df[df.index.notna()].sort_index(ascending=False)
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    win = df[df.index >= cutoff]
    out["n_actions"] = len(win)

    if "Action" in win.columns:
        act = win["Action"].astype(str).str.lower()
        out["upgrades"] = int((act == "up").sum())
        out["downgrades"] = int((act == "down").sum())
        out["net"] = out["upgrades"] - out["downgrades"]

    # Netto target-wijziging per firma over het venster: nieuwste target t.o.v. oudste vorige target.
    # (win is aflopend gesorteerd: first = nieuwste, last = oudste.) Reiteraties tellen niet dubbel.
    if {"Firm", "currentPriceTarget", "priorPriceTarget"}.issubset(win.columns):
        g = win.dropna(subset=["Firm"]).groupby("Firm", sort=False)
        cur = pd.to_numeric(g["currentPriceTarget"].first(), errors="coerce")
        pri = pd.to_numeric(g["priorPriceTarget"].last(), errors="coerce")
        chg = ((cur / pri - 1) * 100)[(pri > 0) & (cur > 0)].dropna()
        out["n_target_changes"] = int(len(chg))
        out["raises"] = int((chg > 0.05).sum())
        out["cuts"] = int((chg < -0.05).sum())
        out["flat"] = int(len(chg) - out["raises"] - out["cuts"])
        dts = pd.Series(win.index, index=win["Firm"].values).groupby(level=0, sort=False).first()
        out["firms"] = [{"firm": f, "date": dts[f].strftime("%Y-%m-%d"), "from": float(pri[f]),
                         "to": float(cur[f]), "pct": round(float(chg[f]), 1)}
                        for f in chg.sort_values(key=lambda x: -dts[x.index].astype("int64")).index]
        movers = chg[chg.abs() > 0.05]
        if len(movers):
            out["median_target_change_pct"] = round(float(movers.median()), 1)

    for ts, r in df.head(15).iterrows():
        tgt = ""
        if "currentPriceTarget" in df.columns and pd.notna(r.get("currentPriceTarget")):
            tgt = f"${r['currentPriceTarget']:.0f}"
            if pd.notna(r.get("priorPriceTarget")) and r.get("priorPriceTarget"):
                tgt = f"${r['priorPriceTarget']:.0f} -> {tgt}"
        out["recent"].append({
            "date": ts.strftime("%Y-%m-%d"),
            "firm": str(r.get("Firm", "")),
            "action": str(r.get("Action", "")),
            "from": str(r.get("FromGrade", "") or ""),
            "to": str(r.get("ToGrade", "") or ""),
            "target": tgt,
            "cur": float(r["currentPriceTarget"]) if "currentPriceTarget" in df.columns and pd.notna(r.get("currentPriceTarget")) else None,
            "prior": float(r["priorPriceTarget"]) if "priorPriceTarget" in df.columns and pd.notna(r.get("priorPriceTarget")) else None,
        })
    return out



def fresh_targets(actions: pd.DataFrame | None, yahoo_low=None, days: int = 90) -> dict:
    """Bronvrije consensus: laatste target per firma binnen N dagen (benadert TradingView/Benzinga)."""
    out = {"days": days, "n": 0, "mean": None, "median": None, "low": None, "high": None,
           "low_firm": None, "yahoo_low_src": None, "rows": []}
    if actions is None or len(actions) == 0 or "currentPriceTarget" not in actions.columns:
        return out
    df = actions.copy()
    df.index = pd.to_datetime(df.index, utc=True, errors="coerce")
    df["tgt"] = pd.to_numeric(df["currentPriceTarget"], errors="coerce")
    df = df[df.index.notna() & (df["tgt"] > 0)].sort_index(ascending=False)
    latest = df[~df["Firm"].duplicated()]            # nieuwste target per firma, ongeacht leeftijd
    now = pd.Timestamp.now(tz="UTC")
    latest = latest.assign(age=(now - latest.index).days)
    fr = latest[latest["age"] <= days]
    if len(fr):
        out.update(n=int(len(fr)), mean=round(float(fr["tgt"].mean()), 2),
                   median=round(float(fr["tgt"].median()), 2),
                   low=float(fr["tgt"].min()), high=float(fr["tgt"].max()),
                   low_firm=str(fr.sort_values("tgt").iloc[0]["Firm"]))
        out["rows"] = [{"firm": str(r["Firm"]), "date": ts.strftime("%Y-%m-%d"), "target": float(r["tgt"])}
                       for ts, r in fr.iterrows()]
    if yahoo_low:                                     # waar komt de Yahoo-low vandaan?
        m = latest[(latest["tgt"] - yahoo_low).abs() <= 0.5]
        if len(m):
            r = m.iloc[0]
            out["yahoo_low_src"] = {"firm": str(r["Firm"]), "date": m.index[0].strftime("%Y-%m-%d"),
                                    "age_days": int(r["age"])}
    return out

# --------------------------------------------------------------------------
# Snapshots (SQLite)
# --------------------------------------------------------------------------
def _db(path: Path = DB_PATH) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("""CREATE TABLE IF NOT EXISTS snapshots (
        ticker TEXT, snap_date TEXT, price REAL, t_mean REAL, t_median REAL,
        t_low REAL, t_high REAL, n_analysts INTEGER, rating_score REAL,
        PRIMARY KEY (ticker, snap_date))""")
    have = {r[1] for r in con.execute("PRAGMA table_info(snapshots)")}
    for c in ("f_mean", "f_low", "f_high", "f_n"):          # fresh consensus (zonder stale targets)
        if c not in have:
            con.execute(f"ALTER TABLE snapshots ADD COLUMN {c} REAL")
    con.execute("""CREATE TABLE IF NOT EXISTS firm_targets (
        ticker TEXT, snap_date TEXT, firm TEXT, action_date TEXT, target REAL,
        PRIMARY KEY (ticker, snap_date, firm))""")
    return con


def save_snapshot(d: dict, path: Path = DB_PATH) -> None:
    t, f, today = d["targets"], d.get("fresh365") or {}, date.today().isoformat()
    con = _db(path)
    with con:
        con.execute("""INSERT OR REPLACE INTO snapshots (ticker, snap_date, price, t_mean, t_median, t_low,
            t_high, n_analysts, rating_score, f_mean, f_low, f_high, f_n) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (d["ticker"], today, d["price"], t.get("mean"), t.get("median"), t.get("low"), t.get("high"),
             d["n_analysts"], (d["ratings"] or {}).get("score"), f.get("mean"), f.get("low"),
             f.get("high"), f.get("n")))
        con.executemany("INSERT OR REPLACE INTO firm_targets VALUES (?,?,?,?,?)",
                        [(d["ticker"], today, r["firm"], r["date"], r["target"]) for r in f.get("rows", [])])
    con.close()


def load_history(ticker: str, path: Path = DB_PATH) -> list:
    if not Path(path).exists():
        return []
    con = _db(path)
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute("SELECT * FROM snapshots WHERE ticker=? ORDER BY snap_date", (ticker,))]
    con.close()
    return rows


def export_csv(out_dir, path: Path = DB_PATH) -> None:
    """CSV's voor Excel/Notion/pandas (utf-8-sig zodat Excel de tekens goed leest)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    con = _db(path)
    for tb in ("snapshots", "firm_targets"):
        pd.read_sql(f"SELECT * FROM {tb} ORDER BY ticker, snap_date", con).to_csv(
            out / f"{tb}.csv", index=False, encoding="utf-8-sig")
    con.close()


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return None if isinstance(o, float) and o != o else o


def build_html(results: list, out_path) -> None:
    tpl = Path(__file__).with_name("report_template.html").read_text(encoding="utf-8")
    payload = json.dumps(_clean({"generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
                                 "tickers": results}), default=str)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(tpl.replace("__DATA__", payload.replace("</", "<\\/")), encoding="utf-8")


def revision_from_snapshots(ticker: str, current_mean, path: Path = DB_PATH) -> dict:
    """Verandering van het gemiddelde koersdoel t.o.v. de snapshot >= 30 / >= 90 dagen oud."""
    res = {"d30": None, "d90": None, "oldest": None, "n_snaps": 0}
    if not current_mean or not path.exists():
        return res
    con = _db(path)
    rows = con.execute(
        "SELECT snap_date, t_mean FROM snapshots WHERE ticker=? AND t_mean IS NOT NULL "
        "ORDER BY snap_date", (ticker,)).fetchall()
    con.close()
    res["n_snaps"] = len(rows)
    if rows:
        res["oldest"] = rows[0][0]
    today = date.today()
    for key, days in (("d30", 30), ("d90", 90)):
        cand = [m for d, m in rows if date.fromisoformat(d) <= today - timedelta(days=days)]
        if cand:
            res[key] = round(_pct(current_mean, cand[-1]), 1)
    return res


# --------------------------------------------------------------------------
# Samenstellen
# --------------------------------------------------------------------------
def analyse_ticker(ticker: str, save: bool = True, raw: dict | None = None,
                   db_path: Path = DB_PATH) -> dict:
    d = raw or fetch_raw(ticker)
    t = d["targets"]
    mean, low, high = t.get("mean"), t.get("low"), t.get("high")
    d["upside_pct"] = round(_pct(mean, d["price"]), 1) if _pct(mean, d["price"]) is not None else None
    d["dispersion_pct"] = round((high - low) / mean * 100, 1) if (mean and low and high) else None
    d["ratings"] = rating_distribution(d.pop("rec_summary", None))
    acts = d.pop("actions", None)
    d["act"] = action_stats(acts, 90)
    d["fresh"] = fresh_targets(acts, t.get("low"), 90)
    d["fresh365"] = fresh_targets(acts, t.get("low"), 365)
    f3 = d["fresh365"]
    d["dispersion_src"] = "yahoo"
    if f3["n"] >= 8 and f3["mean"]:   # stale low/high van Yahoo vervuilt anders de dispersie
        d["dispersion_pct"] = round((f3["high"] - f3["low"]) / f3["mean"] * 100, 1)
        d["dispersion_src"] = "fresh365"
    d["rev_snap"] = revision_from_snapshots(d["ticker"], mean, db_path)
    if save and mean:
        save_snapshot(d, db_path)
    d["fresh"].pop("rows", None)
    d["snaps"] = load_history(d["ticker"], db_path)
    return d


def _f(x, fmt="{:.2f}", na="n.v.t."):
    return na if x is None or (isinstance(x, float) and pd.isna(x)) else fmt.format(x)


def _s(x, suffix="%"):
    return "n.v.t." if x is None else f"{x:+.1f}{suffix}"


def render_block(d: dict) -> str:
    t, r, a, s = d["targets"], d["ratings"], d["act"], d["rev_snap"]
    L = [f"### Analisten - {d['ticker']}", ""]
    L.append(f"- Koers: {_f(d['price'])} | Avg target: {_f(t.get('mean'))} "
             f"(median {_f(t.get('median'))}, low {_f(t.get('low'))}, high {_f(t.get('high'))})")
    L.append(f"- Upside tot avg: {_s(d['upside_pct'])} | Dispersie (high-low)/avg: "
             f"{_f(d['dispersion_pct'], '{:.0f}%')} ({d['dispersion_src']}) | # analisten: {d['n_analysts'] or 'n.v.t.'}")
    if r:
        c = r["counts"]
        L.append(f"- Ratings: SB {c['strongBuy']} / B {c['buy']} / H {c['hold']} / "
                 f"S {c['sell']} / SS {c['strongSell']} -> score {r['score']} (1 = strong buy, 5 = strong sell)")
    L.append(f"- Laatste {a['days']}d: {a['upgrades']} upgrades, {a['downgrades']} downgrades "
             f"(netto {a['net']:+d}, {a['n_actions']} acties)")
    if a["n_target_changes"]:
        L.append(f"- Target-revisie per firma {a['days']}d (n={a['n_target_changes']}): "
                 f"{a['raises']} raises / {a['cuts']} cuts / {a['flat']} flat | mediaan van de movers "
                 f"{_s(a['median_target_change_pct'])}")
    for key in ("fresh", "fresh365"):
        fr = d[key]
        if fr["n"]:
            L.append(f"- Fresh consensus (laatste target per firma, <={fr['days']}d, n={fr['n']}): "
                     f"avg {_f(fr['mean'])} | median {_f(fr['median'])} | low {_f(fr['low'])} ({fr['low_firm']}) "
                     f"| high {_f(fr['high'])}")
    fr = d["fresh365"]
    yl, src = t.get("low"), fr["yahoo_low_src"]
    if fr["n"] and yl and fr["low"] and abs(yl / fr["low"] - 1) > 0.15:
        where = (f"{src['firm']}, {src['date']}, {src['age_days']}d oud" if src
                 else "firma niet te herleiden uit actielijst")
        L.append(f"- WAARSCHUWING: Yahoo-low {_f(yl)} wijkt >15% af van fresh low {_f(fr['low'])} "
                 f"({where}) - mogelijk stale of outlier; gebruik fresh low")
    if s["d30"] is not None or s["d90"] is not None:
        L.append(f"- Revisie avg target via eigen snapshots: 30d {_s(s['d30'])} | 90d {_s(s['d90'])} "
                 f"(sinds {s['oldest']}, {s['n_snaps']} snaps)")
    else:
        L.append(f"- Snapshot-revisie: nog niet beschikbaar ({s['n_snaps']} snaps; >=30 dagen historie nodig)")
    if a["firms"]:
        L += ["", f"| Laatste actie | Firma | Target {a['days']}d geleden -> nu | Wijziging |", "|---|---|---|---|"]
        for x in a["firms"][:20]:
            L.append(f"| {x['date']} | {x['firm']} | ${x['from']:.0f} -> ${x['to']:.0f} | {x['pct']:+.1f}% |")
    if 0 < a["n_target_changes"] < 8:
        L += ["", f"_Let op: revisie op n={a['n_target_changes']} firma's is ruisgevoelig; "
                  f"controleer of de acties rond één earnings-datum clusteren._"]
    return "\n".join(L)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Analistenforecasts voor je watchlist")
    p.add_argument("tickers", nargs="*")
    p.add_argument("--watchlist", help="tekstbestand, 1 ticker per regel")
    p.add_argument("--json", action="store_true")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--db", default=str(DB_PATH))
    p.add_argument("--html", help="schrijf dashboard naar dit pad, bv. report.html")
    p.add_argument("--export-csv", help="map voor CSV-export van de database")
    p.add_argument("--quiet", action="store_true", help="geen tekstuitvoer (voor geplande runs)")
    p.add_argument("--delay", type=float, default=1.5, help="seconden pauze tussen tickers")
    a = p.parse_args(argv)

    tickers = [x.upper() for x in a.tickers]
    if a.watchlist:
        tickers += [l.strip().upper() for l in Path(a.watchlist).read_text().splitlines()
                    if l.strip() and not l.startswith("#")]
    if not tickers:
        p.error("geef minstens één ticker of --watchlist")

    results = []
    for tk in dict.fromkeys(tickers):
        try:
            d = analyse_ticker(tk, save=not a.no_save, db_path=Path(a.db))
            results.append(d)
            if not (a.json or a.quiet):
                print(render_block(d), "\n")
        except Exception as e:  # één kapotte ticker mag de batch niet stoppen
            print(f"[{tk}] mislukt: {e}", file=sys.stderr)
        time.sleep(a.delay)
    if not results:
        return 1
    if a.html:
        build_html(results, a.html)
    if a.export_csv:
        export_csv(a.export_csv, Path(a.db))
    if a.json:
        print(json.dumps(results, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
