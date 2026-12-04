"""
core/forecast.py
----------------
Predicts which findings (and which parts) a future maintenance event is
likely to produce, based on an archive of past events and the age of the
aircraft at each event.

Pure pandas/numpy - no Streamlit or Supabase imports - so every function
can be tested on its own.

HOW THE PREDICTION WORKS (kept deliberately simple and explainable)
-------------------------------------------------------------------
For a target aircraft (type, age, flight hours, flight cycles):

1. Take past events of the same aircraft type (optionally same workscope).
2. Give each past event a SIMILARITY WEIGHT between 0 and 1: an event whose
   aircraft had a similar age / FH / FC counts almost fully, a very different
   one counts little (Gaussian kernel).
3. Probability a defect appears = weighted share of past events that had it,
   shrunk toward the plain (unweighted) frequency when evidence is thin.
4. Expected parts demand = weighted average quantity per event (zeros
   included), the same way.

Why not a trained ML model? With a few dozen events, a kernel-weighted
frequency is more honest than a fitted model: it never invents structure the
data cannot support, and every number can be traced back to real events.
`backtest()` measures whether age weighting actually beats the plain
frequency on YOUR data, so the app can say when age does or does not matter.

Archive layout (three DataFrames):
  events     one row per maintenance event (revision)
  defects    one row per (event, defect_key)
  materials  one row per (event, part)
"""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
import pandas as pd

from core.preprocess import get_location, get_damage

# ── Constants ──────────────────────────────────────────────────────────────
META_COLS = [
    "rev_no", "ac_reg", "ac_type", "workscope",
    "event_date", "delivery_date", "flight_hours", "flight_cycles",
]
EVENT_COLS = [
    "event_id", "ac_reg", "ac_type", "workscope", "event_date", "delivery_date",
    "flight_hours", "flight_cycles", "age_years", "total_nrcs",
]
DEFECT_COLS = ["event_id", "defect_key", "location", "damage_type",
               "nrc_count", "total_mhrs"]
MATERIAL_COLS = ["event_id", "part_number", "material_description", "uom",
                 "material_type", "total_qty", "n_calls", "linked_defects"]

FEATURES = ("age_years", "flight_hours", "flight_cycles")
# Smallest meaningful "step" per feature, so a tightly clustered archive does
# not produce absurdly narrow similarity windows.
FEATURE_FLOORS = {"age_years": 1.0, "flight_hours": 1000.0, "flight_cycles": 500.0}
FEATURE_WEIGHTS = {"age_years": 0.4, "flight_hours": 0.3, "flight_cycles": 0.3}

PRIOR_STRENGTH = 1.0   # pseudo-weight pulling thin evidence toward baseline
AGE_BANDS = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 200)]


def empty_archive() -> dict:
    return {
        "events":    pd.DataFrame(columns=EVENT_COLS),
        "defects":   pd.DataFrame(columns=DEFECT_COLS),
        "materials": pd.DataFrame(columns=MATERIAL_COLS),
    }


# ═══════════════════════════════════════════════════════════════════════════
#  1. METADATA (aircraft age info per revision)
# ═══════════════════════════════════════════════════════════════════════════
def metadata_template() -> pd.DataFrame:
    """Example rows showing the expected format - users overwrite these."""
    return pd.DataFrame([
        {"rev_no": "00221737", "ac_reg": "PK-XXX", "ac_type": "A320-200",
         "workscope": "6Y+12Y", "event_date": "2026-03-01",
         "delivery_date": "2012-05-15", "flight_hours": 38000,
         "flight_cycles": 21000},
        {"rev_no": "00206595", "ac_reg": "PK-YYY", "ac_type": "A320-200",
         "workscope": "6Y+12Y", "event_date": "2025-09-10",
         "delivery_date": "2014-11-20", "flight_hours": 30500,
         "flight_cycles": 17500},
    ])


def norm_rev(x) -> str:
    """Normalise a revision number so '221737', 221737.0 and '00221737' match."""
    s = str(x).strip()
    if s.endswith(".0"):
        s = s[:-2]
    if s.isdigit() and len(s) < 8:
        s = s.zfill(8)
    return s


def rev_from_filename(name: str):
    """Revision number = the last run of 6+ digits in the file name."""
    found = re.findall(r"\d{6,}", str(name))
    return norm_rev(found[-1]) if found else None


def age_in_years(delivery_date, event_date) -> float:
    if pd.isna(delivery_date) or pd.isna(event_date):
        return np.nan
    return round((pd.Timestamp(event_date) - pd.Timestamp(delivery_date)).days / 365.25, 2)


def validate_metadata(raw: pd.DataFrame):
    """
    Clean the user's metadata sheet.
    Returns (clean_df, problems) where problems is a list of readable strings.
    """
    problems: list[str] = []
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing = [c for c in ("rev_no", "ac_type") if c not in df.columns]
    if missing:
        return pd.DataFrame(), [f"Missing required column(s): {', '.join(missing)}"]

    for c in META_COLS:
        if c not in df.columns:
            df[c] = np.nan

    df["rev_no"] = df["rev_no"].map(norm_rev)
    df = df[df["rev_no"].str.lower() != "nan"].copy()
    df["ac_type"] = df["ac_type"].astype(str).str.strip()
    df["ac_reg"] = df["ac_reg"].astype(str).str.strip().replace({"nan": ""})
    df["workscope"] = df["workscope"].astype(str).str.strip().replace({"nan": ""})
    for c in ("event_date", "delivery_date"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    for c in ("flight_hours", "flight_cycles"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["age_years"] = [age_in_years(d, e) for d, e in
                       zip(df["delivery_date"], df["event_date"])]

    dup = df["rev_no"][df["rev_no"].duplicated()].unique().tolist()
    if dup:
        problems.append(f"Duplicate rev_no in metadata: {', '.join(dup)}")
        df = df.drop_duplicates("rev_no", keep="first")

    no_age = df[df[["age_years", "flight_hours", "flight_cycles"]].isna().all(axis=1)]
    for r in no_age["rev_no"]:
        problems.append(f"{r}: no age information (need dates and/or FH/FC) - "
                        "it can be stored but will not influence age-based forecasts.")
    neg = df[df["age_years"] < 0]
    for r in neg["rev_no"]:
        problems.append(f"{r}: event_date is before delivery_date.")
    return df.reset_index(drop=True), problems


# ═══════════════════════════════════════════════════════════════════════════
#  2. TURN RAW FILES INTO ARCHIVE ROWS
# ═══════════════════════════════════════════════════════════════════════════
def read_mdr(fileobj) -> pd.DataFrame:
    """Read an NRC (MDR) export, keeping rows that have a title."""
    df = pd.read_excel(fileobj)
    df.columns = df.columns.str.strip()
    if "Description" not in df.columns:
        raise ValueError("MDR file has no 'Description' column.")
    df = df.dropna(subset=["Description"])
    return df[df["Description"].astype(str).str.strip() != ""].reset_index(drop=True)


def _order_key(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace(r"\.0$", "", regex=True).str.strip()


def _classified(mdr_df: pd.DataFrame) -> pd.DataFrame:
    d = mdr_df.copy()
    d["location"] = d["Description"].astype(str).map(get_location)
    d["damage_type"] = d["Description"].astype(str).map(get_damage)
    d = d[(d["location"] != "unclassified") & (d["damage_type"] != "other")].copy()
    d["defect_key"] = d["location"] + " | " + d["damage_type"]
    d["_mhrs"] = pd.to_numeric(d["Act Mhrs"], errors="coerce").fillna(0) \
        if "Act Mhrs" in d.columns else 0.0
    return d


def build_event_defects(mdr_df: pd.DataFrame) -> pd.DataFrame:
    d = _classified(mdr_df)
    if d.empty:
        return pd.DataFrame(columns=DEFECT_COLS[1:])
    g = (d.groupby(["defect_key", "location", "damage_type"])
          .agg(nrc_count=("Description", "size"), total_mhrs=("_mhrs", "sum"))
          .reset_index())
    g["total_mhrs"] = g["total_mhrs"].round(2)
    return g


def build_event_materials(mrm_df: pd.DataFrame, mdr_df: pd.DataFrame) -> pd.DataFrame:
    """Parts requested (toggle=Y, via load_mrm) per event, with the defects
    each part was most associated with (matched through the Order number)."""
    cols = ["Order", "Part Number", "Qty Req"]
    miss = [c for c in cols if c not in mrm_df.columns]
    if miss:
        raise ValueError(f"MRM data is missing column(s): {', '.join(miss)}")
    m = mrm_df.copy()
    m["Qty Req"] = pd.to_numeric(m["Qty Req"], errors="coerce").fillna(0)
    m["_order"] = _order_key(m["Order"])
    for c in ("Material Description", "UOM", "Type"):
        if c not in m.columns:
            m[c] = ""

    agg = (m.groupby("Part Number")
            .agg(material_description=("Material Description", "first"),
                 uom=("UOM", "first"), material_type=("Type", "first"),
                 total_qty=("Qty Req", "sum"), n_calls=("_order", "nunique"))
            .reset_index().rename(columns={"Part Number": "part_number"}))
    agg["total_qty"] = agg["total_qty"].round(2)

    linked = pd.Series(dtype=str)
    d = _classified(mdr_df)
    if not d.empty and "Order No" in d.columns:
        d["_order"] = _order_key(d["Order No"])
        j = m[["_order", "Part Number", "Qty Req"]].merge(
            d[["_order", "defect_key"]], on="_order", how="inner")
        if not j.empty:
            by = (j.groupby(["Part Number", "defect_key"])["Qty Req"].sum()
                   .reset_index().sort_values("Qty Req", ascending=False))
            linked = (by.groupby("Part Number").head(3)
                        .groupby("Part Number")["defect_key"].agg("; ".join))
    agg["linked_defects"] = agg["part_number"].map(linked).fillna("")
    return agg


def build_event_package(meta: dict, mdr_df: pd.DataFrame, mrm_df=None) -> dict:
    """Everything needed to store one event in the archive."""
    event_id = norm_rev(meta["rev_no"])
    event = {
        "event_id": event_id,
        "ac_reg": meta.get("ac_reg", ""),
        "ac_type": meta.get("ac_type", ""),
        "workscope": meta.get("workscope", ""),
        "event_date": meta.get("event_date"),
        "delivery_date": meta.get("delivery_date"),
        "flight_hours": meta.get("flight_hours"),
        "flight_cycles": meta.get("flight_cycles"),
        "age_years": meta.get("age_years"),
        "total_nrcs": int(len(mdr_df)),
    }
    defects = build_event_defects(mdr_df)
    defects.insert(0, "event_id", event_id)
    if mrm_df is not None and len(mrm_df):
        materials = build_event_materials(mrm_df, mdr_df)
    else:
        materials = pd.DataFrame(columns=MATERIAL_COLS[1:])
    materials.insert(0, "event_id", event_id)
    return {"event": event, "defects": defects, "materials": materials}


# ═══════════════════════════════════════════════════════════════════════════
#  3. SIMILARITY WEIGHTS + PREDICTION
# ═══════════════════════════════════════════════════════════════════════════
def candidate_events(events: pd.DataFrame, ac_type: str, workscope: str = "") -> pd.DataFrame:
    e = events[events["ac_type"].astype(str).str.lower() == str(ac_type).strip().lower()]
    if workscope:
        e = e[e["workscope"].astype(str).str.lower() == str(workscope).strip().lower()]
    return e.reset_index(drop=True)


def similarity_weights(events: pd.DataFrame, target: dict, strictness: float = 1.0):
    """
    Weight of every past event, 0-1, by how close its aircraft was to the
    target in age / flight hours / flight cycles.
    strictness: 1.0 = window about one standard deviation wide; lower = only
    very similar aircraft count; higher = nearly everything counts equally.
    Returns (weights ndarray, list of features actually used).
    """
    n = len(events)
    feats = []
    for f in FEATURES:
        t = target.get(f)
        if t is None or pd.isna(t):
            continue
        if f in events.columns and pd.to_numeric(events[f], errors="coerce").notna().sum() >= 2:
            feats.append(f)
    if not feats or n == 0:
        return np.ones(n), []

    total_alpha = sum(FEATURE_WEIGHTS[f] for f in feats)
    d2 = np.zeros(n)
    for f in feats:
        vals = pd.to_numeric(events[f], errors="coerce").astype(float).to_numpy()
        h = strictness * max(np.nanstd(vals), FEATURE_FLOORS[f])
        diff = (vals - float(target[f])) / h
        diff = np.where(np.isnan(diff), 1.5, diff)       # unknown value -> mildly dissimilar
        d2 += (FEATURE_WEIGHTS[f] / total_alpha) * diff ** 2
    return np.exp(-0.5 * d2), feats


def effective_n(w: np.ndarray) -> float:
    s2 = float((w ** 2).sum())
    return float(w.sum() ** 2 / s2) if s2 > 0 else 0.0


def confidence_label(n_eff: float) -> str:
    return "High" if n_eff >= 10 else "Medium" if n_eff >= 5 else "Low"


def _wilson(p, n, z=1.28):
    """~80% interval for a proportion with effective sample size n."""
    p = np.asarray(p, dtype=float)
    if n <= 0:
        return np.zeros_like(p), np.ones_like(p)
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return np.clip(centre - half, 0, 1), np.clip(centre + half, 0, 1)


def _pivot(df, ev_ids, key, val):
    """events x items matrix aligned to ev_ids."""
    if df.empty:
        return pd.DataFrame(index=ev_ids)
    pv = df.pivot_table(index="event_id", columns=key, values=val,
                        aggfunc="sum", fill_value=0)
    return pv.reindex(ev_ids, fill_value=0)


def _shrunk(S, W, p0, m=PRIOR_STRENGTH):
    """Weighted share, pulled toward the plain frequency p0 when W is small."""
    return (S + m * p0) / (W + m)


def predict_defects(events_c: pd.DataFrame, defects: pd.DataFrame, w: np.ndarray) -> pd.DataFrame:
    ev_ids = events_c["event_id"].tolist()
    dsub = defects[defects["event_id"].isin(ev_ids)]
    cnt = _pivot(dsub, ev_ids, "defect_key", "nrc_count")
    if cnt.shape[1] == 0:
        return pd.DataFrame()
    mh = _pivot(dsub, ev_ids, "defect_key", "total_mhrs")
    C, M = cnt.to_numpy(float), mh.reindex(columns=cnt.columns, fill_value=0).to_numpy(float)
    P = (C > 0).astype(float)

    W = float(w.sum())
    if W <= 0:
        w, W = np.ones(len(w)), float(len(w))
    S = w @ P
    p0 = P.mean(axis=0)
    p = _shrunk(S, W, p0)
    n_eff = effective_n(w)
    lo, hi = _wilson(p, n_eff)

    keys = list(cnt.columns)
    loc_dmg = defects.drop_duplicates("defect_key").set_index("defect_key")[["location", "damage_type"]]
    out = pd.DataFrame({
        "defect_key": keys,
        "location": [loc_dmg.at[k, "location"] if k in loc_dmg.index else k for k in keys],
        "damage_type": [loc_dmg.at[k, "damage_type"] if k in loc_dmg.index else "" for k in keys],
        "probability": p,
        "p_low": lo, "p_high": hi,
        "baseline": p0,
        "age_effect": p - p0,
        "expected_count": (w @ C) / W,
        "count_if_present": np.where(S > 0, (w @ C) / np.where(S > 0, S, 1), 0.0),
        "expected_mhrs": (w @ M) / W,
        "events_seen": P.sum(axis=0).astype(int),
        "n_events": len(ev_ids),
        "confidence": confidence_label(n_eff),
    })
    return out.sort_values(["probability", "expected_count"], ascending=False).reset_index(drop=True)


def predict_parts(events_c: pd.DataFrame, materials: pd.DataFrame, w: np.ndarray) -> pd.DataFrame:
    ev_ids = events_c["event_id"].tolist()
    msub = materials[materials["event_id"].isin(ev_ids)]
    if msub.empty:
        return pd.DataFrame()
    qty = _pivot(msub, ev_ids, "part_number", "total_qty")
    Q = qty.to_numpy(float)
    P = (Q > 0).astype(float)

    W = float(w.sum())
    if W <= 0:
        w, W = np.ones(len(w)), float(len(w))
    S = w @ P
    p0 = P.mean(axis=0)
    p = _shrunk(S, W, p0)
    parts = list(qty.columns)

    # Which defects drive each part (weighted by event similarity)
    wmap = dict(zip(ev_ids, w))
    drive: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r in msub[msub["linked_defects"].astype(str) != ""].itertuples():
        for dk in str(r.linked_defects).split("; "):
            drive[r.part_number][dk] += wmap.get(r.event_id, 0.0)

    latest = (msub.merge(events_c[["event_id", "event_date"]], on="event_id", how="left")
                  .sort_values("event_date", ascending=False)
                  .drop_duplicates("part_number")
                  .set_index("part_number"))
    out = pd.DataFrame({
        "part_number": parts,
        "material_description": [latest.at[k, "material_description"] for k in parts],
        "uom": [latest.at[k, "uom"] for k in parts],
        "material_type": [latest.at[k, "material_type"] for k in parts],
        "p_needed": p,
        "expected_qty": (w @ Q) / W,
        "qty_if_needed": np.where(S > 0, (w @ Q) / np.where(S > 0, S, 1), 0.0),
        "events_seen": P.sum(axis=0).astype(int),
        "driven_by": [", ".join(d for d, _ in sorted(drive[k].items(),
                                 key=lambda kv: -kv[1])[:2]) for k in parts],
    })
    return out.sort_values(["p_needed", "expected_qty"], ascending=False).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════
#  4. MIN-MAX LINK + RECOMMENDATION
# ═══════════════════════════════════════════════════════════════════════════
def attach_min_max(parts: pd.DataFrame, rop_db) -> pd.DataFrame:
    """Exact PN:vendor match first, then base part number (same rule the
    Min-Max tab uses)."""
    out = parts.copy()
    out["min_maxed"] = np.nan
    out["reorder_point"] = np.nan
    out["max_level"] = np.nan
    if out.empty or rop_db is None or len(rop_db) == 0 or "Material" not in rop_db.columns:
        return out
    r = rop_db[["Material", "min_maxed", "Reorder Point", "Max. level"]].copy()
    r["_full"] = r["Material"].astype(str).str.strip().str.upper()
    r["_base"] = r["_full"].str.split(":").str[0]
    full = r.drop_duplicates("_full").set_index("_full")
    base = r.drop_duplicates("_base").set_index("_base")
    kf = out["part_number"].astype(str).str.strip().str.upper()
    kb = kf.str.split(":").str[0]
    for src, dst in (("min_maxed", "min_maxed"), ("Reorder Point", "reorder_point"),
                     ("Max. level", "max_level")):
        a, b = kf.map(full[src]), kb.map(base[src])
        out[dst] = a.where(a.notna(), b)
    return out


def add_recommendations(parts: pd.DataFrame, hi: float = 0.7, mid: float = 0.4) -> pd.DataFrame:
    out = parts.copy()
    if out.empty:
        return out
    mm = out["min_maxed"].map({True: "✅ Min-maxed", False: "❌ Not min-maxed"})
    out["min_max_status"] = mm.fillna("— Not in ROP DB")
    is_mm = out["min_max_status"] == "✅ Min-maxed"
    mx = pd.to_numeric(out["max_level"], errors="coerce").fillna(0)

    rec = np.full(len(out), "No action", dtype=object)
    rec[(out["p_needed"] >= mid) & ~is_mm] = "Pre-provision for event"
    rec[(out["p_needed"] >= hi) & is_mm & (mx > 0) & (mx < out["qty_if_needed"])] = "Review min-max levels"
    rec[(out["p_needed"] >= hi) & ~is_mm] = "Add to min-max"
    out["recommendation"] = rec
    order = {"Add to min-max": 0, "Review min-max levels": 1,
             "Pre-provision for event": 2, "No action": 3}
    out["_o"] = out["recommendation"].map(order)
    return (out.sort_values(["_o", "p_needed", "expected_qty"], ascending=[True, False, False])
               .drop(columns="_o").reset_index(drop=True))


def run_forecast(archive: dict, target: dict, strictness: float = 1.0,
                 rop_db=None, hi: float = 0.7, mid: float = 0.4) -> dict:
    """One call that does the whole forecast for a target aircraft."""
    ev = candidate_events(archive["events"], target["ac_type"], target.get("workscope", ""))
    result = {"n_events": len(ev), "feats": [], "n_eff": 0.0, "weights": None,
              "events": ev, "defects": pd.DataFrame(), "parts": pd.DataFrame()}
    if len(ev) < 3:
        return result
    w, feats = similarity_weights(ev, target, strictness)
    result.update(weights=w, feats=feats, n_eff=effective_n(w))
    result["defects"] = predict_defects(ev, archive["defects"], w)
    parts = predict_parts(ev, archive["materials"], w)
    if not parts.empty:
        parts = add_recommendations(attach_min_max(parts, rop_db), hi=hi, mid=mid)
    result["parts"] = parts
    return result


# ═══════════════════════════════════════════════════════════════════════════
#  5. ARCHIVE VIEWS FOR CHARTS
# ═══════════════════════════════════════════════════════════════════════════
def defect_probability_curve(events_c, defects, defect_keys, strictness=1.0, n_grid=40):
    """Probability of each defect across aircraft age (age-only kernel)."""
    e = events_c[events_c["age_years"].notna()]
    if e["age_years"].nunique() < 3 or not len(defect_keys):
        return pd.DataFrame(columns=["age_years", "defect_key", "probability"])
    ev_ids = e["event_id"].tolist()
    ages = e["age_years"].to_numpy(float)
    cnt = _pivot(defects[defects["event_id"].isin(ev_ids)], ev_ids, "defect_key", "nrc_count")
    keys = [k for k in defect_keys if k in cnt.columns]
    P = (cnt[keys].to_numpy(float) > 0).astype(float)
    p0 = P.mean(axis=0)
    h = strictness * max(np.std(ages), FEATURE_FLOORS["age_years"])
    rows = []
    for g in np.linspace(ages.min(), ages.max(), n_grid):
        w = np.exp(-0.5 * ((ages - g) / h) ** 2)
        p = _shrunk(w @ P, w.sum(), p0)
        rows += [(round(float(g), 2), k, float(pv)) for k, pv in zip(keys, p)]
    return pd.DataFrame(rows, columns=["age_years", "defect_key", "probability"])


def defect_by_age_band(events, defects, top_n=15):
    """Share of events in each age band that had each defect."""
    e = events[events["age_years"].notna()].copy()
    if e.empty:
        return pd.DataFrame(), pd.Series(dtype=int)
    labels = []
    e["band"] = None
    for lo, hi in AGE_BANDS:
        lab = f"{lo}-{hi} y" if hi < 100 else f"{lo}+ y"
        labels.append(lab)
        e.loc[(e["age_years"] >= lo) & (e["age_years"] < hi), "band"] = lab
    e = e[e["band"].notna()]
    n_by_band = e.groupby("band").size().reindex(labels).dropna().astype(int)
    d = defects.merge(e[["event_id", "band"]], on="event_id", how="inner")
    top = (defects.groupby("defect_key")["event_id"].nunique()
                  .sort_values(ascending=False).head(top_n).index)
    d = d[d["defect_key"].isin(top)]
    pres = d.drop_duplicates(["event_id", "defect_key"]).groupby(["defect_key", "band"]).size().unstack(fill_value=0)
    pres = pres.reindex(columns=list(n_by_band.index), fill_value=0)
    freq = pres.div(n_by_band, axis=1).reindex(top)
    return freq, n_by_band


# ═══════════════════════════════════════════════════════════════════════════
#  6. BACKTEST - does the forecast actually work on THIS archive?
# ═══════════════════════════════════════════════════════════════════════════
def _prf(pred_mask, actual_mask):
    tp = int((pred_mask & actual_mask).sum())
    prec = tp / pred_mask.sum() if pred_mask.sum() else np.nan
    rec = tp / actual_mask.sum() if actual_mask.sum() else np.nan
    return prec, rec


def backtest(events: pd.DataFrame, defects: pd.DataFrame, strictness: float = 1.0,
             threshold: float = 0.5, min_candidates: int = 4) -> dict:
    """
    Leave-one-event-out: forecast each past event from all OTHER events of the
    same aircraft type, then compare with what really happened. Two methods:
      age-adjusted  - the similarity-weighted forecast the app uses
      plain         - ordinary frequency, ignoring age completely
    If age-adjusted is not clearly better, age is not informing the forecast
    yet (too little data, or age genuinely does not matter for these findings).
    """
    ev = events.reset_index(drop=True)
    ids = ev["event_id"].tolist()
    keys = sorted(defects["defect_key"].unique())
    if not ids or not keys:
        return {}
    kidx = {k: i for i, k in enumerate(keys)}
    P = np.zeros((len(ids), len(keys)))
    eidx = {e: i for i, e in enumerate(ids)}
    for r in defects[defects["event_id"].isin(ids)].itertuples():
        P[eidx[r.event_id], kidx[r.defect_key]] = 1.0

    rows, cal_p, cal_y = [], [], []
    types = ev["ac_type"].astype(str).str.lower().to_numpy()
    for i in range(len(ev)):
        mask = (types == types[i]) & (np.arange(len(ev)) != i)
        if mask.sum() < min_candidates:
            continue
        cand = ev[mask]
        target = {f: ev.at[i, f] for f in FEATURES}
        w, feats = similarity_weights(cand, target, strictness)
        Pc = P[mask]
        p0 = Pc.mean(axis=0)
        p_age = _shrunk(w @ Pc, w.sum(), p0)
        p_flat = p0
        y = P[i]
        U = (Pc.sum(axis=0) > 0) | (y > 0)
        act = (y > 0) & U
        pa, pf = p_age[U], p_flat[U]
        ya = y[U]
        pa_prec, pa_rec = _prf((p_age >= threshold) & U, act)
        pf_prec, pf_rec = _prf((p_flat >= threshold) & U, act)
        rows.append({
            "event_id": ids[i], "ac_reg": ev.at[i, "ac_reg"], "ac_type": ev.at[i, "ac_type"],
            "age_years": ev.at[i, "age_years"], "n_candidates": int(mask.sum()),
            "features_used": ", ".join(feats) if feats else "none",
            "actual_defects": int(act.sum()),
            "predicted_defects": int(((p_age >= threshold) & U).sum()),
            "brier_age": float(np.mean((pa - ya) ** 2)),
            "brier_plain": float(np.mean((pf - ya) ** 2)),
            "precision_age": pa_prec, "recall_age": pa_rec,
            "precision_plain": pf_prec, "recall_plain": pf_rec,
        })
        cal_p.append(pa); cal_y.append(ya)
    if not rows:
        return {}
    per = pd.DataFrame(rows)
    allp, ally = np.concatenate(cal_p), np.concatenate(cal_y)
    bins = np.clip((allp * 10).astype(int), 0, 9)
    cal = pd.DataFrame({"bin": bins, "p": allp, "y": ally}).groupby("bin").agg(
        mean_pred=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index()
    ba, bp = per["brier_age"].mean(), per["brier_plain"].mean()
    summary = {
        "n_events": len(per), "brier_age": ba, "brier_plain": bp,
        "improvement_pct": (bp - ba) / bp * 100 if bp > 0 else 0.0,
        "precision_age": per["precision_age"].mean(), "recall_age": per["recall_age"].mean(),
        "precision_plain": per["precision_plain"].mean(), "recall_plain": per["recall_plain"].mean(),
        "wins_age": int((per["brier_age"] < per["brier_plain"]).sum()),
    }
    return {"summary": summary, "per_event": per, "calibration": cal}


def backtest_scan(events, defects, grid=(0.4, 0.6, 0.8, 1.0, 1.5, 2.0), threshold=0.5):
    """Backtest at several similarity-window widths, to find what suits this archive."""
    rows = []
    for s in grid:
        bt = backtest(events, defects, strictness=s, threshold=threshold)
        if bt:
            sm = bt["summary"]
            rows.append({"strictness": s, "brier_age": sm["brier_age"],
                         "brier_plain": sm["brier_plain"],
                         "improvement_pct": sm["improvement_pct"],
                         "wins_age": sm["wins_age"], "n_events": sm["n_events"]})
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
#  7. BUILD ARCHIVE EVENTS FROM A CLUSTERING ANALYSIS (no re-upload)
# ═══════════════════════════════════════════════════════════════════════════
def analysis_event_rows(results: dict) -> pd.DataFrame:
    """
    One starter row per aircraft in a clustering analysis (session results),
    pre-filled with what the analysis already knows. The user only has to
    add the age data. The revision number is read from the label
    'PK-GLZ (00221737)'.
    """
    df = results["df"]
    rows = []
    for lab in sorted(df["project"].unique()):
        m = re.search(r"\((\d{6,})\)", str(lab))
        rows.append({
            "analysis_label": lab,
            "rev_no": norm_rev(m.group(1)) if m else "",
            "ac_reg": re.sub(r"\s*\(.*\)\s*$", "", str(lab)).strip(),
            "ac_type": str(results.get("ac_type") or "").strip(),
            "workscope": str(results.get("workscope") or "").strip(),
            "event_date": pd.NaT, "delivery_date": pd.NaT,
            "flight_hours": np.nan, "flight_cycles": np.nan,
        })
    out = pd.DataFrame(rows)
    out["event_date"] = pd.to_datetime(out["event_date"])
    out["delivery_date"] = pd.to_datetime(out["delivery_date"])
    return out


def packages_from_analysis(results: dict, meta: pd.DataFrame) -> list:
    """
    Turn validated metadata rows (which carry 'analysis_label') into archive
    packages using the NRC rows and MRM data already held by the analysis.
    Returns [(meta_record, package), ...].
    """
    df = results["df"]
    mrm_dict = results.get("mrm_dict") or {}
    out = []
    for rec in meta.to_dict("records"):
        lab = rec.get("analysis_label")
        rows = df[df["project"] == lab]
        if rows.empty:
            continue
        out.append((rec, build_event_package(rec, rows.reset_index(drop=True), mrm_dict.get(lab))))
    return out
