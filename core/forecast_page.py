"""
core/forecast_page.py
---------------------
The "🔮 Forecast" page: build an archive of past maintenance events, then
forecast likely findings and parts for a future aircraft by age and type.
Called from app.py:   forecast_page.render(HAS_SUPABASE)
"""

import hashlib
import io
import os
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

from core import forecast as fc
from core import forecast_charts as fch
from core.materials import load_mrm, load_rop_db
from core.storage import load_archive, save_event_package, delete_event

SQL_SETUP = """create table if not exists aircraft_events (
  event_id text primary key,
  ac_reg text, ac_type text, workscope text,
  event_date date, delivery_date date,
  flight_hours numeric, flight_cycles numeric, age_years numeric,
  total_nrcs int,
  created_at timestamptz default now()
);
create table if not exists event_defects (
  id bigint generated always as identity primary key,
  event_id text not null references aircraft_events(event_id) on delete cascade,
  defect_key text, location text, damage_type text,
  nrc_count int, total_mhrs numeric
);
create table if not exists event_materials (
  id bigint generated always as identity primary key,
  event_id text not null references aircraft_events(event_id) on delete cascade,
  part_number text, material_description text, uom text, material_type text,
  total_qty numeric, n_calls int, linked_defects text
);
create index if not exists idx_event_defects_event  on event_defects(event_id);
create index if not exists idx_event_materials_event on event_materials(event_id);
alter table aircraft_events  disable row level security;
alter table event_defects    disable row level security;
alter table event_materials  disable row level security;"""


# ── helpers ────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def _rop_db() -> pd.DataFrame:
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data", "rop_database.xlsx")
    try:
        with open(path, "rb") as f:
            return load_rop_db(f)
    except Exception:
        return pd.DataFrame()


def _get_archive(force: bool = False) -> dict:
    if force or "fc_archive" not in st.session_state:
        with st.spinner("Loading the forecast archive..."):
            st.session_state["fc_archive"] = load_archive()
    return st.session_state["fc_archive"]


def _template_bytes() -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        fc.metadata_template().to_excel(w, sheet_name="aircraft_age", index=False)
    return buf.getvalue()


def _excel_bytes(target, res) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        pd.DataFrame([{k: ("" if v is None else v) for k, v in target.items()}]
                     ).to_excel(w, sheet_name="Inputs", index=False)
        if not res["defects"].empty:
            res["defects"].to_excel(w, sheet_name="Likely_findings", index=False)
        if not res["parts"].empty:
            res["parts"].to_excel(w, sheet_name="Parts_to_prepare", index=False)
    return buf.getvalue()


def _short(k: str) -> str:
    return k.replace(" | ", " - ")


# ═══════════════════════════════════════════════════════════════════════════
def render(has_supabase: bool):
    st.title("🔮 Findings & Parts Forecast")
    st.markdown(
        "Estimate which findings a future maintenance event will probably produce, "
        "and which parts to prepare, based on **past events of the same aircraft type** "
        "and how **old and heavily used** each aircraft was at the time."
    )
    if not has_supabase:
        st.warning(
            "The forecast needs the Supabase connection to store its archive of past "
            "events. Add your Supabase credentials to the app secrets, then come back."
        )
        return

    top = st.columns([1, 6])
    reload = top[0].button("🔄 Reload", help="Re-read the archive from Supabase")
    archive = _get_archive(force=reload)
    n_ev = len(archive["events"])
    top[1].caption(f"Archive: **{n_ev}** maintenance events stored.")

    t_fc, t_build, t_trust, t_explore = st.tabs([
        "🔮 Forecast", "📥 Build archive", "🧪 Can I trust it?", "📊 Archive explorer",
    ])
    with t_fc:
        _forecast_tab(archive)
    with t_build:
        _build_tab(archive)
    with t_trust:
        _trust_tab(archive)
    with t_explore:
        _explorer_tab(archive)


# ═══════════════════════════════════════════════════════════════════════════
#  TAB 1 - FORECAST
# ═══════════════════════════════════════════════════════════════════════════
def _forecast_tab(archive: dict):
    ev = archive["events"]
    st.markdown("#### What will the next event probably involve?")
    if ev.empty:
        st.info("The archive is empty. Open **📥 Build archive** to add past events first.")
        return

    types = ev["ac_type"].value_counts()
    type_labels = [f"{t} ({n} events)" for t, n in types.items()]
    c1, c2 = st.columns(2)
    sel = c1.selectbox("Aircraft type", type_labels, key="fc_type")
    ac_type = types.index[type_labels.index(sel)]

    ws_counts = (ev[ev["ac_type"].str.lower() == ac_type.lower()]["workscope"]
                 .replace("", np.nan).dropna().value_counts())
    ws_labels = ["Any workscope"] + [f"{w} ({n})" for w, n in ws_counts.items()]
    ws_sel = c2.selectbox("Workscope", ws_labels, key="fc_ws")
    workscope = "" if ws_sel == "Any workscope" else ws_counts.index[ws_labels.index(ws_sel) - 1]

    a1, a2, a3, a4 = st.columns(4)
    unknown = a1.checkbox("Delivery date unknown", key="fc_unk")
    delivery = a1.date_input("Delivery date", value=date(2015, 1, 1),
                             disabled=unknown, key="fc_del")
    planned = a2.date_input("Planned induction date", value=date.today(), key="fc_plan")
    fh = a3.number_input("Flight hours at induction", min_value=0.0, value=0.0, step=500.0,
                         help="Leave 0 if unknown - it is then ignored.", key="fc_fh")
    fcy = a4.number_input("Flight cycles at induction", min_value=0.0, value=0.0, step=500.0,
                          help="Leave 0 if unknown - it is then ignored.", key="fc_fcy")

    age = None if unknown else fc.age_in_years(delivery, planned)
    if age is not None and age < 0:
        st.warning("The induction date is before the delivery date - age ignored.")
        age = None
    if age is not None:
        a1.caption(f"Age at induction: **{age:.1f} years**")

    with st.expander("⚙️ Advanced settings"):
        s1, s2, s3 = st.columns(3)
        strict = s1.slider("Similarity window", 0.4, 2.0, 1.0, 0.1, key="fc_strict",
                           help="Lower = only very similar aircraft count. Higher = "
                                "almost every past event counts equally. Use the "
                                "'Can I trust it?' tab to see what suits your archive.")
        hi = s2.slider("'Add to min-max' when chance is at least", 0.3, 0.95, 0.7, 0.05, key="fc_hi")
        mid = s3.slider("'Pre-provision' when chance is at least", 0.1, 0.9, 0.4, 0.05, key="fc_mid")

    target = {"ac_type": ac_type, "workscope": workscope, "age_years": age,
              "flight_hours": fh or None, "flight_cycles": fcy or None}
    res = fc.run_forecast(archive, target, strictness=strict, rop_db=_rop_db(), hi=hi, mid=mid)

    st.markdown("---")
    if res["n_events"] < 3:
        st.warning(
            f"Only **{res['n_events']}** past event(s) match {ac_type}"
            f"{' / ' + workscope if workscope else ''}. At least 3 are needed. "
            "Try 'Any workscope', or add more events in **📥 Build archive**."
        )
        return

    used = {"age_years": "age", "flight_hours": "flight hours", "flight_cycles": "flight cycles"}
    feats = [used[f] for f in res["feats"]]
    if not feats:
        st.info("No age or usage was entered, so this shows the **typical** findings for the "
                "type. Enter a delivery date and/or flight hours and cycles to tailor it.")
    conf = fc.confidence_label(res["n_eff"])
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Past events considered", res["n_events"])
    k2.metric("Closely similar events", f"{res['n_eff']:.1f}",
              help="How many past events effectively count after similarity weighting.")
    k3.metric("Confidence", conf, help="High: 10+ similar events. Medium: 5-9. Low: under 5.")
    k4.metric("Matched on", ", ".join(feats) if feats else "type only")

    dfp = res["defects"]
    if not dfp.empty:
        e1, e2 = st.columns(2)
        e1.metric("Expected classified NRCs", f"{dfp['expected_count'].sum():.0f}",
                  help="Sum of the expected count of every finding type. NRCs that could "
                       "not be classified into a location + damage type are not included.")
        e2.metric("Expected manhours on those NRCs", f"{dfp['expected_mhrs'].sum():,.0f}")

    s_find, s_parts, s_age = st.tabs(["🔎 Likely findings", "🔩 Parts to prepare", "📈 How age changes it"])

    # ── Likely findings ────────────────────────────────────────────────────
    with s_find:
        if dfp.empty:
            st.info("No classified findings in the matching events.")
        else:
            st.markdown(
                "Chance that each finding appears. **Bars** are the forecast, **whiskers** the "
                "likely range, and the **diamond** is the plain frequency across all past events. "
                "When a bar sits well right of its diamond, this aircraft's age or usage makes "
                "that finding more likely than usual."
            )
            f1, f2 = st.columns(2)
            min_p = f1.slider("Show findings with a chance of at least (%)", 0, 100, 30, 5, key="fc_minp") / 100
            top_n = f2.slider("Findings shown in chart", 5, 30, 15, key="fc_topn")
            shown = dfp[dfp["probability"] >= min_p]
            if shown.empty:
                st.info("Nothing reaches that chance - lower the threshold.")
            else:
                st.plotly_chart(fch.fig_defect_probability(shown, top_n), width="stretch", theme="streamlit")
                tbl = pd.DataFrame({
                    "Finding": shown["defect_key"].map(_short),
                    "Chance (%)": (shown["probability"] * 100).round(0),
                    "Likely range (%)": [f"{a*100:.0f}-{b*100:.0f}" for a, b in zip(shown["p_low"], shown["p_high"])],
                    "Typical for all ages (%)": (shown["baseline"] * 100).round(0),
                    "Age effect (pts)": ((shown["probability"] - shown["baseline"]) * 100).round(0),
                    "Expected NRCs": shown["expected_count"].round(1),
                    "NRCs if it occurs": shown["count_if_present"].round(1),
                    "Expected manhours": shown["expected_mhrs"].round(1),
                    "Seen in past events": [f"{a} of {b}" for a, b in zip(shown["events_seen"], shown["n_events"])],
                    "Confidence": shown["confidence"],
                })
                st.dataframe(tbl, hide_index=True, width="stretch", height=420, column_config={
                    "Chance (%)": st.column_config.ProgressColumn("Chance", min_value=0, max_value=100, format="%.0f%%"),
                    "Age effect (pts)": st.column_config.NumberColumn(format="%+.0f"),
                })

    # ── Parts ──────────────────────────────────────────────────────────────
    with s_parts:
        parts = res["parts"]
        if parts.empty:
            st.info("The matching events have no material data. Add the MRM file for each "
                    "event when building the archive to get a parts forecast.")
        else:
            st.markdown(
                "Parts these events typically request, checked against your Min-Max list. "
                f"**Add to min-max**: needed with at least {hi:.0%} chance and not min-maxed. "
                f"**Review min-max levels**: min-maxed, but the Max level is below the quantity "
                f"normally needed. **Pre-provision**: at least {mid:.0%} chance and not min-maxed."
            )
            counts = parts["recommendation"].value_counts()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("🎯 Add to min-max", int(counts.get("Add to min-max", 0)))
            m2.metric("⚠️ Review levels", int(counts.get("Review min-max levels", 0)))
            m3.metric("📦 Pre-provision", int(counts.get("Pre-provision for event", 0)))
            m4.metric("No action", int(counts.get("No action", 0)))

            p1, p2 = st.columns(2)
            recs = p1.multiselect("Recommendation", list(fch.REC_COLORS),
                                  default=[r for r in fch.REC_COLORS if r != "No action"], key="fc_recs")
            tps = ["All"] + sorted(parts["material_type"].dropna().astype(str).unique().tolist())
            tsel = p2.selectbox("Material type", tps, key="fc_ptype")
            view = parts[parts["recommendation"].isin(recs)]
            if tsel != "All":
                view = view[view["material_type"].astype(str) == tsel]
            if view.empty:
                st.info("No parts match these filters.")
            else:
                st.plotly_chart(fch.fig_parts_forecast(view, 20), width="stretch", theme="streamlit")
                tbl = pd.DataFrame({
                    "Part number": view["part_number"], "Description": view["material_description"],
                    "UOM": view["uom"], "Type": view["material_type"],
                    "Chance needed (%)": (view["p_needed"] * 100).round(0),
                    "Qty when needed": view["qty_if_needed"].round(2),
                    "Expected qty": view["expected_qty"].round(2),
                    "Min-max status": view["min_max_status"],
                    "Reorder point": view["reorder_point"], "Max level": view["max_level"],
                    "Recommendation": view["recommendation"],
                    "Mostly linked to": view["driven_by"],
                    "Seen in past events": view["events_seen"],
                })
                st.dataframe(tbl, hide_index=True, width="stretch", height=460, column_config={
                    "Chance needed (%)": st.column_config.ProgressColumn("Chance needed", min_value=0, max_value=100, format="%.0f%%"),
                    "Qty when needed": st.column_config.NumberColumn(format="%g"),
                    "Expected qty": st.column_config.NumberColumn(format="%g"),
                    "Reorder point": st.column_config.NumberColumn(format="%g"),
                    "Max level": st.column_config.NumberColumn(format="%g"),
                })

    # ── Age curves ─────────────────────────────────────────────────────────
    with s_age:
        st.markdown(
            "How the chance of a finding changes as aircraft get older (each curve uses "
            "age only; the rug marks show the ages of the past events behind it). "
            "A rising curve is a finding that grows with age; a flat one does not depend on it."
        )
        if dfp.empty:
            st.info("No findings to plot.")
        else:
            keys = dfp.head(30)["defect_key"].tolist()
            picks = st.multiselect("Findings to plot", keys, default=keys[:5],
                                   format_func=_short, key="fc_curve_pick")
            curve = fc.defect_probability_curve(res["events"], archive["defects"], picks, strict)
            if curve.empty:
                st.info("Needs at least 3 past events with different ages (and some findings selected).")
            else:
                st.plotly_chart(
                    fch.fig_age_curves(curve, age, res["events"]["age_years"].dropna().tolist()),
                    width="stretch", theme="streamlit")
                st.caption("Curves are smoothed averages, not guarantees. Where past events are "
                           "sparse (few rug marks) treat the curve as a rough hint.")

    st.download_button("⬇️ Download this forecast (Excel)", _excel_bytes(target, res),
                       file_name="forecast.xlsx", key="fc_dl",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    with st.expander("ℹ️ How is this forecast calculated?"):
        st.markdown(
            "1. Take past events of the **same aircraft type** (and workscope if chosen).\n"
            "2. Give each a **similarity weight** by how close its aircraft was to this one in "
            "age, flight hours and flight cycles - similar aircraft count fully, very different "
            "ones barely count.\n"
            "3. **Chance of a finding** = the weighted share of past events that had it. With "
            "little evidence it is pulled toward the plain frequency, so it never overreacts.\n"
            "4. **Expected parts quantity** = the weighted average quantity per event, "
            "counting events that did not use the part as zero.\n"
            "5. **Min-Max link**: each part is matched to the ROP database (exact part and vendor "
            "code first, then base part number).\n\n"
            "This is a statistical tendency from your own history, not a guarantee for one "
            "aircraft. Use **🧪 Can I trust it?** to see how well it would have predicted your "
            "past events."
        )


# ═══════════════════════════════════════════════════════════════════════════
#  TAB 2 - BUILD ARCHIVE
# ═══════════════════════════════════════════════════════════════════════════
def _build_tab(archive: dict):
    st.markdown("#### Add maintenance events to the archive")
    st.markdown(
        "There are two ways in. **Quick add** reuses the NRC and material data from an analysis "
        "you have just run, so you only add the aircraft's age. **Bulk load** is for older "
        "events you only have as files. Saving a revision again replaces its old copy."
    )
    with st.expander("⚙️ First-time setup: create the archive tables in Supabase"):
        st.markdown("Run this once in the Supabase **SQL Editor**:")
        st.code(SQL_SETUP, language="sql")

    _quick_add_from_analysis(archive)

    st.markdown("---")
    st.markdown("##### 📂 Bulk load older events from files")
    st.markdown("###### Step 1 - Fill in the aircraft age sheet")
    st.markdown(
        "One row per revision: `rev_no`, `ac_reg`, `ac_type` (e.g. A320-200), `workscope`, "
        "`event_date` (induction), `delivery_date`, `flight_hours`, `flight_cycles` at induction. "
        "Dates are needed for age; flight hours and cycles are optional but help."
    )
    st.download_button("⬇️ Download the age sheet template", _template_bytes(),
                       file_name="aircraft_age_template.xlsx", key="fc_tpl",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    meta_file = st.file_uploader("Upload your filled age sheet", type=["xlsx", "xls", "csv"], key="fc_meta")

    st.markdown("###### Step 2 - Upload the event files")
    u1, u2 = st.columns(2)
    mdr_files = u1.file_uploader("NRC files (MDR) - select many", type=["xlsx", "xls"],
                                 accept_multiple_files=True, key="fc_mdr")
    mrm_files = u2.file_uploader("Material request files (MRM) - optional", type=["xlsx", "xls"],
                                 accept_multiple_files=True, key="fc_mrm")

    if meta_file is not None:
        _review_and_save(archive, meta_file, mdr_files or [], mrm_files or [])
    else:
        st.info("Upload the age sheet to continue.")

    _manage_archive(archive)


def _quick_add_from_analysis(archive: dict):
    st.markdown("##### ⚡ Quick add: use the analysis you just ran")
    R = st.session_state.get("results")
    if not R or R.get("df") is None or len(R["df"]) == 0:
        st.info("Run an analysis in **🔬 New analysis** first. Its NRC (MDR) and material (MRM) "
                "data are then reused here, so there is nothing to upload again. This works "
                "within the same session; after a page refresh, run the analysis again.")
        return

    base = fc.analysis_event_rows(R)
    st.markdown(
        f"The analysis contains **{len(base)}** aircraft. Complete the age data below, check the "
        "revision number, then add them. Delivery and induction dates give the age; flight hours "
        "and cycles are optional but sharpen the forecast."
    )
    key = "fc_quick_" + hashlib.md5("|".join(base["analysis_label"]).encode()).hexdigest()[:8]
    cc = st.column_config
    edited = st.data_editor(
        base, hide_index=True, width="stretch", num_rows="fixed", key=key,
        column_config={
            "analysis_label": cc.TextColumn("From analysis", disabled=True),
            "rev_no": cc.TextColumn("Revision no.", help="Needed - it identifies the event."),
            "ac_reg": cc.TextColumn("Aircraft"),
            "ac_type": cc.TextColumn("Type", help="Use the same spelling every time, e.g. A320-200."),
            "workscope": cc.TextColumn("Workscope"),
            "event_date": cc.DateColumn("Induction date", format="YYYY-MM-DD"),
            "delivery_date": cc.DateColumn("Delivery date", format="YYYY-MM-DD"),
            "flight_hours": cc.NumberColumn("Flight hours", min_value=0, step=500),
            "flight_cycles": cc.NumberColumn("Flight cycles", min_value=0, step=500),
        })

    ed = edited.copy()
    ed["rev_no"] = ed["rev_no"].fillna("").astype(str).str.strip()
    ed["ac_type"] = ed["ac_type"].fillna("").astype(str).str.strip()
    incomplete = ed[(ed["rev_no"] == "") | (ed["ac_type"] == "")]
    for r in incomplete["analysis_label"]:
        st.warning(f"{r}: a revision number and an aircraft type are required - skipped until filled in.")
    ok = ed[(ed["rev_no"] != "") & (ed["ac_type"] != "")]
    if ok.empty:
        return
    meta, problems = fc.validate_metadata(ok)
    for pmsg in problems:
        st.warning(pmsg)
    if meta.empty:
        return

    existing = set(archive["events"]["event_id"]) if not archive["events"].empty else set()
    n_over = int(meta["rev_no"].isin(existing).sum())
    if n_over:
        st.caption(f"{n_over} of these revisions are already in the archive and will be replaced.")
    if st.button(f"💾 Add {len(meta)} aircraft to the forecast archive", type="primary", key="fc_quick_save"):
        results = []
        for rec, pkg in fc.packages_from_analysis(R, meta):
            try:
                good, msg = save_event_package(pkg)
            except Exception as e:
                good, msg = False, str(e)[:200]
            results.append({"Revision": rec["rev_no"], "Aircraft": rec["ac_reg"],
                            "Saved": "✅" if good else "❌", "Detail": msg})
        st.dataframe(pd.DataFrame(results), hide_index=True, width="stretch")
        _get_archive(force=True)
        if results and all(r["Saved"] == "✅" for r in results):
            st.success("Saved. The forecast now includes these events.")
        else:
            st.error("Some events failed - see the table. If a table does not exist, run the setup SQL above first.")


def _review_and_save(archive, meta_file, mdr_files, mrm_files):
    try:
        if meta_file.name.lower().endswith(".csv"):
            raw = pd.read_csv(meta_file, dtype={"rev_no": str})
        else:
            raw = pd.read_excel(meta_file, dtype={"rev_no": str})
    except Exception as e:
        st.error(f"Could not read the age sheet: {e}")
        return
    meta, problems = fc.validate_metadata(raw)
    for pmsg in problems:
        st.warning(pmsg)
    if meta.empty:
        return

    mdr_by = {fc.rev_from_filename(f.name): f for f in mdr_files}
    mrm_by = {fc.rev_from_filename(f.name): f for f in mrm_files}
    existing = set(archive["events"]["event_id"]) if not archive["events"].empty else set()

    st.markdown("###### Step 3 - Review and save")
    review = pd.DataFrame({
        "Revision": meta["rev_no"], "Aircraft": meta["ac_reg"], "Type": meta["ac_type"],
        "Age (y)": meta["age_years"], "FH": meta["flight_hours"], "FC": meta["flight_cycles"],
        "MDR file": ["✅" if r in mdr_by else "❌ missing" for r in meta["rev_no"]],
        "MRM file": ["✅" if r in mrm_by else "- none" for r in meta["rev_no"]],
        "In archive": ["will overwrite" if r in existing else "new" for r in meta["rev_no"]],
    })
    st.dataframe(review, hide_index=True, width="stretch")
    stray = [r for r in list(mdr_by) + list(mrm_by) if r not in set(meta["rev_no"])]
    if stray:
        st.warning("Uploaded files with no row in the age sheet (ignored): " + ", ".join(sorted(set(map(str, stray)))))

    ready = [m for m in meta.to_dict("records") if m["rev_no"] in mdr_by]
    if st.button(f"💾 Process and save {len(ready)} event(s)", type="primary",
                 disabled=not ready, key="fc_save"):
        bar, results = st.progress(0.0), []
        for i, m in enumerate(ready):
            rev = m["rev_no"]
            try:
                mdr = fc.read_mdr(io.BytesIO(mdr_by[rev].getvalue()))
                mrm = load_mrm(io.BytesIO(mrm_by[rev].getvalue())) if rev in mrm_by else None
                ok, msg = save_event_package(fc.build_event_package(m, mdr, mrm))
            except Exception as e:
                ok, msg = False, str(e)[:200]
            results.append({"Revision": rev, "Saved": "✅" if ok else "❌", "Detail": msg})
            bar.progress((i + 1) / len(ready))
        st.dataframe(pd.DataFrame(results), hide_index=True, width="stretch")
        _get_archive(force=True)
        if all(r["Saved"] == "✅" for r in results):
            st.success("All events saved. The forecast now includes them.")
        else:
            st.error("Some events failed - see the table. If it says a table does not exist, "
                     "run the setup SQL above first.")


def _manage_archive(archive):
    ev = archive["events"]
    st.markdown("---")
    st.markdown("##### Events currently in the archive")
    if ev.empty:
        st.caption("Nothing stored yet.")
        return
    show = ev.sort_values("event_date", ascending=False)[
        ["event_id", "ac_reg", "ac_type", "workscope", "event_date", "age_years",
         "flight_hours", "flight_cycles", "total_nrcs"]]
    st.dataframe(show, hide_index=True, width="stretch", height=300)
    d1, d2 = st.columns([3, 1])
    pick = d1.selectbox("Remove an event", ev["event_id"].tolist(), key="fc_del_pick")
    if d2.button("🗑️ Delete", key="fc_del_btn"):
        if delete_event(pick):
            _get_archive(force=True)
            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════
#  TAB 3 - CAN I TRUST IT?
# ═══════════════════════════════════════════════════════════════════════════
def _trust_tab(archive: dict):
    ev, df = archive["events"], archive["defects"]
    st.markdown("#### Would this forecast have predicted your past events?")
    st.markdown(
        "Each past event is hidden in turn, forecast from all the **other** events of the same "
        "type, and compared with what really happened. Two methods compete: the **age-adjusted** "
        "forecast the app uses, and a **plain frequency** that ignores age. If age-adjusted is "
        "not clearly better, age is not informing the forecast yet - either there are too few "
        "events, or age genuinely does not drive these findings."
    )
    if len(ev) < 8:
        st.info(f"The archive has {len(ev)} events. At least about 8 of one aircraft type are "
                "needed for a meaningful test.")
        return

    b1, b2 = st.columns(2)
    thr = b1.slider("Count a finding as 'predicted' when chance is at least", 0.2, 0.9, 0.5, 0.05, key="fc_thr")
    strict = b2.slider("Similarity window", 0.4, 2.0, 1.0, 0.1, key="fc_bt_strict")
    if st.button("▶ Run backtest", type="primary", key="fc_bt_run"):
        with st.spinner("Testing against your past events..."):
            st.session_state["fc_bt"] = fc.backtest(ev, df, strictness=strict, threshold=thr)
            st.session_state["fc_bt_cfg"] = (strict, thr)
    bt = st.session_state.get("fc_bt")
    if bt is None:
        return
    if not bt:
        st.warning("Not enough events of the same type to test (each needs at least 4 others).")
        return

    s = bt["summary"]
    imp, wins = s["improvement_pct"], s["wins_age"] / s["n_events"]
    if (bt["per_event"]["features_used"] == "none").all():
        st.warning("None of the stored events has age, flight-hour or flight-cycle data, so the "
                   "age-adjusted forecast is identical to plain frequency and this test cannot "
                   "show whether age matters. Add delivery/event dates or FH/FC in the age sheet "
                   "(📥 Build archive) and re-save the events.")
        return
    if s["n_events"] < 10:
        st.warning(f"Only {s['n_events']} events could be tested - treat the result as a hint, not proof.")
    if imp >= 2 and wins >= 0.55:
        st.success(f"✅ Age and usage are helping: the age-adjusted forecast was more accurate "
                   f"than plain frequency by {imp:.1f}% and won on {s['wins_age']} of {s['n_events']} events.")
    elif imp > -1:
        st.info(f"➖ Age and usage are not clearly helping yet ({imp:+.1f}%, won "
                f"{s['wins_age']} of {s['n_events']}). The forecast is still a sound 'typical "
                "findings for this type' estimate; more events may reveal an age effect.")
    else:
        st.warning(f"⚠️ Age weighting did worse than plain frequency ({imp:+.1f}%). Try a wider "
                   "similarity window, or rely on the plain frequency until more events are added.")

    m = st.columns(4)
    m[0].metric("Events tested", s["n_events"])
    m[1].metric("Error: age-adjusted", f"{s['brier_age']:.3f}", help="Average squared error of the chances. Lower is better.")
    m[2].metric("Error: plain frequency", f"{s['brier_plain']:.3f}")
    m[3].metric("Improvement", f"{imp:+.1f}%")
    q = st.columns(4)
    q[0].metric("Precision (age-adj.)", f"{s['precision_age']:.0%}", help="Of the findings it predicted, how many happened.")
    q[1].metric("Recall (age-adj.)", f"{s['recall_age']:.0%}", help="Of the findings that happened, how many it predicted.")
    q[2].metric("Precision (plain)", f"{s['precision_plain']:.0%}")
    q[3].metric("Recall (plain)", f"{s['recall_plain']:.0%}")

    st.plotly_chart(fch.fig_calibration(bt["calibration"]), width="stretch", theme="streamlit")
    st.caption("Points near the dashed line mean the chances are honest: findings forecast at "
               "70% really happen about 70% of the time. Points under the line mean over-confidence.")

    st.markdown("##### Which similarity window suits this archive?")
    if st.button("🔍 Scan window sizes", key="fc_scan_btn"):
        with st.spinner("Scanning..."):
            st.session_state["fc_scan"] = fc.backtest_scan(ev, df, threshold=thr)
    scan = st.session_state.get("fc_scan")
    if scan is not None and not scan.empty:
        st.plotly_chart(fch.fig_strictness_scan(scan), width="stretch", theme="streamlit")
        best = scan.sort_values("improvement_pct", ascending=False).iloc[0]
        st.caption(f"Best on this archive: window **{best['strictness']}** "
                   f"({best['improvement_pct']:+.1f}%). With few events this can be noisy - "
                   "prefer a window that is good across neighbouring values.")

    with st.expander("Per-event results"):
        st.dataframe(bt["per_event"].round(3), hide_index=True, width="stretch")


# ═══════════════════════════════════════════════════════════════════════════
#  TAB 4 - ARCHIVE EXPLORER
# ═══════════════════════════════════════════════════════════════════════════
def _explorer_tab(archive: dict):
    ev, df = archive["events"], archive["defects"]
    st.markdown("#### What does your history look like?")
    if ev.empty:
        st.info("The archive is empty. Open **📥 Build archive** to add events.")
        return
    st.markdown("Explore the stored events before trusting a forecast: how findings change with "
                "aircraft age, and which findings appear in older versus younger aircraft.")
    types = sorted(ev["ac_type"].unique())
    sel = st.multiselect("Aircraft types", types, default=types, key="fc_ex_types")
    e = ev[ev["ac_type"].isin(sel)]
    if e.empty:
        st.info("Select at least one type.")
        return

    if e["age_years"].notna().sum() >= 2:
        st.plotly_chart(fch.fig_archive_scatter(e), width="stretch", theme="streamlit")
    else:
        st.info("Age data is needed on at least 2 events to plot findings against age.")

    freq, nb = fc.defect_by_age_band(e, df[df["event_id"].isin(e["event_id"])], top_n=15)
    if not freq.empty and len(nb) >= 2:
        st.plotly_chart(fch.fig_defect_age_heatmap(freq, nb), width="stretch", theme="streamlit")
        st.caption("Each cell is the share of events in that age band that had the finding. "
                   "Bands with few events (small n) are unreliable.")
    elif not freq.empty:
        st.caption("The heatmap needs events in at least two different age bands.")
