"""Corner dashboard (Stage 6): "what will Arsenal do on this corner?".

    .venv/Scripts/python.exe -m streamlit run apps/dashboard.py

Tabs: Playbook (routine cards), Corner explorer (any corner as a 2D diagram), Predict
(ranked distributions for a corner's setup + most similar past corners) and Model quality
(grouped cross-validation vs baselines, reliability).

Data: a corners folder (default data/corners). If it is empty or missing, a SYNTHETIC demo
season is generated into data/_demo_dashboard/corners and labelled as synthetic everywhere.
Environment: SETPIECE_DASHBOARD_ROOT (project root), SETPIECE_DASHBOARD_DEMO_N (demo size).
All logic is in `setpiece.dashboard_data`; this file is UI only.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import altair as alt
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from setpiece import dashboard_data as dd
from setpiece.predict.evaluate import METHODS
from setpiece.predict.models import TARGET_TITLES
from setpiece.viz.corner_plot import ARS_RED, DEF_EDGE, plot_corner

ROOT = Path(os.environ.get("SETPIECE_DASHBOARD_ROOT", Path(__file__).resolve().parent.parent))
DEMO_N = int(os.environ.get("SETPIECE_DASHBOARD_DEMO_N", dd.DEMO_N))
INK = "#1B1B1B"
MUTED = "#6B7280"
METHOD_COLOURS = {"global": "#9CA3AF", "taker": "#4B5563", "lgbm": ARS_RED, "logreg": DEF_EDGE}
TOP_K = 6

st.set_page_config(page_title="Arsenal corner dashboard", layout="wide")


def _show(fig) -> None:
    st.pyplot(fig)
    plt.close(fig)


def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def bar_chart(df: pd.DataFrame, title: str = "", height_per_row: int = 26) -> alt.Chart:
    """Horizontal ranked bars (Arsenal red); a text marker flags what actually happened."""
    df = df.copy()
    df["pct"] = df["prob"].map(lambda p: f"{p:.0%}")
    happened = df["is_actual"] if "is_actual" in df else pd.Series(False, index=df.index)
    df["note"] = df["pct"] + happened.map(lambda a: "  < happened" if a else "")
    order = df["label"].tolist()
    base = alt.Chart(df).encode(
        y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("prob:Q", title=None, scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", tickCount=5, grid=True, gridColor="#EEEEEE")),
        tooltip=[alt.Tooltip("label:N", title="class"), alt.Tooltip("prob:Q", format=".1%")],
    )
    bars = base.mark_bar(color=ARS_RED, cornerRadiusEnd=4, size=16)
    text = base.mark_text(align="left", dx=4, color=INK, fontSize=11).encode(text="note:N")
    return (bars + text).properties(
        title=title, height=max(60, height_per_row * len(df))
    ).configure_view(strokeWidth=0).configure_title(anchor="start", fontSize=13)


def synthetic_tag(src) -> str:
    return " [SYNTHETIC]" if src.is_synthetic else ""


# ----------------------------------------------------------------------------- cached work


@st.cache_resource(show_spinner="Generating a synthetic demo season...")
def demo_dir(root: str, n: int) -> str:
    return str(dd.ensure_demo_season(Path(root) / dd.DEMO_DIR, n=n))


@st.cache_resource(show_spinner="Loading corners...")
def load(corners_dir: str, sig: tuple, is_demo: bool):
    return dd.load_source(corners_dir, is_demo)


@st.cache_resource(show_spinner="Clustering routines...")
def playbook(corners_dir: str, sig: tuple, is_demo: bool, k: int | None):
    return dd.build_playbook_state(load(corners_dir, sig, is_demo).records, k=k)


@st.cache_data(show_spinner=False, max_entries=200)
def routine_png(corners_dir: str, sig: tuple, is_demo: bool, k: int | None,
                filt: dd.CornerFilter, rid: str) -> bytes:
    state = playbook(corners_dir, sig, is_demo, k)
    recs = dd.filter_records(state.tagged, filt)
    desc = next(d for d in dd.routine_summaries(state, recs) if d["routine_id"] == rid)
    return dd.routine_diagram_png(state, recs, desc)


@st.cache_resource(show_spinner="Training the predictor (leaving this match out)...",
                   max_entries=32)
def predictor(corners_dir: str, sig: tuple, is_demo: bool, k: int | None,
              exclude_match: str | None, model: str):
    state = playbook(corners_dir, sig, is_demo, k)
    return dd.train_excluding_match(state.tagged, exclude_match, model=model)


# ----------------------------------------------------------------------------- sidebar

st.sidebar.title("Arsenal corners")
real_dir_text = st.sidebar.text_input("Corners folder", str(dd.DEFAULT_CORNERS_DIR),
                                      key="corners_dir")
real_dir = Path(real_dir_text)
if not real_dir.is_absolute():
    real_dir = ROOT / real_dir
n_real = dd.count_corner_files(real_dir)
mode = st.sidebar.radio("Data", ["Corners folder", "Synthetic demo"],
                        index=0 if n_real else 1, key="mode",
                        help="The demo generates a small SYNTHETIC season for trying the app.")
if mode == "Corners folder" and not n_real:
    st.sidebar.warning(f"No corner JSONs in {real_dir}. Switch to the synthetic demo.")

is_demo = mode == "Synthetic demo"
try:
    cdir = demo_dir(str(ROOT), DEMO_N) if is_demo else str(real_dir)
    sig = dd.dataset_signature(cdir)
    src = load(cdir, sig, is_demo)
except FileNotFoundError as e:
    st.info(f"{e}. Put CornerRecord JSONs in the folder or use the synthetic demo.")
    st.stop()
except ValueError as e:  # out of scope, duplicates, real/synthetic mix
    st.error(f"Corners rejected: {e}")
    st.stop()

if src.is_synthetic:
    st.sidebar.error("SYNTHETIC data in use")
st.sidebar.caption(f"{len(src.records)} corners, {src.n_matches} matches from `{cdir}`")

k_choice = st.sidebar.selectbox("Routines (k)", ["auto"] + list(range(2, 13)), key="k",
                                help="Number of playbook routines; auto picks by silhouette.")
K = None if k_choice == "auto" else int(k_choice)

opts = dd.filter_options(src.records)
st.sidebar.subheader("Filters")
st.sidebar.caption("Apply to the Playbook and Corner explorer tabs.")
f_seasons = st.sidebar.multiselect("Season", opts["seasons"], key="f_season")
f_sides = st.sidebar.multiselect("Side", opts["sides"], key="f_side")
f_takers = st.sidebar.multiselect("Taker", opts["takers"], key="f_taker")
jover_labels = {dd.JOVER_ALL: "All", dd.JOVER_ONLY: "Jover era (Jul 2021+)",
                dd.JOVER_BEFORE: "Before Jover"}
f_jover = st.sidebar.selectbox("Set-piece coach era", list(jover_labels),
                               format_func=jover_labels.get, key="f_jover")
FILT = dd.CornerFilter(tuple(f_seasons), tuple(f_sides), tuple(f_takers), f_jover)

state = playbook(cdir, sig, is_demo, K)
filtered = dd.filter_records(state.tagged, FILT)
names = state.names

st.title("What will Arsenal do on this corner?" + synthetic_tag(src))
if src.is_synthetic:
    st.error(dd.SYNTHETIC_BANNER)

tab_pb, tab_ex, tab_pr, tab_mq = st.tabs(["Playbook", "Corner explorer", "Predict",
                                          "Model quality"])

# ----------------------------------------------------------------------------- playbook
with tab_pb:
    st.subheader("Playbook" + synthetic_tag(src))
    sil = state.clusters.silhouette
    st.caption(
        f"{state.clusters.k} routines clustered on all {len(state.tagged)} corners "
        f"(Ward, silhouette {sil:.2f})." if sil is not None else
        f"{state.clusters.k} routines on {len(state.tagged)} corners."
    )
    st.caption(f"Showing {len(filtered)} corners" + (" (filtered)." if FILT.active else ".")
               + " Routines are unsupervised clusters; names are generated, review them.")
    summaries = dd.routine_summaries(state, filtered)
    if not summaries:
        st.info("No corners match the filters.")
    else:
        overview = pd.DataFrame([{
            "routine": d["routine_id"], "name": d["name"], "corners": d["count"],
            "share": _pct(d["share"]),
            "delivery": ", ".join(f"{dd.pretty_label('delivery', k)} {_pct(v)}"
                                  for k, v in list(d["delivery"].items())[:2]),
            "zone": ", ".join(f"{dd.pretty_label('zone', k)} {_pct(v)}"
                              for k, v in list(d["target_zone"].items())[:2]),
            "first contact": ", ".join(f"{k} {_pct(v)}"
                                       for k, v in list(d["first_contact"].items())[:2]),
            "shots/corner": _pct(d["shots_per_corner"]),
        } for d in summaries])
        st.dataframe(overview, hide_index=True, width="stretch")

        for d in summaries:
            rid = d["routine_id"]
            with st.container(border=True):
                st.markdown(f"### {rid}: {d['name']}")
                c1, c2 = st.columns([3, 2])
                with c1:
                    st.image(routine_png(cdir, sig, is_demo, K, FILT, rid),
                             caption=f"Average setup and runs of {rid}" + synthetic_tag(src),
                             width="stretch")
                with c2:
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Corners", d["count"])
                    m2.metric("Share", _pct(d["share"]))
                    m3.metric("Shots/corner", _pct(d["shots_per_corner"]))
                    st.altair_chart(bar_chart(dd.mix_frame(d["delivery"], "delivery"),
                                              "Delivery mix"), width="stretch")
                    st.altair_chart(bar_chart(dd.mix_frame(d["target_zone"], "zone"),
                                              "Target zone mix"), width="stretch")
                    st.markdown(
                        f"**Usual targets:** "
                        f"{', '.join(f'{k} {_pct(v)}' for k, v in d['first_contact'].items()) or '-'}"
                        f"  \n**Run signature:** {dd.run_signature_text(d)}"
                        f"  \n**Takers:** "
                        f"{', '.join(f'{k} {_pct(v)}' for k, v in d['taker_side'].items()) or '-'}"
                        f"  \n**Goals/corner:** {_pct(d['goals_per_corner'])} "
                        f"({d['matches']} matches, seasons {', '.join(d['seasons'])})"
                    )

# ----------------------------------------------------------------------------- explorer
with tab_ex:
    st.subheader("Corner explorer" + synthetic_tag(src))
    if not filtered:
        st.info("No corners match the filters.")
    else:
        by_id = {r.corner_id: r for r in filtered}
        cid = st.selectbox("Corner", list(by_id), key="ex_corner",
                           format_func=lambda c: dd.corner_option_label(by_id[c]))
        rec = by_id[cid]
        true_side = st.toggle("Show true side (un-mirror left corners)", value=False,
                              key="ex_true_side")
        c1, c2 = st.columns([3, 2])
        with c1:
            _show(plot_corner(rec, true_side=true_side))
        with c2:
            st.markdown(f"**Routine:** {state.label(rec.routine_id)}")
            st.dataframe(dd.record_fields(rec, names), hide_index=True,
                         width="stretch")
            runs = dd.runs_frame(rec)
            if len(runs):
                st.markdown("**Runs**")
                st.dataframe(runs, hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- predict
with tab_pr:
    st.subheader("Predict from the setup" + synthetic_tag(src))
    st.caption("Uses only what is known before the kick (positions, taker, side, defence, "
               "match context). The model is retrained without the selected corner's match, "
               "so predictions on known corners are out-of-sample.")
    all_by_id = {r.corner_id: r for r in state.tagged}
    pc1, pc2, pc3 = st.columns([3, 1, 1])
    with pc1:
        how = st.radio("Setup", ["Pick a corner", "Upload a CornerRecord JSON"],
                       horizontal=True, key="pr_how")
    with pc2:
        model_kind = st.radio("Model", ["lgbm", "logreg"], horizontal=True, key="pr_model")
    with pc3:
        top_k = st.slider("Top k", 3, 10, TOP_K, key="pr_topk")

    rec = None
    if how == "Pick a corner":
        pid = st.selectbox("Corner", list(all_by_id), key="pr_corner",
                           format_func=lambda c: dd.corner_option_label(all_by_id[c]))
        rec = all_by_id[pid]
    else:
        up = st.file_uploader("CornerRecord JSON", type=["json"], key="pr_upload")
        if up is not None:
            try:
                rec = dd.parse_uploaded_record(up.getvalue(), state.tagged)
            except Exception as e:  # noqa: BLE001 - show validation errors to the user
                st.error(f"Rejected: {e}")
        else:
            st.info("Upload a corner record (data/corners/*.json format).")

    model = None
    if rec is not None:
        try:
            model, n_train = predictor(cdir, sig, is_demo, K, rec.match_id, model_kind)
        except ValueError as e:
            st.error(str(e))
    if model is not None:
        dists = dd.predict_all(model, rec)
        known = rec.corner_id in all_by_id
        actual = dd.actual_labels(rec) if known else {}
        st.caption(f"Trained {model_kind} on {n_train} corners (match {rec.match_id} "
                   "left out)." + (" SYNTHETIC training data." if src.is_synthetic else ""))
        st.markdown("**Most likely:** " + dd.headline(dists, names))

        c1, c2 = st.columns([2, 3])
        with c1:
            _show(plot_corner(dd.setup_only(rec), true_side=False, show_zones=True))
            st.caption("The setup the model sees (post-kick fields hidden).")
        with c2:
            g = st.columns(2)
            for i, (t, dist) in enumerate(dists.items()):
                df = dd.distribution_frame(dist, t, top_k=top_k, actual=actual.get(t),
                                           routine_names=names)
                with g[i % 2]:
                    st.altair_chart(bar_chart(df, TARGET_TITLES.get(t, t)),
                                    width="stretch")
            if known:
                st.caption("'< happened' marks what actually happened on this corner.")

        st.markdown("**Most similar past corners** (setup distance: mean metres per "
                    "attacker after optimal matching; same match excluded)")
        st.dataframe(dd.similar_corners(rec, state.tagged, k=5, routine_names=names),
                     hide_index=True, width="stretch")
        if known:
            with st.expander("What actually happened"):
                _show(plot_corner(rec, true_side=False))

# ----------------------------------------------------------------------------- quality
with tab_mq:
    st.subheader("Model quality" + synthetic_tag(src))
    st.warning(dd.sample_size_note(state.tagged, src.source))
    q1, q2 = st.columns([1, 2])
    with q1:
        n_splits = st.slider("Folds (GroupKFold by match)", 2, 10, 5, key="mq_splits")
    with q2:
        methods = st.multiselect("Methods", list(METHODS), default=list(METHODS),
                                 key="mq_methods",
                                 help="global / taker = frequency baselines the model must beat")
    key = ("cv", cdir, sig, K, n_splits, tuple(methods))
    if st.button("Run cross-validation", key="mq_run", disabled="global" not in methods):
        with st.spinner("Cross-validating..."):
            st.session_state[key] = dd.run_cross_validation(state.tagged, n_splits, methods)
    if "global" not in methods:
        st.caption("Keep the 'global' baseline: skill scores are relative to it.")
    res = st.session_state.get(key)
    if res is None:
        st.info("Press the button to run cross-validation (a few seconds per 100 corners).")
    else:
        st.markdown("**Log loss** (lower is better; best per question in bold in the full "
                    "table)")
        st.dataframe(dd.skill_pivot(res, "log_loss").round(3), width="stretch")
        st.markdown("**Top-1 accuracy**")
        st.dataframe(dd.skill_pivot(res, "top1").round(3), width="stretch")
        with st.expander("Full metrics table"):
            st.dataframe(dd.metrics_table(res).round(3), hide_index=True,
                         width="stretch")
        tgt = st.selectbox("Reliability for", list(res.classes),
                           format_func=lambda t: TARGET_TITLES.get(t, t), key="mq_target")
        rel = res.reliability[res.reliability["target"] == tgt]
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
            color="#BBBBBB", strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
        doms = [m for m in METHODS if m in rel["method"].unique()]
        lines = alt.Chart(rel).mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=2
                                         ).encode(
            x=alt.X("confidence:Q", title="Predicted probability of top class",
                    scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("accuracy:Q", title="Observed frequency", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("method:N", scale=alt.Scale(
                domain=doms, range=[METHOD_COLOURS[m] for m in doms]), title="Method"),
            tooltip=["method", alt.Tooltip("confidence:Q", format=".2f"),
                     alt.Tooltip("accuracy:Q", format=".2f"), "n"],
        )
        st.altair_chart((diag + lines).properties(
            title=f"Reliability: {TARGET_TITLES.get(tgt, tgt)}" + synthetic_tag(src),
            height=380), width="stretch")
        st.caption("Points on the dashed line = well calibrated. Bins with few corners "
                   "jump around; hover for n.")
