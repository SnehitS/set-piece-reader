"""Corner labeller (Phase 2/3): fix what the vision got wrong and save a verified corner.

    .venv/Scripts/python.exe -m streamlit run apps/labeler.py

For each corner in `data/meta/corners_index.csv`: step through the clip frame by frame
next to the 2D radar, name tracks from the match lineup, fix ID switches / teams, set the
kick frame, override fields, preview the corner diagram and save:
`data/labels/{corner_id}.edits.json` + `data/corners/{corner_id}.json`.

Demo mode writes synthetic corners (with typical vision mistakes) to `data/_demo/` and
labels those instead. Set SETPIECE_LABELER_ROOT to use another project root.
All logic is in `setpiece.labeling.store`; this file is UI only.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from setpiece.labeling import store
from setpiece.labeling.store import DataPaths, LabelSession, Overrides
from setpiece.scope import OutOfScopeError
from setpiece.viz.corner_plot import plot_corner
from setpiece.viz.radar import plot_frame

ROOT = Path(os.environ.get("SETPIECE_LABELER_ROOT", Path(__file__).resolve().parent.parent))
AUTO = "(auto)"
BADGE = {"labelled": "[done]", "unlabelled": "[todo]", "missing_tracks": "[no tracks]",
         "missing_clip": "[no clip]"}
ZONES = ["SHORT", "NEAR_POST", "GK_AREA", "FAR_POST", "PEN_SPOT", "EDGE_BOX", "BEYOND_FAR",
         "OTHER"]
DELIVERIES = ["SHORT", "INSWING", "OUTSWING", "DRIVEN", "UNKNOWN"]

st.set_page_config(page_title="Corner labeller", layout="wide")


def _show(fig) -> None:
    st.pyplot(fig)
    plt.close(fig)


def _opt(label: str, options: list, current, key: str):
    """Selectbox with an '(auto)' first entry mapping to None."""
    opts = [AUTO] + [o for o in options if o != AUTO]
    if current is not None and current not in opts:
        opts.append(current)
    v = st.selectbox(label, opts, index=opts.index(current) if current is not None else 0,
                     key=key)
    return None if v == AUTO else v


# ----------------------------------------------------------------------------- sidebar

st.sidebar.title("Corner labeller")
real_paths = DataPaths(ROOT)
demo = st.sidebar.toggle("Demo mode (synthetic corners)", value=not real_paths.index.exists(),
                         key="demo")
paths = DataPaths(ROOT / "data" / "_demo") if demo else real_paths

try:
    if demo:
        index = store.write_demo_dataset(paths)
    else:
        index = store.load_index(paths.index)
except FileNotFoundError:
    st.sidebar.error(f"No corners index at {paths.index}.")
    st.info("Create `data/meta/corners_index.csv` (see `corners_index.example.csv`) or "
            "turn on demo mode.")
    st.stop()
except (OutOfScopeError, ValueError) as e:
    st.sidebar.error("Corners index rejected.")
    st.error(str(e))
    st.stop()

prog = store.progress(paths, index)
summary = store.progress_summary(prog)
st.sidebar.progress(summary["labelled"] / max(summary["total"], 1),
                    text=f"{summary['labelled']} / {summary['total']} labelled")
st.sidebar.caption(
    f"todo {summary['unlabelled']} | no tracks {summary['missing_tracks']} | "
    f"no clip {summary['missing_clip']}"
)
status_filter = st.sidebar.multiselect("Show", list(BADGE), default=list(BADGE), key="filter",
                                       format_func=lambda s: BADGE[s])
shown = prog[prog["status"].isin(status_filter)]
if shown.empty:
    st.info("No corners match the filter.")
    st.stop()
status_of = dict(zip(prog["corner_id"], prog["status"]))
corner_id = st.sidebar.selectbox(
    "Corner", shown["corner_id"].tolist(), key="corner",
    format_func=lambda c: f"{BADGE[status_of[c]]} {c}",
)
with st.sidebar.expander("All corners"):
    st.dataframe(prog[["corner_id", "status", "has_clip", "has_tracks", "has_lineup"]],
                 hide_index=True)

meta = store.meta_for(index, corner_id)
clip = store.find_clip(paths, corner_id)

# ----------------------------------------------------------------------------- session

st.title(f"{corner_id}  ({meta.side} corner)")
if status_of[corner_id] in ("missing_clip", "missing_tracks"):
    if clip is None:
        st.warning(f"No clip at `{paths.clip(corner_id)}`. Cut it with `setpiece.ingest.clips`.")
    else:
        st.warning(
            f"No tracks at `{paths.tracks(corner_id)}`. Run:\n\n"
            f"`python -m setpiece.vision.pipeline {paths.clip(corner_id)} --side {meta.side} "
            f"--attacking-right --out {paths.tracks(corner_id)}`"
        )
        img = store.read_video_frame(clip, 0)
        if img is not None:
            st.image(img, caption="clip frame 0")
    st.stop()

skey = f"session::{paths.root}::{corner_id}"
if skey not in st.session_state:
    st.session_state[skey] = LabelSession.open(paths, meta, remap=True)
sess: LabelSession = st.session_state[skey]
tracks = sess.tracks
if sess.skipped:
    st.warning(f"{len(sess.skipped)} saved edit(s) no longer apply to these tracks "
               "and were skipped.")

lineup = sess.lineup
if lineup is None:
    st.info(f"No lineup at `{paths.lineup(meta.match_id)}`; names are free text.")
    if st.button("Create lineup template", key="mk_lineup"):
        store.write_lineup_template(paths, meta.match_id)
        sess.lineup = store.load_lineup(paths, meta.match_id)
        st.rerun()
names_att = lineup.names("att") if lineup else []
names_def = lineup.names("def") if lineup else []
all_names = [""] + names_att + names_def

# ----------------------------------------------------------------------------- frame view

frames = store.frame_list(tracks)
kf = store.kick_frame(tracks)
fkey = f"frame::{corner_id}"
if fkey not in st.session_state or st.session_state[fkey] not in range(frames[0], frames[-1] + 1):
    st.session_state[fkey] = kf
frame = st.slider("Frame", frames[0], frames[-1], key=fkey)
t = store.t_of_frame(tracks, frame)
st.caption(f"frame {frame} | t = {t:+.2f} s | kick frame {kf}")

c_vid, c_radar = st.columns(2)
with c_vid:
    if clip is not None:
        img = store.read_video_frame(clip, frame)
        if img is not None:
            st.image(img, caption=f"clip frame {frame}", width="stretch")
        else:
            st.warning("Could not read this frame from the clip.")
    else:
        st.info("No clip for this corner: radar only.")
with c_radar:
    if pd.notna(t):
        _show(plot_frame(tracks, t=t, title=f"t = {t:+.2f} s"))

# ----------------------------------------------------------------------------- tracks table

st.subheader("Tracks at this frame")
at = store.rows_at_frame(tracks, frame)
dups = store.duplicate_names(tracks)
if dups:
    st.error(f"Same name on two tracks in one frame: {', '.join(dups)}")
edited = st.data_editor(
    at,
    key=f"editor::{corner_id}::{frame}::{len(sess.ops)}",
    hide_index=True,
    disabled=["track_id", "x", "y"],
    column_config={
        "name": st.column_config.SelectboxColumn("name", options=all_names) if lineup
        else st.column_config.TextColumn("name"),
        "team": st.column_config.SelectboxColumn("team", options=list(store.PLAYER_TEAMS)),
        "kind": st.column_config.SelectboxColumn("kind", options=list(store.PLAYER_KINDS)),
        "x": st.column_config.NumberColumn("x", format="%.1f"),
        "y": st.column_config.NumberColumn("y", format="%.1f"),
    },
)
if st.button("Apply table changes (whole tracks)", key="apply_table"):
    n = 0
    for (_, old), (_, new) in zip(at.iterrows(), edited.iterrows()):
        tid = int(old["track_id"])
        if new["kind"] != old["kind"]:
            sess.apply("set_kind", at_frame=frame, track_id=tid, kind=new["kind"]); n += 1
        if new["team"] != old["team"]:
            sess.apply("set_team", at_frame=frame, track_id=tid, team=new["team"]); n += 1
        if (new["name"] or "") != (old["name"] or ""):
            sess.apply("assign_name", at_frame=frame, track_id=tid, name=new["name"] or ""); n += 1
    st.toast(f"applied {n} edit(s)")
    st.rerun()

track_ids = sorted(int(i) for i in tracks["track_id"].unique() if i != store.BALL_TRACK_ID)
here = [int(i) for i in at["track_id"]]
c1, c2, c3 = st.columns(3)
with c1:
    a = st.selectbox("Track A", track_ids, key="track_a",
                     format_func=lambda i: f"{i}{'' if i in here else ' (not in frame)'}")
    nm = st.selectbox("Name for A", all_names, key="name_a") if lineup else \
        st.text_input("Name for A", key="name_a")
    if st.button("Assign name to A", key="assign"):
        sess.apply("assign_name", at_frame=frame, track_id=a, name=nm or "")
        st.rerun()
with c2:
    b = st.selectbox("Track B (merged into A)", [i for i in track_ids if i != a], key="track_b")
    if st.button("Merge B into A (ID switch)", key="merge", disabled=b is None):
        sess.apply("merge", at_frame=frame, keep=a, drop=b)
        st.rerun()
with c3:
    if st.button("Swap team of A", key="swap"):
        try:
            sess.apply("swap_team", at_frame=frame, track_id=a)
        except ValueError as e:
            st.error(str(e))
        else:
            st.rerun()
    if st.button("Delete track A", key="delete"):
        sess.apply("delete", at_frame=frame, track_id=a)
        st.rerun()

k1, k2, k3 = st.columns(3)
if k1.button("Set kick frame = this frame", key="set_kick"):
    sess.apply("set_kick", frame=frame)
    st.rerun()
if k2.button("Undo last edit", key="undo", disabled=not sess.ops):
    sess.undo()
    st.rerun()
if k3.button("Reset all edits", key="reset", disabled=not sess.ops):
    sess.reset()
    st.rerun()

with st.expander(f"Edit log ({len(sess.ops)} ops)"):
    st.json(sess.ops)
with st.expander("All tracks"):
    st.dataframe(store.track_summary(tracks), hide_index=True)

# ----------------------------------------------------------------------------- overrides

st.subheader("Fields")
ov = sess.overrides
with st.form(f"overrides::{corner_id}"):
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        taker = _opt("Taker", names_att, ov.taker, f"ov_taker::{corner_id}")
        foot = _opt("Taker foot", ["L", "R"], ov.taker_foot, f"ov_foot::{corner_id}")
        minute = st.number_input("Minute (0 = auto)", 0, 130, ov.minute or 0, key=f"ov_min::{corner_id}")
    with f2:
        delivery = _opt("Delivery", DELIVERIES, ov.delivery, f"ov_delivery::{corner_id}")
        zone = _opt("Target zone", ZONES, ov.target_zone.value if ov.target_zone else None,
                    f"ov_zone::{corner_id}")
        score = _opt("Score state (ARS - opp)", list(range(-5, 6)), ov.score_state, f"ov_score::{corner_id}")
    with f3:
        fc_name = _opt("First contact", names_att + names_def, ov.first_contact_name, f"ov_fc::{corner_id}")
        fc_team = _opt("First contact team", ["att", "def", "unknown"], ov.first_contact_team,
                       f"ov_fct::{corner_id}")
    with f4:
        shot = _opt("Shot", [True, False], ov.shot, f"ov_shot::{corner_id}")
        goal = _opt("Goal", [True, False], ov.goal, f"ov_goal::{corner_id}")
        xg = st.number_input("xG (-1 = auto)", -1.0, 1.0, ov.xg if ov.xg is not None else -1.0,
                             step=0.01, key=f"ov_xg::{corner_id}")
    notes = st.text_area("Notes", ov.notes, key=f"ov_notes::{corner_id}")
    if st.form_submit_button("Apply fields"):
        sess.overrides = Overrides(
            taker=taker, taker_foot=foot, delivery=delivery, target_zone=zone,
            first_contact_name=fc_name, first_contact_team=fc_team, shot=shot, goal=goal,
            xg=None if xg < 0 else xg, minute=int(minute) or None, score_state=score,
            notes=notes,
        )
        st.rerun()

# ----------------------------------------------------------------------------- preview + save

st.subheader("Preview")
try:
    rec = sess.record()
except Exception as e:  # noqa: BLE001 - show any reading failure to the labeller
    st.error(f"Could not build the corner record: {e}")
    st.stop()

p1, p2 = st.columns([3, 2])
with p1:
    true_side = st.toggle("True side (un-mirror)", value=True, key="true_side")
    _show(plot_corner(rec, true_side=true_side))
with p2:
    fc = rec.first_contact
    st.markdown(
        f"- **Taker:** {rec.taker or '?'} ({rec.taker_foot or '?'}-foot), "
        f"expected swing {rec.expected_swing or '?'}\n"
        f"- **Delivery:** {rec.delivery} (observed swing {rec.observed_swing or '?'})\n"
        f"- **Target zone:** {rec.target_zone.value if rec.target_zone else '?'}\n"
        f"- **First contact:** {(fc.name or '?') if fc else '?'} ({fc.team if fc else '?'})\n"
        f"- **Outcome:** shot {rec.outcome.shot}, goal {rec.outcome.goal}, xG {rec.outcome.xg}\n"
        f"- **Defence:** {rec.defence.label} (zonal {rec.defence.zonal}, "
        f"man {rec.defence.man_markers})\n"
        f"- **Runs:** {len(rec.runs)}"
    )
    with st.expander("Record JSON"):
        st.json(rec.model_dump(mode="json"))
    if st.button("Save verified corner", type="primary", key="save"):
        ep, rp = sess.save(paths)
        st.session_state["flash"] = f"Saved {rp} and {ep}"
        st.rerun()
if "flash" in st.session_state:
    st.success(st.session_state.pop("flash"))
