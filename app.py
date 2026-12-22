"""Streamlit demo for the audio deepfake detector.

Run from the project root:  streamlit run app.py
"""
import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from src.inference import Detector, verdict_for_score

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_everything():
    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    detector = Detector(cfg, ROOT / "models")
    eval_csv = ROOT / cfg["data"]["eval_protocol"]
    eval_df = None
    if eval_csv.exists():
        eval_df = pd.read_csv(eval_csv)
        eval_df = eval_df[eval_df["path"].apply(lambda p: (ROOT / p).exists())]
        if eval_df.empty:
            eval_df = None
    return detector, eval_df


def show_result(score, p_real, threshold):
    label, confidence = verdict_for_score(score, p_real, threshold)
    icon = "✅" if label == "REAL" else "🚨"
    st.subheader(f"{icon} Prediction: {label}")
    st.metric(f"Confidence it is {label.lower()}", f"{confidence:.1%}")
    st.caption(
        f"p(real) = {p_real:.1%}. The verdict compares the raw score "
        f"{score:.2f} with the dev-set threshold {threshold:.2f} "
        f"(score >= threshold is REAL), so a REAL verdict can have "
        f"p(real) below 50%."
    )
    return label


def test_clip_tab(detector, eval_df, eval_eer):
    kinds = ["All clips", "Real (bonafide)", "Fake (spoof)"]
    kind = st.radio("Show", kinds, horizontal=True)
    pool = eval_df
    if kind.startswith("Real"):
        pool = pool[pool["label"] == "bonafide"]
    elif kind.startswith("Fake"):
        pool = pool[pool["label"] == "spoof"]

    if "clip" not in st.session_state or st.button("🎲 Random clip"):
        st.session_state.clip = pool.sample(1).iloc[0].to_dict()
    clip = st.session_state.clip
    truth = "REAL (bonafide)" if clip["label"] == "bonafide" else "FAKE (spoof)"
    attack = clip.get("attack", "-")
    st.audio(str(ROOT / clip["path"]))
    st.caption(f"Speaker {clip.get('speaker', '?')} · attack {attack if 'FAKE' in truth else '—'}")
    if st.button("Check this clip", type="primary"):
        with st.spinner("Checking..."):
            score, p_real, _ = detector.score(clip["path"])
        label = show_result(score, p_real, detector.threshold)
        if truth.startswith(label):
            st.write(f"True answer: **{truth}** ✅ correct")
        else:
            st.write(f"True answer: **{truth}** ❌ wrong. The model makes mistakes on about "
                     f"{eval_eer:.1f}% of clips.")


detector, eval_df = load_everything()
threshold = detector.threshold
eval_eer = detector.info["eval_eer_percent"]

st.title("Deepfake Voice Detection")
st.caption("Team MP2026CSE309 · Phase 1 prototype · a lightweight CNN with ResNeXt-style blocks on LFCC features")

c1, c2, c3 = st.columns(3)
c1.metric("Eval EER (lower is better)", f"{eval_eer:.2f}%")
c2.metric("Official baseline (LFCC-GMM)", "8.09%")
c3.metric("Test clips", "71,237")

tab_test, tab_upload, tab_how = st.tabs(["Try a test clip", "Upload your own file", "How it works"])

with tab_test:
    if eval_df is None:
        st.info("This tab plays clips from the ASVspoof 2019 LA evaluation set, which is not on this "
                "machine. Get it with `python scripts/download.py`, or use the upload tab.")
    else:
        test_clip_tab(detector, eval_df, eval_eer)

with tab_upload:
    st.write("Upload a WAV or FLAC voice clip. The first 4 seconds are checked.")
    st.warning("The model has only learned from ASVspoof recordings. Audio from other microphones, "
               "noise or compression is new to it, so results here are less reliable. "
               "Data augmentation for this is on the roadmap.")
    up = st.file_uploader("Audio file", type=["wav", "flac"])
    if up is not None:
        st.audio(up)
        suffix = Path(up.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(up.getvalue())
            tmp = f.name
        try:
            with st.spinner("Checking..."):
                score, p_real, _ = detector.score(tmp)
            show_result(score, p_real, detector.threshold)
        except Exception as e:
            st.error(f"Could not read this file: {e}")
        finally:
            os.remove(tmp)

with tab_how:
    st.markdown(f"""
1. **Load** the clip at 16 kHz and fix it to **4 seconds** (repeat if short, trim if long).
2. **LFCC features:** every 10 ms, measure the frequency content with 20 filters, compress
   to 20 numbers and add how fast they change, giving a **60 × 401** grid.
3. **CNN:** a lightweight network with ResNeXt-style blocks (138,082 weights) reads the grid
   and gives one score for *real* and one for *fake*.
4. **Decide:** if *real minus fake* is above **{threshold:.2f}** (chosen on the dev set), the answer is REAL.

Model: `{detector.source}`, epoch {detector.info["epoch"]}. Approach follows Tahaoglu et al. (2025).
""")
