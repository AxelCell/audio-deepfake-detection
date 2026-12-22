"""Local web demo: pick a test clip or upload a file, and the model says REAL or FAKE.

    streamlit run app.py

Uses the same model, features and dev-set threshold as scripts/predict.py.
Works on a fresh clone with the packaged model in models/; the test-clip tab
also needs the dataset.
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st

from src.inference import Detector, verdict_for_score
from src.protocol import load_protocol
from src.utils import load_config

RUN = "lfcc_resnext"

st.set_page_config(page_title="Deepfake Voice Detection", page_icon="🎙️", layout="centered")


@st.cache_resource
def load_everything():
    config = load_config("config.yaml")
    detector = Detector.load(config, RUN)
    try:
        eval_df = load_protocol("eval", config)
    except FileNotFoundError:
        eval_df = None    # fresh clone: no dataset, so only the upload tab works
    return detector, eval_df


def show_result(score, p_real, threshold):
    label, confidence = verdict_for_score(score, p_real, threshold)
    if label == "REAL":
        st.success(f"### Prediction: REAL (human speech)\nConfidence it is real: **{confidence:.1%}**")
    else:
        st.error(f"### Prediction: FAKE (AI-generated)\nConfidence it is fake: **{confidence:.1%}**")
    st.caption(
        f"p(real) = {p_real:.1%}. The verdict compares the raw score "
        f"{score:.2f} with the dev-set threshold {threshold:.2f} "
        f"(score >= threshold is REAL), so a REAL verdict can have "
        f"p(real) below 50%."
    )
    return label


def test_clip_tab(detector, eval_df, eval_eer):
    st.write("Clips from the **evaluation set**, which the model never saw during training. "
             "Pick one and compare the prediction with the true answer.")
    b1, b2, b3 = st.columns(3)
    pick = None
    if b1.button("Random REAL clip", use_container_width=True):
        pick = 0
    if b2.button("Random FAKE clip", use_container_width=True):
        pick = 1
    if b3.button("Random any clip", use_container_width=True):
        pick = int(np.random.randint(2))
    if pick is not None:
        rows = eval_df[eval_df.label == pick]
        st.session_state.clip = rows.iloc[np.random.randint(len(rows))].to_dict()
    clip = st.session_state.get("clip")
    if clip:
        truth = "REAL" if clip["label"] == 0 else f"FAKE (attack {clip['system_id']})"
        st.write(f"**Clip:** `{Path(clip['path']).stem}`")
        st.audio(str(clip["path"]))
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
