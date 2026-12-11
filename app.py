"""
Music Genre Classifier - Kelompok 6 (JOS JIS BOLO)
IS794 Deep Learning - klasifikasi 5 genre (EDM, Indie, Jazz, Pop, Rock).

Menampilkan hasil DUA model sekaligus:
  - AST  : Audio Spectrogram Transformer (pretrained AudioSet, di-fine-tune) -> PyTorch
  - CRNN : CNN + BiGRU dari nol -> dijalankan sebagai ONNX (ringan, tanpa TensorFlow)

Deploy di Streamlit Community Cloud. Kedua model dimuat dari Hugging Face Hub
saat aplikasi berjalan, jadi file model tidak perlu diunggah ke GitHub.
"""
import os
import json
import tempfile

import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import onnxruntime as ort
import streamlit as st
from huggingface_hub import hf_hub_download
from transformers import ASTForAudioClassification, AutoFeatureExtractor

MODEL_ID = os.environ.get("MODEL_ID", "Exkyou/music-genre-kelompok6")
LOCAL_DIR = os.environ.get("LOCAL_DIR", "")   # diisi hanya saat testing lokal
AST_SR = 16000
CLIP_SEC = 10.0
MAX_WINDOWS = 6
GENRE_EMOJI = {"EDM": "🎧", "Indie": "🎸", "Jazz": "🎷", "Pop": "🎤", "Rock": "🤘"}


@st.cache_resource(show_spinner="Memuat dua model (sekali saja)...")
def load_models():
    torch.set_num_threads(1)
    src = LOCAL_DIR if LOCAL_DIR else MODEL_ID
    feature_extractor = AutoFeatureExtractor.from_pretrained(src)
    ast_model = ASTForAudioClassification.from_pretrained(src).eval()
    genres = [ast_model.config.id2label[i] for i in range(ast_model.config.num_labels)]
    if LOCAL_DIR:
        onnx_path = os.path.join(LOCAL_DIR, "crnn.onnx")
        crnn_cfg = json.load(open(os.path.join(LOCAL_DIR, "crnn_config.json")))
    else:
        onnx_path = hf_hub_download(MODEL_ID, "crnn.onnx")
        crnn_cfg = json.load(open(hf_hub_download(MODEL_ID, "crnn_config.json")))
    crnn_sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    return feature_extractor, ast_model, genres, crnn_sess, crnn_cfg


def _windows(signal, win_len, n=MAX_WINDOWS):
    if len(signal) <= win_len:
        return [np.pad(signal, (0, win_len - len(signal)))]
    starts = np.linspace(0, len(signal) - win_len, min(n, int(np.ceil(len(signal) / win_len)))).astype(int)
    return [signal[s:s + win_len] for s in starts]


def predict_ast(y16, feature_extractor, ast_model, genres):
    chunks = _windows(y16, int(AST_SR * CLIP_SEC))
    inputs = feature_extractor(chunks, sampling_rate=AST_SR, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(ast_model(**inputs).logits, dim=-1).mean(dim=0).numpy()
    return {g: float(p) for g, p in zip(genres, probs)}


def predict_crnn(y, crnn_sess, cfg):
    mel = librosa.power_to_db(
        librosa.feature.melspectrogram(y=y, sr=cfg["sr"], n_fft=cfg["n_fft"],
                                       hop_length=cfg["hop"], n_mels=cfg["n_mels"]),
        ref=np.max, top_db=80).astype(np.float32)
    mel = (mel - cfg["mel_mean"]) / cfg["mel_std"]
    cf, T = cfg["crop_frames"], mel.shape[1]
    if T < cf:
        mel = np.pad(mel, ((0, 0), (0, cf - T)))
        T = cf
    starts = np.linspace(0, T - cf, MAX_WINDOWS).astype(int)
    wins = np.stack([mel[:, s:s + cf] for s in starts])[..., None].astype(np.float32)
    iname = crnn_sess.get_inputs()[0].name
    probs = crnn_sess.run(None, {iname: wins})[0].mean(axis=0)
    return {g: float(p) for g, p in zip(cfg["genres"], probs)}


def mel_figure(y, sr):
    mel = librosa.power_to_db(
        librosa.feature.melspectrogram(y=y[:sr * 30], sr=sr, n_mels=128), ref=np.max)
    fig, ax = plt.subplots(figsize=(7, 2.4))
    ax.imshow(mel, origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Mel-spectrogram (yang dibaca model)", fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    return fig


def show_model_result(title, subtitle, probs):
    st.markdown(f"#### {title}")
    st.caption(subtitle)
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top_genre, top_p = ranked[0]
    st.markdown(f"{GENRE_EMOJI.get(top_genre, '')} **{top_genre}** · {top_p:.0%}")
    for genre, p in ranked:
        st.progress(float(p), text=f"{genre} — {p:.1%}")


def render_result(audio_path, models):
    feature_extractor, ast_model, genres, crnn_sess, crnn_cfg = models
    with st.spinner("Menganalisis audio dengan dua model..."):
        y_crnn, _ = librosa.load(audio_path, sr=crnn_cfg["sr"], mono=True)
        y_ast, _ = librosa.load(audio_path, sr=AST_SR, mono=True)
        ast_probs = predict_ast(y_ast, feature_extractor, ast_model, genres)
        crnn_probs = predict_crnn(y_crnn, crnn_sess, crnn_cfg)

    col1, col2 = st.columns(2)
    with col1:
        show_model_result("Model 1 — AST", "Transformer pretrained AudioSet", ast_probs)
    with col2:
        show_model_result("Model 2 — CRNN", "CNN + BiGRU dari nol", crnn_probs)

    ast_top = max(ast_probs, key=ast_probs.get)
    crnn_top = max(crnn_probs, key=crnn_probs.get)
    if ast_top == crnn_top:
        st.success(f"Kedua model sepakat: **{ast_top}**.")
    else:
        st.info(f"Kedua model berbeda — AST menebak **{ast_top}**, CRNN menebak **{crnn_top}**. "
                "Ini wajar untuk lagu yang bergaya di antara dua genre.")
    st.pyplot(mel_figure(y_crnn, crnn_cfg["sr"]))


def handle_audio(audio_file, models):
    suffix = os.path.splitext(getattr(audio_file, "name", "rekaman.wav"))[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_file.getbuffer())
        tmp_path = tmp.name
    try:
        render_result(tmp_path, models)
    finally:
        os.unlink(tmp_path)


def main():
    st.set_page_config(page_title="Music Genre Classifier - Kelompok 6", page_icon="🎵")
    st.title("🎵 Music Genre Classifier")
    st.caption(
        "Kelompok 6 (JOS JIS BOLO) · IS794 Deep Learning — klasifikasi 5 genre "
        "(EDM, Indie, Jazz, Pop, Rock). Hasil ditampilkan dari dua model: AST dan CRNN."
    )

    models = load_models()
    tab_upload, tab_mic = st.tabs(["📁 Upload file", "🎤 Rekam langsung"])

    with tab_upload:
        uploaded = st.file_uploader(
            "Upload file audio (WAV, MP3, OGG, FLAC, M4A)",
            type=["wav", "mp3", "ogg", "flac", "m4a"],
        )
        if uploaded is not None:
            st.audio(uploaded)
            handle_audio(uploaded, models)

    with tab_mic:
        st.write(
            "Tekan tombol di bawah, mainkan musik ke mikrofon ±10 detik, lalu tekan lagi "
            "untuk berhenti. Kedua model akan menebak genrenya, seperti Shazam."
        )
        recording = st.audio_input("Rekam dari mikrofon")
        if recording is not None:
            handle_audio(recording, models)


if __name__ == "__main__":
    main()
