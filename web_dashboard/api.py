import math
def _sanitize_json(obj):
    if isinstance(obj, float):
        return 0.0 if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj

import re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse, Response
import io
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "phase3_enriched_predictions.csv"
MODEL_PATH = ROOT / "models" / "final_classical.joblib"
HTML_PATH = Path(__file__).resolve().parent / "index.html"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
ASSETS_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Javan Rhino Translocation Research Portal", version="2.0.0")
app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

df = pd.read_csv(DATA_PATH)
df["aspects"] = df["aspects"].fillna("Umum / Lainnya")
df["channel"] = df["channel"].fillna("Unknown")
df["stance"] = df["stance"].fillna("Netral / Pengamat")
df["era"] = np.where(df["video_period"] == "2024-2026", "Pasca-2024 (Isu Translokasi)", "Pra-2024 (2011–2023)")
df["jenis_kanal"] = np.where(df["is_official_channel"].fillna(False), "Kanal Resmi", "Kanal Publik / Media")

bundle = joblib.load(MODEL_PATH)
pipe = next((v for v in bundle.values() if hasattr(v, "named_steps")), bundle) if isinstance(bundle, dict) else bundle
vec = pipe.named_steps.get("tfidf") or pipe.named_steps.get("vec")
clf = pipe.named_steps.get("clf")

class PredictRequest(BaseModel):
    text: str

def detect_aspects(t: str):
    t = t.lower()
    res = []
    if re.search(r"\b(pemerintah|pejabat|menteri|presiden|jokowi|prabowo|kebijakan|negara|klhk|bksda|tnuk)\b", t):
        res.append("Pemerintah & Kebijakan")
    if re.search(r"\b(tambang|mining|investor|proyek|uang|duit|bisnis|asing|china|cina|hasyim|hasim|oligarki|kapital)\b", t):
        res.append("Tambang & Investor")
    if re.search(r"\b(konservasi|habitat|hutan|alam|pulau|ujung kulon|panaitan|relokasi|translokasi|pindah|lestari|selamat)\b", t):
        res.append("Konservasi & Translokasi")
    if re.search(r"\b(badak|satwa|hewan|populasi|punah|berkembang biak|mati|hidup|spesies|langka)\b", t):
        res.append("Populasi Badak")
    return res if res else ["Umum / Lainnya"]

@app.get("/", response_class=HTMLResponse)
def serve_home():
    return HTML_PATH.read_text(encoding="utf-8")

def _raw_overview(period: str = "ALL", channel: str = "ALL"):
    sub = df.copy()
    if period != "ALL":
        sub = sub[sub["video_period"] == period]
    if channel != "ALL":
        sub = sub[sub["channel"] == channel]

    total = len(sub)
    sent_counts = sub["prediksi"].value_counts().to_dict()
    neg = sent_counts.get("Negatif", 0)
    neu = sent_counts.get("Netral", 0)
    pos = sent_counts.get("Positif", 0)

    # 1. Trend per Periode
    sub_ch = df if channel == "ALL" else df[df["channel"] == channel]
    periods = ["2011-2016", "2017-2020", "2021-2023", "2024-2026"]
    trend = {"labels": periods, "Negatif": [], "Netral": [], "Positif": []}
    for p in periods:
        p_df = sub_ch[sub_ch["video_period"] == p]
        n_p = max(len(p_df), 1)
        trend["Negatif"].append(round((p_df["prediksi"] == "Negatif").sum() / n_p * 100, 1))
        trend["Netral"].append(round((p_df["prediksi"] == "Netral").sum() / n_p * 100, 1))
        trend["Positif"].append(round((p_df["prediksi"] == "Positif").sum() / n_p * 100, 1))

    # 2. Event Study: Pra-2024 vs Pasca-2024
    eras = ["Pra-2024 (2011–2023)", "Pasca-2024 (Isu Translokasi)"]
    event_study = {"labels": eras, "Negatif": [], "Netral": [], "Positif": []}
    for e in eras:
        e_df = sub_ch[sub_ch["era"] == e]
        n_e = max(len(e_df), 1)
        event_study["Negatif"].append(round((e_df["prediksi"] == "Negatif").sum() / n_e * 100, 1))
        event_study["Netral"].append(round((e_df["prediksi"] == "Netral").sum() / n_e * 100, 1))
        event_study["Positif"].append(round((e_df["prediksi"] == "Positif").sum() / n_e * 100, 1))

    # 3. ABSA breakdown
    exp = sub.assign(aspect=sub["aspects"].str.split("; ")).explode("aspect")
    aspect_order = ["Tambang & Investor", "Pemerintah & Kebijakan", "Konservasi & Translokasi", "Populasi Badak", "Umum / Lainnya"]
    absa = {"labels": aspect_order, "Negatif": [], "Netral": [], "Positif": [], "counts": []}
    for asp in aspect_order:
        a_df = exp[exp["aspect"] == asp]
        n_a = max(len(a_df), 1)
        absa["counts"].append(int(len(a_df)))
        absa["Negatif"].append(round((a_df["prediksi"] == "Negatif").sum() / n_a * 100, 1))
        absa["Netral"].append(round((a_df["prediksi"] == "Netral").sum() / n_a * 100, 1))
        absa["Positif"].append(round((a_df["prediksi"] == "Positif").sum() / n_a * 100, 1))

    # 4. Stance Detection
    stance_order = ["Kontra / Menolak", "Netral / Pengamat", "Pro / Mendukung"]
    stance_counts = sub["stance"].value_counts()
    stance = {
        "labels": stance_order,
        "values": [round(stance_counts.get(s, 0) / max(total, 1) * 100, 1) for s in stance_order],
        "counts": [int(stance_counts.get(s, 0)) for s in stance_order]
    }

    # 5. Official vs Public Channels
    ch_types = ["Kanal Resmi", "Kanal Publik / Media"]
    channel_type = {"labels": ch_types, "Negatif": [], "Netral": [], "Positif": []}
    for ct in ch_types:
        c_df = sub[sub["jenis_kanal"] == ct]
        n_c = max(len(c_df), 1)
        channel_type["Negatif"].append(round((c_df["prediksi"] == "Negatif").sum() / n_c * 100, 1))
        channel_type["Netral"].append(round((c_df["prediksi"] == "Netral").sum() / n_c * 100, 1))
        channel_type["Positif"].append(round((c_df["prediksi"] == "Positif").sum() / n_c * 100, 1))

    # 6. Engagement (Mean Likes per Sentiment)
    eng_order = ["Negatif", "Netral", "Positif"]
    engagement = {
        "labels": eng_order,
        "mean_likes": [round(float(sub[sub["prediksi"] == s]["like_count"].mean() or 0), 2) for s in eng_order],
        "total_likes": [int(sub[sub["prediksi"] == s]["like_count"].sum() or 0) for s in eng_order]
    }

    # 7. XAI Top Feature Weights (Global)
    fn = np.array(vec.get_feature_names_out())
    classes = list(clf.classes_)
    neg_idx = classes.index("Negatif")
    pos_idx = classes.index("Positif")
    top_neg_i = [i for i in clf.coef_[neg_idx].argsort()[::-1] if fn[i].isalpha()][:7]
    top_pos_i = [i for i in clf.coef_[pos_idx].argsort()[::-1] if fn[i].isalpha()][:7]
    xai_global = {
        "neg_labels": [str(fn[i]) for i in top_neg_i],
        "neg_weights": [round(float(clf.coef_[neg_idx][i]), 2) for i in top_neg_i],
        "pos_labels": [str(fn[i]) for i in top_pos_i],
        "pos_weights": [round(float(clf.coef_[pos_idx][i]), 2) for i in top_pos_i],
    }

    # 8. Model Benchmark (Phase 2)
    benchmark = {
        "labels": ["Lexicon Baseline", "Naive Bayes", "Linear SVM", "IndoBERT", "Logistic Regression (Final)"],
        "f1_scores": [0.492, 0.721, 0.764, 0.771, 0.779]
    }

    # Top channels table
    top_ch = (
        df.groupby("channel")
        .agg(total=("comment_id", "count"), neg=("prediksi", lambda s: round((s == "Negatif").mean() * 100, 1)), pos=("prediksi", lambda s: round((s == "Positif").mean() * 100, 1)))
        .sort_values("total", ascending=False)
        .head(8)
        .reset_index()
        .to_dict(orient="records")
    )

    channels_list = ["ALL"] + sorted(df["channel"].value_counts().head(20).index.tolist())

    return {
        "total": total,
        "counts": {"Negatif": neg, "Netral": neu, "Positif": pos},
        "pct": {
            "Negatif": round(neg / max(total, 1) * 100, 1),
            "Netral": round(neu / max(total, 1) * 100, 1),
            "Positif": round(pos / max(total, 1) * 100, 1),
        },
        "trend": trend,
        "event_study": event_study,
        "absa": absa,
        "stance": stance,
        "channel_type": channel_type,
        "engagement": engagement,
        "xai_global": xai_global,
        "benchmark": benchmark,
        "top_channels": top_ch,
        "channels_list": channels_list,
    }

@app.get("/api/overview")
def get_overview(period: str = "ALL", channel: str = "ALL"):
    return _sanitize_json(_raw_overview(period=period, channel=channel))

@app.get("/api/comments")
def get_comments(sentiment: str = "ALL", aspect: str = "ALL", q: str = "", limit: int = 12):
    sub = df.copy()
    if sentiment != "ALL":
        sub = sub[sub["prediksi"] == sentiment]
    if aspect != "ALL":
        sub = sub[sub["aspects"].str.contains(re.escape(aspect), na=False)]
    if q.strip():
        sub = sub[sub["text_original"].str.contains(re.escape(q.strip()), case=False, na=False)]
    sub = sub.sort_values("like_count", ascending=False).head(limit)
    cols = ["text_original", "prediksi", "stance", "aspects", "channel", "video_period", "like_count"]
    return sub[cols].fillna("").to_dict(orient="records")

@app.post("/api/predict")
def predict_sentiment(req: PredictRequest):
    txt = req.text.strip()
    if not txt:
        return {"error": "Teks tidak boleh kosong"}
    pred = str(pipe.predict([txt])[0])
    probs = pipe.predict_proba([txt])[0]
    classes = list(clf.classes_)
    prob_map = {str(c): round(float(p) * 100, 1) for c, p in zip(classes, probs)}

    cls_idx = classes.index(pred)
    X_vec = vec.transform([txt])
    fn = np.array(vec.get_feature_names_out())
    nz = X_vec.nonzero()[1]
    token_scores = []
    for idx in nz:
        w = float(clf.coef_[cls_idx][idx])
        if abs(w) > 0.15:
            token_scores.append({"token": str(fn[idx]), "weight": round(w, 2)})
    token_scores.sort(key=lambda x: x["weight"], reverse=True)

    return {
        "prediction": pred,
        "probabilities": prob_map,
        "aspects": detect_aspects(txt),
        "xai_tokens": token_scores[:8],
    }


@app.get("/api/comments_filtered")
def get_comments_filtered(
    period: str = "ALL",
    channel: str = "ALL",
    sentiment: str = "ALL",
    aspect: str = "ALL",
    q: str = "",
    limit: int = 12
):
    sub = df.copy()
    if period != "ALL" and "periode" in sub.columns:
        sub = sub[sub["periode"] == period]
    if channel != "ALL" and "channel" in sub.columns:
        sub = sub[sub["channel"] == channel]
    if sentiment != "ALL" and "prediksi" in sub.columns:
        sub = sub[sub["prediksi"] == sentiment]
    if aspect != "ALL" and "aspects" in sub.columns:
        sub = sub[sub["aspects"].astype(str).str.contains(aspect, case=False, na=False)]
    if q.strip() and "text_original" in sub.columns:
        sub = sub[sub["text_original"].astype(str).str.contains(q.strip(), case=False, na=False)]
    if "like_count" in sub.columns:
        sub = sub.sort_values("like_count", ascending=False)
    cols = [c for c in ["text_original", "prediksi", "like_count", "channel", "aspects", "periode"] if c in sub.columns]
    return sub[cols].head(limit).fillna("").to_dict(orient="records")

@app.get("/api/export/csv")
def export_csv(period: str = "ALL", channel: str = "ALL"):
    sub = df.copy()
    if period != "ALL" and "periode" in sub.columns:
        sub = sub[sub["periode"] == period]
    if channel != "ALL" and "channel" in sub.columns:
        sub = sub[sub["channel"] == channel]
    cols = [c for c in ["periode", "channel", "text_original", "prediksi", "aspects", "like_count"] if c in sub.columns]
    buf = io.StringIO()
    sub[cols].head(500).to_csv(buf, index=False)
    buf.seek(0)
    filename = f"Sentimen_Badak_Jawa_{period}_{channel}.csv".replace(" ", "_")
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )

@app.get("/api/export/report")
def export_report(period: str = "ALL", channel: str = "ALL"):
    sub = df.copy()
    if period != "ALL" and "periode" in sub.columns:
        sub = sub[sub["periode"] == period]
    if channel != "ALL" and "channel" in sub.columns:
        sub = sub[sub["channel"] == channel]
    total = len(sub)
    vc = sub["prediksi"].value_counts(normalize=True) * 100 if total > 0 else {}
    neg = round(float(vc.get("Negatif", 0)), 2)
    net = round(float(vc.get("Netral", 0)), 2)
    pos = round(float(vc.get("Positif", 0)), 2)
    report_md = f"""# Laporan Eksekutif: Studi Opini Publik Translokasi Badak Jawa Ujung Kulon
**Peneliti:** Muhammad Zain (AI • Data Science • Web Developer)
**Filter Aktif:** Periode = `{period}` | Kanal = `{channel}`

## 1. Ringkasan Statistik Korpus
- **Total Komentar Dianalisis:** {total:,} komentar (dari total 12.881 korpus 2011–2026)
- **Sentimen Negatif:** {neg}%
- **Sentimen Netral:** {net}%
- **Sentimen Positif:** {pos}%

## 2. Metodologi & Validasi Model
- **Gold Standard Dataset:** 1.200 komentar teranotasi manual dengan reliabilitas antar-anotator Cohen's Kappa $\kappa = 0.800$.
- **Arsitektur Model Terbaik:** TF-IDF (Word + Emoji N-Gram) + Logistic Regression terkalibrasi (`Macro-F1 = 0.779`).
- **Uji Signifikansi Event Study:** Pergeseran polarisasi opini pra vs pasca-2024 signifikan secara statistik ($\chi^2 = 896.81, p < 0.001$).

## 3. Temuan Utama & Rekomendasi Kebijakan
1. Kekhawatiran publik terpusat pada isu alih fungsi lahan (*Tambang & Investor*) serta transparansi tata kelola (*Pemerintah & Kebijakan*).
2. Kanal komunikasi resmi menunjukkan proporsi sentimen positif lebih tinggi (31.1%) dibandingkan diskursus kanal publik bebas.
3. Diperlukan komunikasi risiko berbasis data ilmiah dan pelibatan komunitas lokal sebelum eksekusi translokasi habitat.
"""
    return Response(
        content=report_md,
        media_type="text/markdown",
        headers={"Content-Disposition": "attachment; filename=Laporan_Riset_Badak_Jawa_Muhammad_Zain.md"}
    )


@app.post("/api/predict_batch")
async def predict_batch_csv(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError:
        content = raw.decode("latin-1")
    batch_df = pd.read_csv(io.StringIO(content))
    # Deteksi otomatis kolom teks komentar
    text_col = None
    for cand in ["text_original", "text", "komentar", "comment", "ulasan", "content"]:
        for col in batch_df.columns:
            if col.strip().lower() == cand:
                text_col = col
                break
        if text_col:
            break
    if not text_col:
        text_col = batch_df.columns[0]

    preds, confs, aspects_list = [], [], []
    for val in batch_df[text_col].fillna("").astype(str).head(500):
        if not val.strip():
            preds.append("Netral")
            confs.append(0.0)
            aspects_list.append("Umum")
            continue
        res = predict_sentiment(PredictRequest(text=val))
        preds.append(res["prediction"])
        probs = res["probabilities"]
        confs.append(round(max(probs.values()), 1))
        aspects_list.append(", ".join(res["aspects"]))

    out_df = batch_df.head(500).copy()
    out_df["Prediksi_Sentimen"] = preds
    out_df["Confidence_Pct"] = confs
    out_df["Aspek_ABSA"] = aspects_list

    buf = io.StringIO()
    out_df.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=Hasil_Prediksi_Batch_Badak_Jawa.csv"}
    )


@app.get("/api/health")
def health_check():
    return {"status": "healthy", "service": "JavanRhino NLP API"}
