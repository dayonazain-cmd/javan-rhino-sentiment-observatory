import re, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sentimen.config import DATA_DIR, FIG_DIR, MODEL_DIR, PREDICTIONS_FILE, REPORT_DIR
from sentimen.data import load_comments

STOP = {"yang","dan","di","ke","dari","ini","itu","untuk","pada","dengan","tidak","yg","ya","aja","nya","kalo","kalau","bisa","ada","sudah","udah","akan","atau","juga","saja","dalam","bukan","apa","kok","sih","deh","dong","nih","tuh","kan","gak","ga","nggak","mau","harus","lebih","jadi","sama","karena","karna","biar","buat","lagi","masih","banyak","semua","kita","kami","mereka","dia","aku","saya","anda","orang","seperti","sampai","hanya","cuma","bgt","banget","padahal","memang","emang","tp","tapi","jd","sdh","blm","utk","dgn"}
def aspects(t):
    t = str(t).lower(); res = []
    if re.search(r"\b(pemerintah|pejabat|menteri|presiden|jokowi|prabowo|kebijakan|negara|klhk|bksda|tnuk)\b", t): res.append("Pemerintah & Kebijakan")
    if re.search(r"\b(tambang|mining|investor|proyek|uang|duit|bisnis|asing|china|cina|hasyim|hasim|oligarki|kapital)\b", t): res.append("Tambang & Investor")
    if re.search(r"\b(konservasi|habitat|hutan|alam|pulau|ujung kulon|panaitan|relokasi|translokasi|pindah|lestari|selamat)\b", t): res.append("Konservasi & Translokasi")
    if re.search(r"\b(badak|satwa|hewan|populasi|punah|berkembang biak|mati|hidup|spesies|langka)\b", t): res.append("Populasi Badak")
    return res if res else ["Umum / Lainnya"]

def stance(r):
    t = str(r["text_original"]).lower(); p = r["prediksi"]
    if re.search(r"\b(tolak|menolak|jangan|hentikan|batalkan|batal|tidak setuju|ga setuju|gak setuju|tambang|tipu|bohong|korup)\b", t): return "Kontra / Menolak"
    if re.search(r"\b(setuju|sepakat|dukung|mendukung|lanjutkan|teruskan|semoga|amin|aamiin|selamatkan|lestarikan)\b", t): return "Pro / Mendukung"
    return "Kontra / Menolak" if p == "Negatif" else ("Pro / Mendukung" if p == "Positif" else "Netral / Pengamat")

def topics(s, k=4, w=7):
    c = s.dropna().astype(str).tolist()
    v = TfidfVectorizer(max_features=1500, min_df=3, max_df=0.85, stop_words=list(STOP))
    X = v.fit_transform(c); m = NMF(n_components=k, random_state=42, max_iter=300).fit(X)
    terms = v.get_feature_names_out()
    return [f"Topik {i}: " + ", ".join(terms[idx] for idx in comp.argsort()[:-w-1:-1]) for i, comp in enumerate(m.components_, 1)]
def main():
    pred = pd.read_csv(PREDICTIONS_FILE)
    raw = load_comments()[["comment_id", "text_original"]].drop_duplicates("comment_id")
    vid = pd.read_csv(DATA_DIR / "videos_master_list.csv")[["video_id", "title", "channel", "is_official_channel", "view_count"]].drop_duplicates("video_id")
    df = pred.merge(raw, on="comment_id", how="left").merge(vid, on="video_id", how="left")
    df["era"] = np.where(df["video_period"] == "2024-2026", "Pasca-2024", "Pra-2024")
    ct_per = pd.crosstab(df["video_period"], df["prediksi"], normalize="index") * 100
    chi2, p_val, _, _ = stats.chi2_contingency(pd.crosstab(df["era"], df["prediksi"]))
    ct_era_pct = pd.crosstab(df["era"], df["prediksi"], normalize="index") * 100
    t_neg = topics(df[df["prediksi"] == "Negatif"]["text_original"])
    t_pos = topics(df[df["prediksi"] == "Positif"]["text_original"])
    df["aspects"] = df["text_original"].apply(aspects)
    df["stance"] = df.apply(stance, axis=1)
    df_exp = df.explode("aspects").reset_index(drop=True)
    absa_ct = pd.crosstab(df_exp["aspects"], df_exp["prediksi"], normalize="index") * 100
    stance_ct = df["stance"].value_counts(normalize=True) * 100
    eng = df.groupby("prediksi")["like_count"].agg(["count", "mean", "median", "sum"]).round(2)
    df["jenis_kanal"] = np.where(df["is_official_channel"].fillna(False), "Kanal Resmi", "Kanal Publik")
    ch_ct = pd.crosstab(df["jenis_kanal"], df["prediksi"], normalize="index") * 100
    top_ch = df.groupby("channel").agg(total=("comment_id", "count"), pct_neg=("prediksi", lambda s: (s == "Negatif").mean()*100), pct_pos=("prediksi", lambda s: (s == "Positif").mean()*100)).sort_values("total", ascending=False).head(8).round(1)
    xai = []
    b = joblib.load(MODEL_DIR / "final_classical.joblib")
    pipe = next((v for v in b.values() if hasattr(v, "named_steps")), b) if isinstance(b, dict) else b
    vec = pipe.named_steps.get("tfidf") or pipe.named_steps.get("vec"); clf = pipe.named_steps.get("clf")
    fn = np.array(vec.get_feature_names_out())
    for i, cls in enumerate(clf.classes_):
        idx = clf.coef_[i].argsort()[-10:][::-1]
        xai.append(f"- **{cls}:** " + ", ".join(f"`{fn[j]}` ({clf.coef_[i][j]:.2f})" for j in idx))
def main():
    pred = pd.read_csv(PREDICTIONS_FILE)
    raw = load_comments()[["comment_id", "text_original"]].drop_duplicates("comment_id")
    vid = pd.read_csv(DATA_DIR / "videos_master_list.csv")[["video_id", "title", "channel", "is_official_channel", "view_count"]].drop_duplicates("video_id")
    df = pred.merge(raw, on="comment_id", how="left").merge(vid, on="video_id", how="left")
    df["era"] = np.where(df["video_period"] == "2024-2026", "Pasca-2024", "Pra-2024")
    ct_per = pd.crosstab(df["video_period"], df["prediksi"], normalize="index") * 100
    chi2, p_val, _, _ = stats.chi2_contingency(pd.crosstab(df["era"], df["prediksi"]))
    ct_era_pct = pd.crosstab(df["era"], df["prediksi"], normalize="index") * 100
    t_neg = topics(df[df["prediksi"] == "Negatif"]["text_original"])
    t_pos = topics(df[df["prediksi"] == "Positif"]["text_original"])
    df["aspects"] = df["text_original"].apply(aspects)
    df["stance"] = df.apply(stance, axis=1)
    df_exp = df.explode("aspects").reset_index(drop=True)
    absa_ct = pd.crosstab(df_exp["aspects"], df_exp["prediksi"], normalize="index") * 100
    stance_ct = df["stance"].value_counts(normalize=True) * 100
    eng = df.groupby("prediksi")["like_count"].agg(["count", "mean", "median", "sum"]).round(2)
    df["jenis_kanal"] = np.where(df["is_official_channel"].fillna(False), "Kanal Resmi", "Kanal Publik")
    ch_ct = pd.crosstab(df["jenis_kanal"], df["prediksi"], normalize="index") * 100
    top_ch = df.groupby("channel").agg(total=("comment_id", "count"), pct_neg=("prediksi", lambda s: (s == "Negatif").mean()*100), pct_pos=("prediksi", lambda s: (s == "Positif").mean()*100)).sort_values("total", ascending=False).head(8).round(1)
    xai = []
    b = joblib.load(MODEL_DIR / "final_classical.joblib")
    pipe = next((v for v in b.values() if hasattr(v, "named_steps")), b) if isinstance(b, dict) else b
    vec = pipe.named_steps.get("tfidf") or pipe.named_steps.get("vec"); clf = pipe.named_steps.get("clf")
    fn = np.array(vec.get_feature_names_out())
    for i, cls in enumerate(clf.classes_):
        idx = clf.coef_[i].argsort()[-10:][::-1]
        xai.append(f"- **{cls}:** " + ", ".join(f"`{fn[j]}` ({clf.coef_[i][j]:.2f})" for j in idx))
    df_save = df.copy(); df_save["aspects"] = df_save["aspects"].apply(lambda x: "; ".join(x))
    df_save.to_csv(DATA_DIR / "phase3_enriched_predictions.csv", index=False)
    FIG_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    ct_per[["Positif", "Netral", "Negatif"]].plot(kind="bar", stacked=True, color=["#2ca02c", "#7f7f7f", "#d62728"], ax=ax[0,0], title="1. Sentimen per Periode (%)")
    absa_ct[["Positif", "Netral", "Negatif"]].plot(kind="barh", stacked=True, color=["#2ca02c", "#7f7f7f", "#d62728"], ax=ax[0,1], title="2. Aspect-Based Sentiment (%)")
    stance_ct.plot(kind="bar", color=["#1f77b4", "#d62728", "#2ca02c"], ax=ax[1,0], title="3. Stance Detection (%)")
    eng["mean"].plot(kind="bar", color=["#d62728", "#7f7f7f", "#2ca02c"], ax=ax[1,1], title="4. Rata-rata Likes per Sentimen")
    plt.tight_layout(); plt.savefig(FIG_DIR / "06_phase3_advanced.png", dpi=150); plt.close()
    REPORT_DIR.mkdir(exist_ok=True)
    rp = REPORT_DIR / "phase3_advanced_analysis.md"
    rp.write_text("\n\n".join(["# Laporan Phase 3", f"Total: **{len(df):,}**", "## 1. Temporal & Event Study", ct_per.round(1).to_markdown(), f"Chi2={chi2:.2f}, p={p_val:.2e}", ct_era_pct.round(1).to_markdown(), "## 2. Topic Modeling", "**Negatif:**\n" + "\n".join(f"- {x}" for x in t_neg), "**Positif:**\n" + "\n".join(f"- {x}" for x in t_pos), "## 3. ABSA & Stance", absa_ct.assign(n=df_exp["aspects"].value_counts()).round(1).to_markdown(), stance_ct.round(1).to_frame("Persen").to_markdown(), "## 4. Engagement & Kanal", eng.to_markdown(), ch_ct.round(1).to_markdown(), top_ch.to_markdown(), "## 5. XAI", "\n".join(xai)]), encoding="utf-8")
    print(rp.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
