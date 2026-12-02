import pandas as pd
import pytest

from sentimen import annotation as an
from sentimen.annotation_tool import build_tool_html, import_labels
from sentimen.status import phase1_status, render_markdown


def _frame(n=40, sentimen=""):
    periods = ["2011-2016", "2017-2020", "2021-2023", "2024-2026"]
    return pd.DataFrame({
        "comment_id": [f"c{i}" for i in range(n)], "video_period": [periods[i % 4] for i in range(n)],
        "video_title": "judul", "text_original": [f"komentar </script> {i}" for i in range(n)],
        "sentimen": sentimen, "flag": "", "catatan": ""})


def test_tool_html_hides_period_and_escapes_script_tags(tmp_path):
    out = build_tool_html(_frame(5), "A", tmp_path / "t.html").read_text(encoding="utf-8")
    assert "2011-2016" not in out                       # periode tidak boleh bocor ke annotator
    assert out.count("</script>") == 1                  # </script> di dalam data harus di-escape


def test_import_fills_blanks_and_protects_conflicts(tmp_path):
    xlsx = tmp_path / "a.xlsx"
    df = _frame(4)
    df.loc[0, "sentimen"] = "Positif"
    an.write_annotation_xlsx(df, xlsx)
    csv = tmp_path / "l.csv"
    pd.DataFrame({"comment_id": ["c0", "c1"], "sentimen": ["Negatif", "Netral"],
                  "flag": ["", "Sarkasme"], "catatan": ["", ""]}).to_csv(csv, index=False)

    stats = import_labels(xlsx, csv)
    out = pd.read_excel(xlsx).set_index("comment_id")
    assert out.loc["c1", "sentimen"] == "Netral" and out.loc["c1", "flag"] == "Sarkasme"
    assert out.loc["c0", "sentimen"] == "Positif" and stats["bentrok"] == 1   # tidak ditimpa tanpa --force
    import_labels(xlsx, csv, force=True)
    assert pd.read_excel(xlsx).set_index("comment_id").loc["c0", "sentimen"] == "Negatif"


def test_import_rejects_invalid_label(tmp_path):
    xlsx = tmp_path / "a.xlsx"
    an.write_annotation_xlsx(_frame(2), xlsx)
    csv = tmp_path / "l.csv"
    pd.DataFrame({"comment_id": ["c0"], "sentimen": ["Bagus"], "flag": [""], "catatan": [""]}).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="tidak valid"):
        import_labels(xlsx, csv)


def test_status_incomplete_then_complete(tmp_path):
    d = tmp_path / "annotasi"
    checks = phase1_status(d, tmp_path / "gold.csv", tmp_path)
    assert not any(c.ok for c in checks) and "BELUM SELESAI" in render_markdown(checks)

    labels = ["Positif", "Netral", "Negatif"] * 40
    a = _frame(120).assign(sentimen=labels)
    b = _frame(120).assign(sentimen=labels)
    an.write_annotation_xlsx(a, d / "annotator_A.xlsx")
    an.write_annotation_xlsx(b, d / "annotator_B.xlsx")
    ia, ib = an.load_annotator_file(d / "annotator_A.xlsx"), an.load_annotator_file(d / "annotator_B.xlsx")
    an.build_gold(ia, ib).to_csv(tmp_path / "gold.csv", index=False)
    (tmp_path / "lexicon_evaluation.md").write_text("x")
    checks = phase1_status(d, tmp_path / "gold.csv", tmp_path)
    assert all(c.ok for c in checks), [c for c in checks if not c.ok]
    assert "SELESAI. Lanjut ke Phase 2" in render_markdown(checks)
