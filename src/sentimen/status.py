"""Pemeriksa kelengkapan Phase 1: satu fungsi yang menjawab 'sudah selesai atau belum?'."""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .annotation import agreement, disagreements, load_annotator_file
from .config import ANNOT_DIR, GOLD_FILE, LABELS, PERIODS, REPORT_DIR

KAPPA_MIN = 0.60       # target dari pedoman anotasi
MIN_PER_CLASS = 30     # minimal komentar per kelas pada gold standard


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


def _count_labeled(path: Path) -> tuple[int, int]:
    raw = pd.read_excel(path)
    return int(raw["sentimen"].astype("string").str.strip().isin(LABELS).sum()), len(raw)


def phase1_status(annot_dir: Path = ANNOT_DIR, gold_file: Path = GOLD_FILE,
                  report_dir: Path = REPORT_DIR) -> list[Check]:
    checks: list[Check] = []
    pa, pb = annot_dir / "annotator_A.xlsx", annot_dir / "annotator_B.xlsx"

    for name, path in (("Annotator A selesai", pa), ("Annotator B selesai", pb)):
        if not path.exists():
            checks.append(Check(name, False, "file belum dibuat (jalankan scripts/02_make_annotation_files.py)"))
            continue
        done, total = _count_labeled(path)
        checks.append(Check(name, done == total, f"{done}/{total} terlabeli ({done / total:.0%})"))

    both_ready = pa.exists() and pb.exists()
    a = b = None
    if both_ready:
        a, b = load_annotator_file(pa), load_annotator_file(pb)
        overlap = len(a.index.intersection(b.index))
        if overlap >= 30:
            r = agreement(a, b)
            checks.append(Check(f"Cohen's kappa >= {KAPPA_MIN}", r["kappa"] >= KAPPA_MIN,
                                f"kappa {r['kappa']:.3f} pada {r['n']} komentar ({r['interpretasi']})"))
        else:
            checks.append(Check(f"Cohen's kappa >= {KAPPA_MIN}", False, f"baru {overlap} komentar dilabeli kedua annotator (min 30)"))

        d = disagreements(a, b) if overlap else pd.DataFrame()
        adj_path = annot_dir / "adjudikasi.xlsx"
        if overlap < 30:
            checks.append(Check("Adjudikasi selesai", False, "menunggu label dari kedua annotator"))
        elif len(d) == 0:
            checks.append(Check("Adjudikasi selesai", True, "tidak ada label yang berbeda"))
        elif not adj_path.exists():
            checks.append(Check("Adjudikasi selesai", False, f"{len(d)} komentar berbeda; jalankan scripts/03_agreement.py"))
        else:
            adj = pd.read_excel(adj_path)
            filled = int(adj["label_final"].astype("string").str.strip().str.capitalize().isin(LABELS).sum())
            checks.append(Check("Adjudikasi selesai", filled == len(adj) == len(d),
                                f"{filled}/{len(adj)} keputusan terisi"))
    else:
        for n in (f"Cohen's kappa >= {KAPPA_MIN}", "Adjudikasi selesai"):
            checks.append(Check(n, False, "menunggu file annotator"))

    if gold_file.exists():
        g = pd.read_csv(gold_file)
        counts = g["label"].value_counts().reindex(LABELS, fill_value=0)
        n_expected = len(a) if a is not None else None
        checks.append(Check("Gold standard terbentuk", n_expected is not None and len(g) == n_expected,
                            f"{len(g)} baris" + (f" dari {n_expected} terlabeli A" if n_expected else "")))
        checks.append(Check(f"Tiap kelas >= {MIN_PER_CLASS} komentar", bool((counts >= MIN_PER_CLASS).all()),
                            ", ".join(f"{k}: {v}" for k, v in counts.items())))
        per_p = g["video_period"].value_counts().reindex(PERIODS, fill_value=0)
        checks.append(Check("Semua periode terwakili", bool((per_p >= MIN_PER_CLASS).all()),
                            ", ".join(f"{k}: {v}" for k, v in per_p.items())))
    else:
        for n in ("Gold standard terbentuk", f"Tiap kelas >= {MIN_PER_CLASS} komentar", "Semua periode terwakili"):
            checks.append(Check(n, False, "data/gold_standard.csv belum ada"))

    lex = report_dir / "lexicon_evaluation.md"
    checks.append(Check("Evaluasi lexicon terhadap gold standard", lex.exists() and gold_file.exists(),
                        "ada" if lex.exists() else "jalankan scripts/04b_evaluate_lexicon.py"))
    return checks


def render_markdown(checks: list[Check]) -> str:
    done = all(c.ok for c in checks)
    lines = ["# Status Phase 1 (Data Foundation & Validation)\n",
             f"**{'SELESAI. Lanjut ke Phase 2.' if done else 'BELUM SELESAI.'}** "
             f"({sum(c.ok for c in checks)}/{len(checks)} syarat terpenuhi)\n",
             "| | Syarat | Keterangan |", "|:-:|---|---|"]
    lines += [f"| {'✅' if c.ok else '⬜'} | {c.name} | {c.detail} |" for c in checks]
    return "\n".join(lines)
