"""Cek apakah Phase 1 sudah selesai.

    python scripts/04c_phase1_status.py
"""
from sentimen.config import REPORT_DIR
from sentimen.status import phase1_status, render_markdown


def main() -> None:
    md = render_markdown(phase1_status())
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "phase1_status.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
