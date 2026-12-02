"""Level 3: benchmark LLM zero-shot dan few-shot.

Adil terhadap model lain: LLM mendapat ringkasan pedoman anotasi yang sama dengan annotator manusia,
dievaluasi pada gold standard yang sama, dan contoh few-shot HANYA diambil dari data latih fold
yang bersangkutan (tidak pernah dari komentar yang sedang dinilai).

Privasi: hanya teks komentar dan judul video yang dikirim ke API, tanpa nama akun atau ID kanal.
Semua respons di-cache ke disk, jadi menjalankan ulang tidak menambah biaya dan hasilnya reprodusibel.
"""
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import pandas as pd

from .config import CACHE_DIR, LABELS, RANDOM_STATE
from .modeling import outer_folds

DEFAULT_MODEL = "claude-haiku-5-5"

SYSTEM_PROMPT = """Anda adalah annotator sentimen untuk komentar YouTube berbahasa Indonesia tentang rencana translokasi Badak Jawa dan pihak-pihak yang terlibat (pemerintah, pejabat, pengelola taman nasional, investor).

Tugas: tentukan SENTIMEN komentar, yaitu nada evaluatif komentar terhadap isu, pihak, atau kondisi yang dibicarakan. Nilai berdasarkan apa yang ditulis, bukan pendapat Anda sendiri tentang isunya. Sentimen berbeda dari sikap pro/kontra translokasi.

Label:
- Positif: memuji, mendukung, mengapresiasi, berharap baik, mendoakan.
- Negatif: menolak, mengkritik, menyalahkan, mengejek, mencurigai, kecewa, marah.
- Netral: memberi informasi, bertanya, atau tidak mengandung penilaian.

Aturan kasus sulit:
- Doa dan harapan ("semoga selamat", "amin") -> Positif.
- Ungkapan sedih/kasihan tanpa menyalahkan siapa pun -> Netral; jika jelas menyalahkan pihak tertentu -> Negatif.
- Pertanyaan biasa -> Netral. Pertanyaan retoris yang menyindir -> Negatif.
- Sarkasme: beri label makna sebenarnya (umumnya Negatif).
- Campuran positif dan negatif: ikuti nada dominan; jika seimbang -> Netral.
- Hanya emoji: nilai dari emoji; jika ambigu -> Netral.
- Spam, iklan, atau tidak berhubungan dengan isu -> Netral.
- Menyebut tokoh tanpa penilaian -> Netral.

Jawab HANYA dengan satu objek JSON: {"label": "Positif" | "Netral" | "Negatif"}"""

FEWSHOT_HEADER = "Contoh komentar yang sudah dilabeli:\n"


# ----------------------------------------------------------------------------- prompt dan parsing
def format_item(text: str, title: str | None = None) -> str:
    text = " ".join(str(text).split())
    return (f"Judul video: {title}\n" if title else "") + f"Komentar: {text}"


def build_user_prompt(text: str, title: str | None = None, examples: list[tuple[str, str]] | None = None) -> str:
    """examples: daftar (teks, label). Kosong/None = zero-shot."""
    parts = []
    if examples:
        parts.append(FEWSHOT_HEADER + "\n".join(
            f'{i}. Komentar: {" ".join(str(t).split())}\n   Label: {l}' for i, (t, l) in enumerate(examples, 1)))
    parts.append("Labeli komentar berikut.\n" + format_item(text, title))
    return "\n\n".join(parts)


_LABEL_RE = re.compile(r"\b(positif|netral|negatif)\b", re.I)


def parse_label(raw: str) -> str | None:
    """Ambil label dari respons. Utamakan JSON; cadangan: kata label pertama. None bila gagal."""
    if not raw:
        return None
    m = re.search(r"\{.*?\}", raw, re.S)
    if m:
        try:
            v = str(json.loads(m.group(0)).get("label", "")).strip().capitalize()
            if v in LABELS:
                return v
        except (json.JSONDecodeError, AttributeError):
            pass
    found = {x.capitalize() for x in _LABEL_RE.findall(raw)}
    return found.pop() if len(found) == 1 else None   # ambigu (lebih dari satu label) dianggap gagal


def pick_examples(df: pd.DataFrame, train_idx: np.ndarray, k_per_class: int = 3,
                  seed: int = RANDOM_STATE) -> list[tuple[str, str]]:
    """Contoh few-shot seimbang dari data latih fold, diacak agar urutan kelas tidak bias."""
    rng = np.random.default_rng(seed)
    chosen = []
    for lab in LABELS:
        pool = [i for i in train_idx if df["label"].iloc[i] == lab and 3 <= len(str(df["text_original"].iloc[i])) <= 280]
        chosen += list(rng.choice(pool, size=min(k_per_class, len(pool)), replace=False)) if pool else []
    rng.shuffle(chosen)
    return [(df["text_original"].iloc[i], df["label"].iloc[i]) for i in chosen]


# ----------------------------------------------------------------------------- klien dan cache
class LLMClient(Protocol):
    model: str

    def complete(self, system: str, user: str) -> str: ...


class AnthropicClient:
    """Klien Anthropic: temperature 0, retry dengan backoff pada error sementara."""

    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None, max_retries: int = 5):
        import anthropic
        self._anthropic = anthropic
        self.client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self.model, self.max_retries = model, max_retries

    def complete(self, system: str, user: str) -> str:
        a = self._anthropic
        for attempt in range(self.max_retries):
            try:
                r = self.client.messages.create(model=self.model, max_tokens=40, temperature=0,
                                                system=system, messages=[{"role": "user", "content": user}])
                return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
            except (a.RateLimitError, a.APIConnectionError, a.InternalServerError):
                time.sleep(min(2 ** attempt, 30))
            except a.APIStatusError as e:
                if e.status_code in (429, 500, 502, 503, 529):
                    time.sleep(min(2 ** attempt, 30))
                else:
                    raise
        raise RuntimeError(f"Gagal memanggil API setelah {self.max_retries} percobaan")


class ResponseCache:
    """Cache JSONL: kunci = hash(model, system, user). Aman dipakai ulang antar eksperimen."""

    def __init__(self, path: Path = CACHE_DIR / "llm_responses.jsonl"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._d: dict[str, str] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._d[rec["k"]] = rec["r"]

    @staticmethod
    def key(model: str, system: str, user: str) -> str:
        return hashlib.sha256(json.dumps([model, system, user], ensure_ascii=False).encode()).hexdigest()

    def get(self, k: str) -> str | None:
        return self._d.get(k)

    def put(self, k: str, response: str) -> None:
        self._d[k] = response
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"k": k, "r": response}, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------- klasifikasi
def build_prompts(df: pd.DataFrame, mode: str, k_per_class: int = 3, n_outer: int = 5,
                  seed: int = RANDOM_STATE) -> list[str]:
    """Satu prompt user per baris df. Few-shot memakai contoh dari data latih fold tempat baris itu menjadi uji."""
    if mode == "zero":
        return [build_user_prompt(t, ti) for t, ti in zip(df["text_original"], df["video_title"])]
    if mode != "few":
        raise ValueError("mode harus 'zero' atau 'few'")
    prompts = [""] * len(df)
    for tr, te in outer_folds(df["label"], n_outer, seed):
        ex = pick_examples(df, tr, k_per_class, seed)
        for i in te:
            prompts[i] = build_user_prompt(df["text_original"].iloc[i], df["video_title"].iloc[i], ex)
    return prompts


def classify(prompts: list[str], client: LLMClient, cache: ResponseCache, workers: int = 4,
             progress: Callable[[int, int], None] | None = None) -> pd.DataFrame:
    """Return DataFrame(pred, parse_ok, raw). Prediksi yang gagal di-parse diisi 'Netral' dan ditandai."""
    def one(user: str) -> str:
        k = cache.key(client.model, SYSTEM_PROMPT, user)
        hit = cache.get(k)
        if hit is not None:
            return hit
        resp = client.complete(SYSTEM_PROMPT, user)
        cache.put(k, resp)
        return resp

    raws = [None] * len(prompts)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(one, prompts), 1):
            raws[i - 1] = r
            if progress and i % 50 == 0:
                progress(i, len(prompts))
    parsed = [parse_label(r) for r in raws]
    return pd.DataFrame({"pred": [p or "Netral" for p in parsed], "parse_ok": [p is not None for p in parsed], "raw": raws})


def estimate_cost(prompts: list[str]) -> dict:
    """Perkiraan kasar token masukan (karakter / 3,5) untuk keputusan sebelum menjalankan."""
    chars = sum(len(SYSTEM_PROMPT) + len(p) for p in prompts)
    return {"n_panggilan": len(prompts), "perkiraan_token_masukan": int(chars / 3.5),
            "perkiraan_token_keluaran": len(prompts) * 12}
