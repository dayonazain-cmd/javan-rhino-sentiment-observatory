"""Pembangun alat anotasi: satu file HTML mandiri (offline) dengan pintasan keyboard.

Data dibenamkan ke HTML, progres tersimpan otomatis di browser (localStorage), hasil diekspor
sebagai CSV lalu dimasukkan kembali ke file Excel dengan `scripts/02c_import_labels.py`.
Kolom periode SENGAJA tidak ditampilkan agar tidak memengaruhi penilaian annotator.
"""
import json
from pathlib import Path

import pandas as pd

from .config import FLAGS, LABELS

TEMPLATE = r"""<!doctype html>
<html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Anotasi __ANNOT__</title>
<style>
:root{--bg:#f6f6f4;--fg:#1c1c1c;--card:#fff;--mut:#6b6b6b;--bd:#d9d9d4;--pos:#2e9e5b;--net:#7a8a8c;--neg:#d64545;--acc:#2563eb}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--fg:#ececec;--card:#222;--mut:#a3a3a3;--bd:#444}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif}
main{max-width:760px;margin:0 auto;padding:16px}
.top{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;color:var(--mut);font-size:14px}
.bar{height:6px;background:var(--bd);border-radius:3px;margin:8px 0 16px;overflow:hidden}.bar>div{height:100%;background:var(--acc)}
.card{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:20px}
.title{color:var(--mut);font-size:13px;margin-bottom:10px}
.text{font-size:20px;line-height:1.55;white-space:pre-wrap;word-break:break-word;min-height:90px}
.row{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px}
button{font:inherit;border:1px solid var(--bd);background:var(--card);color:var(--fg);border-radius:8px;padding:10px 14px;cursor:pointer}
button:hover{border-color:var(--acc)}
.lab{flex:1;min-width:110px;font-weight:600;border-width:2px}
.lab[data-v=Positif]{color:var(--pos)}.lab[data-v=Netral]{color:var(--net)}.lab[data-v=Negatif]{color:var(--neg)}
.lab.on[data-v=Positif]{background:var(--pos);color:#fff;border-color:var(--pos)}
.lab.on[data-v=Netral]{background:var(--net);color:#fff;border-color:var(--net)}
.lab.on[data-v=Negatif]{background:var(--neg);color:#fff;border-color:var(--neg)}
.flag{font-size:14px;padding:6px 10px}.flag.on{background:var(--acc);color:#fff;border-color:var(--acc)}
kbd{font:12px monospace;border:1px solid var(--bd);border-radius:4px;padding:0 5px;margin-left:6px;opacity:.8}
textarea{width:100%;margin-top:12px;font:inherit;background:var(--card);color:var(--fg);border:1px solid var(--bd);border-radius:8px;padding:8px}
.help{margin-top:16px;color:var(--mut);font-size:13px}
</style></head><body><main>
<div class="top"><span><b>Annotator __ANNOT__</b> &middot; <span id="pos"></span></span><span id="prog"></span></div>
<div class="bar"><div id="fill" style="width:0"></div></div>
<div class="card">
  <div class="title" id="title"></div>
  <div class="text" id="text"></div>
  <div class="row" id="labels"></div>
  <div class="row" id="flags"></div>
  <textarea id="note" rows="2" placeholder="Catatan (opsional). Tekan Enter setelah selesai mengetik"></textarea>
</div>
<div class="row">
  <button id="prev">&larr; Sebelumnya</button><button id="skip">Lewati &rarr;</button>
  <button id="nextun">Ke yang belum dilabeli <kbd>N</kbd></button>
  <button id="export" style="margin-left:auto;border-color:var(--acc)">Ekspor CSV</button>
</div>
<div class="help">Pintasan: <kbd>1</kbd> Positif <kbd>2</kbd> Netral <kbd>3</kbd> Negatif &middot;
 flag: <kbd>S</kbd> Sarkasme <kbd>T</kbd> Tidak relevan <kbd>B</kbd> Bahasa asing <kbd>U</kbd> Tidak jelas (tekan lagi untuk batal) &middot;
 <kbd>&larr;</kbd>/<kbd>Backspace</kbd> kembali <kbd>&rarr;</kbd> lewati.
 Progres tersimpan otomatis di browser ini; <b>ekspor CSV secara berkala</b> sebagai cadangan.</div>
</main>
<script>
const ANNOT = __ANNOT_JSON__, LABELS = __LABELS__, FLAGS = __FLAGS__, DATA = __DATA__, INITIAL = __INITIAL__;
const KEY = 'anotasi_' + ANNOT + '_' + DATA.length + '_' + (DATA[0] ? DATA[0].id : '');
const $ = id => document.getElementById(id);
let state = {labels: {}, i: 0};
try { const s = localStorage.getItem(KEY); if (s) state = JSON.parse(s); } catch (e) {}
if (!Object.keys(state.labels).length) state.labels = JSON.parse(JSON.stringify(INITIAL));

function save() { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} }
function cur() { return DATA[state.i]; }
function rec(id) { return state.labels[id] || (state.labels[id] = {s: '', f: '', c: ''}); }
function nDone() { return DATA.filter(d => (state.labels[d.id] || {}).s).length; }

function render() {
  const d = cur(), r = state.labels[d.id] || {s: '', f: '', c: ''};
  $('pos').textContent = 'komentar ' + (state.i + 1) + ' dari ' + DATA.length;
  $('title').textContent = 'Video: ' + d.title;
  $('text').textContent = d.text;
  $('note').value = r.c || '';
  const n = nDone();
  $('prog').textContent = n + ' terlabeli (' + Math.round(100 * n / DATA.length) + '%)';
  $('fill').style.width = (100 * n / DATA.length) + '%';
  document.querySelectorAll('.lab').forEach(b => b.classList.toggle('on', b.dataset.v === r.s));
  document.querySelectorAll('.flag').forEach(b => b.classList.toggle('on', b.dataset.v === r.f));
}
function go(i) { if (document.activeElement) document.activeElement.blur(); state.i = Math.max(0, Math.min(DATA.length - 1, i)); save(); render(); }
function setLabel(v) {
  rec(cur().id).s = v; save();
  if (nDone() === DATA.length) { render(); alert('Semua komentar sudah dilabeli. Klik "Ekspor CSV".'); return; }
  if (state.i < DATA.length - 1) go(state.i + 1); else render();
}
function toggleFlag(v) { const r = rec(cur().id); r.f = r.f === v ? '' : v; save(); render(); }
function nextUnlabeled() {
  for (let k = 1; k <= DATA.length; k++) {
    const j = (state.i + k) % DATA.length;
    if (!(state.labels[DATA[j].id] || {}).s) return go(j);
  }
  alert('Tidak ada komentar yang belum dilabeli.');
}
function exportCsv() {
  const q = v => '"' + String(v || '').replace(/"/g, '""') + '"';
  const rows = ['comment_id,sentimen,flag,catatan'];
  DATA.forEach(d => { const r = state.labels[d.id]; if (r && (r.s || r.f || r.c)) rows.push([d.id, r.s, r.f, r.c].map(q).join(',')); });
  const blob = new Blob(['\ufeff' + rows.join('\n')], {type: 'text/csv;charset=utf-8'});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
  a.download = 'label_annotator_' + ANNOT + '.csv'; a.click();
}

const KEYS = {'1': 'Positif', '2': 'Netral', '3': 'Negatif'};
LABELS.forEach((v, n) => { const b = document.createElement('button'); b.className = 'lab'; b.dataset.v = v;
  b.innerHTML = v + '<kbd>' + (n + 1) + '</kbd>'; b.onclick = () => setLabel(v); $('labels').appendChild(b); });
const FKEY = {s: 'Sarkasme', t: 'Tidak relevan', b: 'Bahasa asing', u: 'Tidak jelas'};
FLAGS.forEach(v => { const b = document.createElement('button'); b.className = 'flag'; b.dataset.v = v;
  const k = Object.keys(FKEY).find(x => FKEY[x] === v); b.innerHTML = v + (k ? '<kbd>' + k.toUpperCase() + '</kbd>' : '');
  b.onclick = () => toggleFlag(v); $('flags').appendChild(b); });
$('prev').onclick = () => go(state.i - 1); $('skip').onclick = () => go(state.i + 1);
$('nextun').onclick = nextUnlabeled; $('export').onclick = exportCsv;
$('note').addEventListener('input', e => { rec(cur().id).c = e.target.value; save(); });
$('note').addEventListener('keydown', e => {   // Enter atau Esc: selesai menulis catatan, pintasan aktif lagi
  if (e.key === 'Enter' || e.key === 'Escape') { e.preventDefault(); e.target.blur(); }
});
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'TEXTAREA' || e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (KEYS[k]) setLabel(KEYS[k]);
  else if (FKEY[k]) toggleFlag(FKEY[k]);
  else if (k === 'arrowleft' || k === 'backspace') { e.preventDefault(); go(state.i - 1); }
  else if (k === 'arrowright') go(state.i + 1);
  else if (k === 'n') nextUnlabeled();
});
if (!(state.i >= 0 && state.i < DATA.length)) state.i = 0;
render();
</script></body></html>
"""


def _json(obj) -> str:
    """JSON aman disisipkan di dalam <script> (cegah penutupan tag dan separator baris)."""
    return (json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def build_tool_html(df: pd.DataFrame, annotator: str, out_path: Path) -> Path:
    data = [{"id": r.comment_id, "title": str(r.video_title), "text": "" if pd.isna(r.text_original) else str(r.text_original)}
            for r in df.itertuples()]
    initial = {}
    for r in df.itertuples():
        s = str(r.sentimen).strip().capitalize() if pd.notna(r.sentimen) else ""
        if s in LABELS:
            initial[r.comment_id] = {"s": s, "f": "" if pd.isna(r.flag) else str(r.flag),
                                     "c": "" if pd.isna(r.catatan) else str(r.catatan)}
    html = (TEMPLATE.replace("__ANNOT_JSON__", _json(annotator)).replace("__ANNOT__", annotator)
            .replace("__LABELS__", _json(LABELS)).replace("__FLAGS__", _json(FLAGS))
            .replace("__DATA__", _json(data)).replace("__INITIAL__", _json(initial)))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def import_labels(xlsx_path: Path, csv_path: Path, force: bool = False) -> dict:
    """Masukkan label hasil ekspor alat ke file Excel annotator.

    Sel kosong di Excel diisi. Sel yang sudah terisi dengan nilai BERBEDA hanya ditimpa jika force=True.
    """
    from .annotation import write_annotation_xlsx

    df = pd.read_excel(xlsx_path, dtype=str, keep_default_na=False)
    lab = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig").set_index("comment_id")

    bad = lab[(lab["sentimen"] != "") & ~lab["sentimen"].isin(LABELS)]
    bad_f = lab[(lab["flag"] != "") & ~lab["flag"].isin(FLAGS)]
    if len(bad) or len(bad_f):
        raise ValueError(f"CSV memuat label/flag tidak valid ({len(bad)} label, {len(bad_f)} flag).")
    unknown = lab.index.difference(df["comment_id"])
    if len(unknown):
        raise ValueError(f"{len(unknown)} comment_id di CSV tidak ada di {xlsx_path}. Apakah file annotator-nya benar?")

    stats = {"diisi": 0, "sama": 0, "bentrok": 0, "ditimpa": 0}
    df = df.set_index("comment_id")
    for cid, row in lab.iterrows():
        for col in ("sentimen", "flag", "catatan"):
            new, old = row[col], df.at[cid, col]
            if new == "" or new == old:
                stats["sama"] += new == old and new != ""
                continue
            if old == "":
                df.at[cid, col] = new
                stats["diisi"] += col == "sentimen"
            elif force:
                df.at[cid, col] = new
                stats["ditimpa"] += 1
            else:
                stats["bentrok"] += 1
    write_annotation_xlsx(df.reset_index(), xlsx_path)
    return stats
