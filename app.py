# -*- coding: utf-8 -*-
"""Aplikasi web Flask - Klasifikasi Persetujuan Kredit (Random Forest)
Jalankan lokal : python app.py   -> buka http://localhost:5000
Produksi/Render: gunicorn app:app
Butuh berkas hasil notebook di folder yang sama: model.joblib dan model_meta.json
"""
import json, os
import joblib
import pandas as pd
from flask import Flask, render_template_string, request, jsonify

app = Flask(__name__)
BASE = os.path.dirname(os.path.abspath(__file__))
MODEL = joblib.load(os.path.join(BASE, 'model.joblib'))          # dimuat sekali saat start
META = json.load(open(os.path.join(BASE, 'model_meta.json'), encoding='utf-8'))
NUM, CAT = META['features_num'], META['features_cat']

# ---- Label ramah pengguna (otomatis dipakai bila nama kolom cocok) ----
LABELS = {
    'person_age': ('Usia', 'tahun'),
    'person_income': ('Penghasilan per tahun', 'USD'),
    'cb_person_cred_hist_length': ('Lama riwayat kredit', 'tahun'),
    'person_home_ownership': ('Jaminan (status kepemilikan rumah)', ''),
    'previous_loan_defaults_on_file': ('Riwayat gagal bayar sebelumnya', ''),
}
OPTION_LABELS = {
    'person_home_ownership': {'OWN': 'Milik sendiri', 'MORTGAGE': 'Rumah KPR', 'RENT': 'Sewa', 'OTHER': 'Lainnya'},
    'previous_loan_defaults_on_file': {'No': 'Tidak pernah gagal bayar', 'Yes': 'Pernah gagal bayar'},
}

# ---- Contoh siap pakai (diklik -> formulir terisi -> langsung diprediksi) ----
EXAMPLE_SETS = [
    ('Profil kuat', 'Penghasilan tinggi, riwayat panjang, tanpa gagal bayar',
     {'person_age': 38, 'person_income': 120000, 'cb_person_cred_hist_length': 12,
      'person_home_ownership': 'OWN', 'previous_loan_defaults_on_file': 'No'}),
    ('Profil menengah', 'Penghasilan sedang, menyewa, tanpa gagal bayar',
     {'person_age': 29, 'person_income': 55000, 'cb_person_cred_hist_length': 5,
      'person_home_ownership': 'RENT', 'previous_loan_defaults_on_file': 'No'}),
    ('Profil berisiko', 'Penghasilan rendah, riwayat singkat, pernah gagal bayar',
     {'person_age': 23, 'person_income': 18000, 'cb_person_cred_hist_length': 2,
      'person_home_ownership': 'RENT', 'previous_loan_defaults_on_file': 'Yes'}),
]

def build_examples():
    """Hanya pakai contoh bila semua fitur & kategorinya ada di model; jika tidak, buat contoh generik."""
    feats = NUM + CAT
    out = []
    for title, desc, vals in EXAMPLE_SETS:
        ok = set(vals) == set(feats) and all(str(vals[c]) in META['cat_values'][c] for c in CAT)
        if ok:
            out.append({'title': title, 'desc': desc, 'vals': {k: str(v) for k, v in vals.items()}})
    if out:
        return out
    gen = []
    for title, q in [('Contoh nilai rendah', 0.2), ('Contoh nilai menengah', 0.5), ('Contoh nilai tinggi', 0.8)]:
        v = {c: str(round(lo + (hi - lo) * q, 2)) for c, (lo, hi) in META['num_range'].items()}
        for c in CAT:
            vs = META['cat_values'][c]
            v[c] = vs[min(int(q * len(vs)), len(vs) - 1)]
        gen.append({'title': title, 'desc': 'Nilai dibuat otomatis dari rentang data latih', 'vals': v})
    return gen

EXAMPLES = build_examples()

def field_meta():
    fields = []
    for c in NUM:
        lab, unit = LABELS.get(c, (c, ''))
        lo, hi = META['num_range'][c]
        fields.append({'name': c, 'kind': 'num', 'label': lab, 'unit': unit, 'lo': lo, 'hi': hi})
    for c in CAT:
        lab, _ = LABELS.get(c, (c, ''))
        opts = [(v, OPTION_LABELS.get(c, {}).get(v, v)) for v in META['cat_values'][c]]
        fields.append({'name': c, 'kind': 'cat', 'label': lab, 'options': opts})
    return fields

PAGE = r"""
<!doctype html><html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Prediksi Persetujuan Kredit | Random Forest</title>
<style>
:root{--bg:#f3f5fb;--card:#fff;--ink:#1c2540;--mute:#667089;--line:#e2e6f0;--pri:#2f4fd8;--pri2:#5a7bff;
--ok:#12805c;--okbg:#e8f7f0;--no:#c0392b;--nobg:#fdecea}
*{box-sizing:border-box}body{margin:0;font-family:Segoe UI,system-ui,-apple-system,Roboto,Arial,sans-serif;background:var(--bg);color:var(--ink)}
header{background:linear-gradient(135deg,#1b2a78,#3c5bff 70%,#6f8cff);color:#fff;padding:34px 20px 74px}
.w{max-width:960px;margin:0 auto}
header h1{margin:0 0 6px;font-size:1.65rem;letter-spacing:.2px}header p{margin:0;opacity:.9;font-size:.95rem}
.badges{margin-top:14px;display:flex;gap:8px;flex-wrap:wrap}
.badge{background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.28);padding:5px 11px;border-radius:99px;font-size:.8rem}
main{margin-top:-48px;padding:0 16px 40px}
.grid{display:grid;grid-template-columns:1.15fr .85fr;gap:18px}
@media(max-width:820px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border-radius:16px;padding:22px;box-shadow:0 6px 24px rgba(30,45,110,.10);border:1px solid var(--line)}
.card h2{margin:0 0 4px;font-size:1.08rem}.sub{color:var(--mute);font-size:.86rem;margin:0 0 16px}
.ex{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:6px}
@media(max-width:560px){.ex{grid-template-columns:1fr}}
.exb{cursor:pointer;text-align:left;background:#f7f9ff;border:1.5px solid var(--line);border-radius:12px;padding:11px 12px;font:inherit;color:var(--ink);transition:.15s}
.exb:hover{border-color:var(--pri2);background:#eef2ff;transform:translateY(-1px)}
.exb b{display:block;font-size:.9rem;margin-bottom:3px}.exb span{font-size:.76rem;color:var(--mute);line-height:1.3;display:block}
.or{display:flex;align-items:center;gap:10px;color:var(--mute);font-size:.8rem;margin:14px 0}
.or:before,.or:after{content:"";flex:1;height:1px;background:var(--line)}
.f{margin-bottom:13px}label{display:block;font-weight:600;font-size:.88rem;margin-bottom:5px}
.hint{display:block;font-weight:400;color:var(--mute);font-size:.76rem;margin-top:1px}
.in{position:relative}.in input,.in select{width:100%;padding:11px 12px;border:1.5px solid var(--line);border-radius:10px;font:inherit;background:#fff;color:var(--ink)}
.in input:focus,.in select:focus{outline:none;border-color:var(--pri);box-shadow:0 0 0 3px rgba(47,79,216,.15)}
.unit{position:absolute;right:12px;top:50%;transform:translateY(-50%);font-size:.78rem;color:var(--mute);pointer-events:none}
.row2{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media(max-width:560px){.row2{grid-template-columns:1fr}}
.btn{width:100%;margin-top:6px;padding:13px;border:0;border-radius:11px;font:inherit;font-weight:700;color:#fff;cursor:pointer;
background:linear-gradient(135deg,var(--pri),var(--pri2));box-shadow:0 4px 14px rgba(47,79,216,.35)}
.btn:hover{filter:brightness(1.06)}
.reset{background:none;border:0;color:var(--mute);cursor:pointer;font:inherit;font-size:.82rem;margin-top:10px;text-decoration:underline}
.err{background:#fff6e5;border:1px solid #f0b95a;color:#7a4b00;padding:11px 13px;border-radius:10px;margin-bottom:14px;font-size:.88rem}
.empty{text-align:center;color:var(--mute);padding:26px 8px}.empty .ic{font-size:2.4rem}
.verdict{border-radius:14px;padding:18px;text-align:center}
.verdict.ok{background:var(--okbg);border:1.5px solid #8fd5b6;color:var(--ok)}
.verdict.no{background:var(--nobg);border:1.5px solid #eba39b;color:var(--no)}
.verdict .big{font-size:1.7rem;font-weight:800;letter-spacing:.5px}.verdict .ic{font-size:2rem}
.meter{margin:18px 0 6px}.meter .lab{display:flex;justify-content:space-between;font-size:.82rem;margin-bottom:5px}
.bar{height:12px;background:#e9edf7;border-radius:99px;overflow:hidden}.bar i{display:block;height:100%;border-radius:99px;transition:width .8s}
.bar .g{background:linear-gradient(90deg,#27ae80,#12805c)}.bar .r{background:linear-gradient(90deg,#e8776a,#c0392b)}
.sum{margin-top:16px;border-top:1px dashed var(--line);padding-top:12px;font-size:.84rem}
.sum div{display:flex;justify-content:space-between;padding:4px 0;color:var(--mute)}.sum b{color:var(--ink);font-weight:600;text-align:right}
.mt{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:6px}
.m{background:#f7f9ff;border:1px solid var(--line);border-radius:12px;padding:10px;text-align:center}
.m b{display:block;font-size:1.15rem;color:var(--pri)}.m span{font-size:.74rem;color:var(--mute)}
.note{font-size:.76rem;color:var(--mute);margin-top:12px;line-height:1.45}
footer{text-align:center;color:var(--mute);font-size:.78rem;padding:0 16px 30px}
</style></head><body>
<header><div class="w">
 <h1>Prediksi Persetujuan Kredit Nasabah</h1>
 <p>Klasifikasi disetujui atau ditolak berdasarkan usia, penghasilan, jaminan, dan riwayat kredit</p>
 <div class="badges"><span class="badge">Algoritma Random Forest</span><span class="badge">UTS Pembelajaran Mesin</span><span class="badge">Daegal Fauzan Kadafi</span></div>
</div></header>
<main><div class="w grid">
 <section class="card">
  <h2>Coba cepat dengan contoh</h2>
  <p class="sub">Klik salah satu contoh, formulir terisi dan hasil langsung muncul.</p>
  <div class="ex">
   {% for e in examples %}
   <button type="button" class="exb" data-vals='{{ e.vals|tojson }}'><b>{{ e.title }}</b><span>{{ e.desc }}</span></button>
   {% endfor %}
  </div>
  <div class="or">atau isi sendiri</div>
  {% if error %}<div class="err">{{ error }}</div>{% endif %}
  <form id="frm" method="post" action="/" novalidate>
   <div class="row2">
   {% for f in fields if f.kind=='num' %}
    <div class="f"><label for="{{ f.name }}">{{ f.label }} <span class="hint">(data latih {{ '{:,.0f}'.format(f.lo) }}-{{ '{:,.0f}'.format(f.hi) }})</span></label>
     <div class="in"><input id="{{ f.name }}" name="{{ f.name }}" type="number" step="any" min="0" required value="{{ vals.get(f.name,'') }}">
     {% if f.unit %}<span class="unit">{{ f.unit }}</span>{% endif %}</div></div>
   {% endfor %}
   </div>
   {% for f in fields if f.kind=='cat' %}
    <div class="f"><label for="{{ f.name }}">{{ f.label }}</label>
     <div class="in"><select id="{{ f.name }}" name="{{ f.name }}" required>
      <option value="" disabled {{ 'selected' if not vals.get(f.name) }}>Pilih...</option>
      {% for v,l in f.options %}<option value="{{ v }}" {{ 'selected' if vals.get(f.name)==v }}>{{ l }}</option>{% endfor %}
     </select></div></div>
   {% endfor %}
   <button class="btn" type="submit">Prediksi Sekarang</button>
   <button class="reset" type="button" id="rst">Kosongkan formulir</button>
  </form>
 </section>

 <aside style="display:flex;flex-direction:column;gap:18px">
  <section class="card">
   <h2>Hasil prediksi</h2>
   {% if result %}
    <p class="sub">Keputusan model Random Forest</p>
    <div class="verdict {{ 'ok' if result.approved else 'no' }}">
     <div class="ic">{{ '✔' if result.approved else '✖' }}</div>
     <div class="big">{{ 'DISETUJUI' if result.approved else 'DITOLAK' }}</div>
    </div>
    <div class="meter"><div class="lab"><span>Peluang disetujui</span><b>{{ '%.1f'|format(result.p_yes*100) }}%</b></div>
     <div class="bar"><i class="g" style="width:{{ '%.1f'|format(result.p_yes*100) }}%"></i></div></div>
    <div class="meter"><div class="lab"><span>Peluang ditolak</span><b>{{ '%.1f'|format(result.p_no*100) }}%</b></div>
     <div class="bar"><i class="r" style="width:{{ '%.1f'|format(result.p_no*100) }}%"></i></div></div>
    <div class="sum">
     {% for f in fields %}<div><span>{{ f.label }}</span><b>{{ shown[f.name] }}</b></div>{% endfor %}
    </div>
   {% else %}
    <div class="empty"><div class="ic">📋</div>Belum ada prediksi.<br>Pilih contoh atau isi formulir lalu tekan <b>Prediksi</b>.</div>
   {% endif %}
  </section>
  <section class="card">
   <h2>Kinerja model (data uji)</h2>
   <div class="mt">
    <div class="m"><b>{{ '%.2f'|format(meta.metrics.acc) }}%</b><span>Akurasi</span></div>
    <div class="m"><b>{{ '%.2f'|format(meta.metrics.f1) }}%</b><span>F1-score</span></div>
    <div class="m"><b>{{ '%.2f'|format(meta.metrics.rec) }}%</b><span>Recall</span></div>
    <div class="m"><b>{{ '%.3f'|format(meta.metrics.auc) }}</b><span>ROC-AUC</span></div>
   </div>
   <p class="note">Hasil bersifat alat bantu akademik pada data publik dan bukan keputusan kredit yang sebenarnya.</p>
  </section>
 </aside>
</div></main>
<footer>Universitas Bale Bandung &middot; Teknik Informatika &middot; Dibangun dengan Flask dan scikit-learn</footer>
<script>
const frm=document.getElementById('frm');
document.querySelectorAll('.exb').forEach(b=>b.addEventListener('click',()=>{
  const v=JSON.parse(b.dataset.vals);
  Object.keys(v).forEach(k=>{const el=document.getElementById(k); if(el) el.value=v[k];});
  frm.submit();
}));
document.getElementById('rst').addEventListener('click',()=>{frm.querySelectorAll('input').forEach(i=>i.value='');frm.querySelectorAll('select').forEach(s=>s.selectedIndex=0);});
</script></body></html>
"""

def parse(form):
    """Validasi masukan; kembalikan (DataFrame satu baris, pesan_error)."""
    row = {}
    for c in NUM:
        raw = str(form.get(c) if form.get(c) is not None else '').strip().replace(',', '.')
        lab = LABELS.get(c, (c, ''))[0]
        if raw == '':
            return None, f'Kolom "{lab}" wajib diisi.'
        try:
            v = float(raw)
        except ValueError:
            return None, f'Kolom "{lab}" harus berupa angka.'
        if v < 0:
            return None, f'Kolom "{lab}" tidak boleh negatif.'
        row[c] = v
    for c in CAT:
        v = str(form.get(c) if form.get(c) is not None else '').strip()
        lab = LABELS.get(c, (c, ''))[0]
        if v not in META['cat_values'][c]:
            return None, f'Pilihan "{lab}" tidak valid.'
        row[c] = v
    return pd.DataFrame([row], columns=NUM + CAT), None

def predict(df):
    p = MODEL.predict_proba(df)[0]
    classes = list(MODEL.classes_)
    p_yes = float(p[classes.index(1)])
    return {'approved': p_yes >= 0.5, 'p_yes': p_yes, 'p_no': 1 - p_yes}

def pretty(df):
    out = {}
    for c in NUM:
        unit = LABELS.get(c, ('', ''))[1]
        out[c] = f'{df[c].iloc[0]:,.0f} {unit}'.strip()
    for c in CAT:
        v = df[c].iloc[0]
        out[c] = OPTION_LABELS.get(c, {}).get(v, v)
    return out

@app.route('/', methods=['GET', 'POST'])
def index():
    result = error = None
    vals, shown = {}, {}
    if request.method == 'POST':
        vals = request.form.to_dict()
        df, error = parse(request.form)
        if error is None:
            result = predict(df)
            shown = pretty(df)
    return render_template_string(PAGE, fields=field_meta(), examples=EXAMPLES, vals=vals,
                                  result=result, error=error, meta=META, shown=shown)

@app.route('/api/predict', methods=['POST'])
def api():
    data = request.get_json(silent=True) or {}
    df, error = parse(data)
    if error:
        return jsonify({'error': error}), 400
    r = predict(df)
    return jsonify({'keputusan': 'disetujui' if r['approved'] else 'ditolak',
                    'prob_disetujui': round(r['p_yes'], 4), 'prob_ditolak': round(r['p_no'], 4)})

@app.route('/health')
def health():
    return {'status': 'ok'}

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=False)
