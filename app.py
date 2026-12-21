import io
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.components.v1 import html as render_html

# Impor algoritma inti murni dari solver.py
from solver import jalankan_analisis_asli, pecah_ujung

st.set_page_config(page_title="HydroFlow Studio", page_icon="💧", layout="wide")


# ==============================================================================
# 1. KONFIGURASI TEMA (Otomatis dari .streamlit/config.toml) & DATA DEFAULT
# ==============================================================================
def _c(key, default):
    """Membaca opsi tema dari .streamlit/config.toml dengan nilai cadangan aman."""
    try:
        return st.get_option(key) or default
    except Exception:
        return default


C_BG = _c("theme.backgroundColor", "#450C21")
C_CARD = _c("theme.secondaryBackgroundColor", "#2E0715")
C_HEAD = _c("theme.codeBackgroundColor", "#21040E")
C_MAUVE = _c("theme.borderColor", "#A33E43")
C_BLUE = _c("theme.primaryColor", "#75C3D1")
C_CREAM = _c("theme.textColor", "#FBF2DA")
PALET = _c("theme.chartCategoricalColors", [C_BLUE, "#D9FFD2", C_CREAM, "#E8999E", C_MAUVE, "#56A8B8", "#B8E6B0"])
C_GREEN = PALET[1] if len(PALET) > 1 else "#D9FFD2"

# Konfigurasi toolbar Plotly: hanya menyisakan tombol Save PNG tajam (scale 2)
PLOTLY_CONFIG = {
    "displaylogo": False,
    "displayModeBar": "hover",
    "modeBarButtons": [["toImage"]],
    "toImageButtonOptions": {"format": "png", "filename": "grafik_debit_hydroflow", "scale": 2},
}

DEFAULT_SIMPUL = [
    {"name": "A", "q": 100.0}, {"name": "B", "q": -20.0},
    {"name": "C", "q": -30.0}, {"name": "D", "q": -50.0},
]
DEFAULT_PIPA = [
    {"name": "AB", "k": 2.0, "loops": [1, 0]}, {"name": "BC", "k": 1.0, "loops": [1, -1]},
    {"name": "AC", "k": 4.0, "loops": [-1, 0]}, {"name": "BD", "k": 5.0, "loops": [0, 1]},
    {"name": "CD", "k": 1.0, "loops": [0, -1]},
]

STYLE_CSS = f"""<style>
.hf-wrap{{overflow-x:auto;border:1px solid {C_MAUVE}8c;border-radius:10px;background:{C_CARD};}}
.hf-tbl{{width:100%;border-collapse:collapse;font-size:13px;font-family:monospace;color:{C_CREAM};}}
.hf-tbl th{{padding:8px 10px;background:{C_HEAD};color:{C_BLUE};border-bottom:1px solid {C_MAUVE};font-size:11px;}}
.hf-tbl td{{padding:7px 10px;border-bottom:1px solid rgba(163,62,67,.25);}}.hf-tbl tr:last-child td{{border-bottom:none;}}
.hf-pill{{display:inline-block;padding:2px 9px;border-radius:99px;font-size:11px;font-weight:600;}}
.hf-ok,.hf-sub-green{{background:rgba(217,255,210,.15);color:{C_GREEN};border:1px solid rgba(217,255,210,.45);}}
.hf-bad,.hf-sub-bad{{background:rgba(163,62,67,.28);color:#FFB4B8;border:1px solid {C_MAUVE};}}
.hf-sub-blue{{background:rgba(117,195,209,.15);color:{C_BLUE};}}.hf-sub-cream{{background:rgba(251,242,218,.12);color:{C_CREAM};}}
.hf-kpi-lbl{{font-size:12px;color:{C_CREAM};opacity:.8;margin-bottom:5px;}}
.hf-kpi-val{{font-size:19px;font-weight:800;font-family:monospace;margin-bottom:7px;}}
.hf-kpi-st{{font-size:15px;font-weight:800;margin-bottom:7px;}}
.hf-cap{{text-align:center;font-size:11px;color:{C_CREAM};opacity:.75;margin:-10px 0 6px;font-family:monospace;}}
[data-testid="stPlotlyChart"] [data-testid="StyledFullScreenButton"],[data-testid="stPlotlyChart"] [data-testid="stElementToolbar"],[data-testid="stPlotlyChart"] button[title*="fullscreen" i],[data-testid="stPlotlyChart"] button[aria-label*="fullscreen" i]{{display:none !important;}}
</style>"""


# ==============================================================================
# 2. UTILITAS BACA FILE (.TXT / .XLSX), TEMPLATE & EXPORT HASIL
# ==============================================================================
def esc(s):
    """Melindungi string dari karakter khusus HTML/SVG."""
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def pisah_kolom(s):
    """Memecah baris teks menjadi kolom berdasarkan tab, titik koma, koma, atau spasi."""
    if "\t" in s:
        return [t.strip() for t in s.split("\t") if t.strip()]
    if ";" in s:
        return [t.strip() for t in s.split(";") if t.strip()]
    return s.replace(",", " ").split()


def baca_pipa(lines):
    """Membaca baris data pipa (nama, resistansi K, dan arah setiap loop)."""
    pipa, max_l = [], 0
    for raw in lines:
        s = str(raw).strip()
        if not s or s.upper() == "[PIPA]" or s.upper().startswith("PIPA"):
            continue
        tok = pisah_kolom(s)
        if len(tok) < 3:
            continue
        loops = [1 if int(float(x)) > 0 else (-1 if int(float(x)) < 0 else 0) for x in tok[2:]]
        max_l = max(max_l, len(loops))
        pipa.append({"name": tok[0].upper(), "k": max(float(tok[1].replace(",", ".")), 1e-4), "loops": loops})
    if not pipa:
        raise ValueError("Data pipa kosong atau tidak ditemukan.")
    for p in pipa:
        p["loops"].extend([0] * (max_l - len(p["loops"])))
    return pipa, max(1, max_l)


def baca_simpul(lines):
    """Membaca baris data simpul (nama simpul dan debit eksternal)."""
    simpul = []
    for raw in lines:
        s = str(raw).strip()
        if not s or s.upper() == "[SIMPUL]" or s.upper().startswith("SIMPUL"):
            continue
        tok = pisah_kolom(s)
        if len(tok) >= 2:
            simpul.append({"name": tok[0].upper(), "q": float(tok[1].replace(",", "."))})
    if not simpul:
        raise ValueError("Data simpul kosong atau tidak ditemukan.")
    return simpul


def parse_txt(text):
    """Memisahkan bagian [PIPA] dan [SIMPUL] dari satu file TXT gabungan."""
    sec, isi = "", {"PIPA": [], "SIMPUL": []}
    for raw in text.splitlines():
        s = raw.strip()
        if s.upper() in ("[PIPA]", "[SIMPUL]"):
            sec = s.upper()[1:-1]
        elif s and sec:
            isi[sec].append(s)
    return baca_pipa(isi["PIPA"]), baca_simpul(isi["SIMPUL"])


def lengkapi_simpul(pipes, nodes):
    """Menambahkan simpul ujung pipa yang belum ada di daftar simpul dengan debit 0."""
    hasil = [dict(x) for x in nodes]
    ada = {n["name"] for n in hasil}
    for p in pipes:
        for s in pecah_ujung(p["name"]):
            if s and s not in ada:
                hasil.append({"name": s, "q": 0.0})
                ada.add(s)
    return hasil


def proses_upload(kunci, raw, nodes_lama, pipes_lama, lc_lama):
    """Memproses unggahan Excel (.xlsx/.xls) atau TXT (.txt) menjadi data aplikasi."""
    if kunci == "xl":
        xl = pd.ExcelFile(io.BytesIO(raw))
        sp = next((s for s in xl.sheet_names if "PIPA" in s.upper()), xl.sheet_names[0])
        ss = next((s for s in xl.sheet_names if "SIMPUL" in s.upper()), xl.sheet_names[1] if len(xl.sheet_names) > 1 else None)
        df_p = pd.read_excel(io.BytesIO(raw), sheet_name=sp, header=None).values
        pipes, lc = baca_pipa(["\t".join("" if pd.isna(x) else str(x) for x in r) for r in df_p])
        if ss:
            df_s = pd.read_excel(io.BytesIO(raw), sheet_name=ss, header=None).values
            nodes = baca_simpul(["\t".join("" if pd.isna(x) else str(x) for x in r) for r in df_s])
        else:
            nodes = lengkapi_simpul(pipes, nodes_lama)
        return pipes, lc, nodes

    txt = raw.decode("utf-8", errors="ignore")
    if "[PIPA]" in txt.upper() and "[SIMPUL]" in txt.upper():
        (pipes, lc), nodes = parse_txt(txt)
        return pipes, lc, nodes
    if kunci == "p":
        pipes, lc = baca_pipa(txt.splitlines())
        return pipes, lc, lengkapi_simpul(pipes, nodes_lama)
    return pipes_lama, lc_lama, baca_simpul(txt.splitlines())


def ke_excel(sheets):
    """Menulis kumpulan DataFrame ke file Excel di memori (BytesIO)."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for nama, df in sheets.items():
            df.to_excel(w, sheet_name=nama, index=False)
    return buf.getvalue()


def template_excel():
    """Membuat file template input Excel (.xlsx) untuk pengguna."""
    return ke_excel({
        "PIPA": pd.DataFrame([[p["name"], p["k"], *p["loops"]] for p in DEFAULT_PIPA], columns=["Pipa", "K", "Loop1", "Loop2"]),
        "SIMPUL": pd.DataFrame([[s["name"], s["q"]] for s in DEFAULT_SIMPUL], columns=["Simpul", "Debit"]),
    })


def template_txt():
    """Membuat teks template input gabungan (.txt) untuk pengguna."""
    pipa = "\n".join(f"{p['name']}\t{p['k']:g}\t" + "\t".join(map(str, p["loops"])) for p in DEFAULT_PIPA)
    simpul = "\n".join(f"{s['name']}\t{s['q']:g}" for s in DEFAULT_SIMPUL)
    return f"[PIPA]\nPipa\tK\tLoop1\tLoop2\n{pipa}\n\n[SIMPUL]\nSimpul\tDebit\n{simpul}\n"


def export_excel(res):
    """Menyusun laporan lengkap hasil Hardy Cross & Newton-Raphson ke format Excel."""
    return ke_excel({
        "Hasil_HC_vs_NR": pd.DataFrame([{
            "Pipa": p, "K": res["data_pipa"][p]["K"], "Q_Awal": res["Q_awal"][p],
            "Q_Hardy_Cross": res["Q_hc"][p], "Q_Newton_Raphson": res["Q_nr"][p],
            "Selisih_HC_NR": abs(res["Q_hc"][p] - res["Q_nr"][p]),
        } for p in res["daftar_urutan_pipa"]]),
        "Residual_dan_Bukti_NR": pd.DataFrame([{
            "Loop": f"Loop {i + 1}", "Residual_HC": res["res_hc"][i],
            "Residual_NR": res["res_nr"][i], "Uji_dQ_NR": res["dQ_nr_bukti"][i],
        } for i in range(len(res["res_hc"]))]),
        "Log_Iterasi_HC": pd.DataFrame({"Iterasi": res["catatan_iterasi"], **res["catatan_Q_raw"]}),
        "Log_Iterasi_NR": pd.DataFrame({"Iterasi": res["catatan_iterasi_nr"], **res["catatan_Q_nr_raw"]}),
    })


def export_txt(res, metode="B"):
    """Menyusun laporan ringkas hasil perhitungan ke format teks (.txt)."""
    baris = [
        "=== HASIL PEMBUKTIAN: HARDY CROSS VS NEWTON-RAPHSON ===",
        f"Metode: {metode} (Tol: {res['toleransi']}) | n: {res['n']} | Iterasi HC: {res['iterasi_hc']} | Iterasi NR: {res['iterasi_nr']}",
        "Pipa   | Q Awal       | Q Hardy Cross   | Q Newton-Raphson | Selisih |HC-NR|", "-" * 76,
        *[f"{p:<6} | {res['Q_awal'][p]:>12.4f} | {res['Q_hc'][p]:>15.8f} | {res['Q_nr'][p]:>16.8f} | {abs(res['Q_hc'][p] - res['Q_nr'][p]):>15.2e}" for p in res["daftar_urutan_pipa"]],
        f"\nSelisih maks |HC-NR|     : {res['max_selisih']:.2e}",
        f"Residual loop (HC)       : {[round(x, 8) for x in res['res_hc']]}",
        f"Residual loop (NR)       : {[round(x, 8) for x in res['res_nr']]}",
        f"Uji maks |dQ_NR|         : {res['max_koreksi_NR']:.2e} (batas {res['toleransi']})",
        f"Error simpul K-I (HC/NR) : {res['max_err_hc']:.2e} / {res['max_err_nr']:.2e}",
        f"Status Akhir             : {'COCOK & VALID' if res['semua_cocok'] else 'BELUM COCOK'}",
    ]
    return "\n".join(baris) + "\n"


# ==============================================================================
# 3. KOMPONEN VISUALISASI: TABEL HTML, KARTU KPI, SKEMA SVG & GRAFIK PLOTLY
# ==============================================================================
def tabel_html(headers, rows, aligns=None):
    """Merender tabel HTML bertema Night Bordeaux dengan perataan kolom fleksibel."""
    al = aligns or ["left"] * len(headers)
    th = "".join(f'<th style="text-align:{al[i]}">{h}</th>' for i, h in enumerate(headers))
    tb = "".join("<tr>" + "".join(f'<td style="text-align:{al[i]}">{c}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="hf-wrap"><table class="hf-tbl"><thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table></div>'


def kpi(lbl, val, sub, cls_sub="hf-sub-blue", status=False, color=C_CREAM):
    """Menampilkan isi kartu ringkasan KPI."""
    st.markdown(
        f'<div class="hf-kpi-lbl">{lbl}</div>'
        f'<div class="{"hf-kpi-st" if status else "hf-kpi-val"}" style="color:{color};">{esc(val)}</div>'
        f'<span class="hf-pill {cls_sub}">{sub}</span>',
        unsafe_allow_html=True,
    )


def buat_skema_svg(res, mode="HC"):
    """Menggambar skema jaringan pipa interaktif (SVG beranimasi) dengan tata letak BFS otomatis."""
    nodes = list(res["debit_simpul"].keys())
    if not nodes:
        return f'<div style="color:{C_CREAM};text-align:center;padding:40px;">Tidak ada data simpul.</div>'
    is_hc = mode == "HC"
    q_map, saldo = (res["Q_hc"], res["saldo_hc"]) if is_hc else (res["Q_nr"], res["saldo_nr"])
    col_q, mk_q, lbl_q = (C_BLUE, "arrB", "Q<sub>HC</sub>") if is_hc else (C_GREEN, "arrG", "Q<sub>NR</sub>")

    adj = {s: set() for s in nodes}
    for nm in res["daftar_urutan_pipa"]:
        u, v = pecah_ujung(nm)
        if u != v and u in adj and v in adj:
            adj[u].add(v)
            adj[v].add(u)

    # Susun posisi simpul per lapisan (BFS) mulai dari simpul sumber terbesar
    sumber = max(nodes, key=res["debit_simpul"].get)
    lvl, antrean, idx = {sumber: 0}, [sumber], 0
    while idx < len(antrean) or len(lvl) < len(nodes):
        if idx >= len(antrean):
            sisa = next(n for n in nodes if n not in lvl)
            lvl[sisa] = max(lvl.values()) + 1
            antrean.append(sisa)
        cur = antrean[idx]
        idx += 1
        for nb in sorted(adj[cur]):
            if nb not in lvl:
                lvl[nb] = lvl[cur] + 1
                antrean.append(nb)

    W, H, max_l = 540, 316, max(lvl.values())
    cols = [[n for n in nodes if lvl[n] == c] for c in range(max_l + 1)]
    coords, grid, yn = {}, {}, {}
    for ci, col in enumerate(cols):
        col.sort(key=lambda n: (n,) if ci == 0 else (sum(yn[b] for b in adj[n] if b in yn) / max(1, sum(1 for b in adj[n] if b in yn)), n))
        x = W / 2 if max_l == 0 else 86 + (ci / max_l) * (W - 172)
        for ri, n in enumerate(col):
            yn[n] = 0.5 if len(col) == 1 else ri / (len(col) - 1)
            coords[n], grid[n] = (x, 58 + yn[n] * (H - 116)), (ci, ri)

    elems = []
    for nm in res["daftar_urutan_pipa"]:
        u, v = pecah_ujung(nm)
        if u == v or u not in coords or v not in coords:
            continue
        qv = q_map[nm]
        sn, en = (u, v) if qv >= 0 else (v, u)
        (sx, sy), (ex, ey) = coords[sn], coords[en]
        tip = (
            f"Pipa {esc(nm)} | K={res['data_pipa'][nm]['K']:.2f} | "
            f"Q_awal={res['Q_awal'][nm]:.4f} | Q_HC={res['Q_hc'][nm]:.4f} | "
            f"Q_NR={res['Q_nr'][nm]:.4f} | |HC-NR|={abs(res['Q_hc'][nm] - res['Q_nr'][nm]):.2e} ({sn}→{en})"
        )
        lbl = f"{nm}: {abs(qv):.2f}"
        bw = max(58, len(lbl) * 6.2 + 12)
        # Lengkungan otomatis jika kedua simpul berada di kolom yang sama namun berjauhan
        if grid[u][0] == grid[v][0] and abs(grid[u][1] - grid[v][1]) > 1:
            cx, cy = (sx + ex) / 2 + (-42 if grid[u][0] == 0 else 42), (sy + ey) / 2
            ds = ((cx - sx) ** 2 + (cy - sy) ** 2) ** 0.5 or 1.0
            de = ((ex - cx) ** 2 + (ey - cy) ** 2) ** 0.5 or 1.0
            x1, y1 = sx + (cx - sx) / ds * 16, sy + (cy - sy) / ds * 16
            x2, y2 = ex - (ex - cx) / de * 21, ey - (ey - cy) / de * 21
            lx, ly = 0.25 * sx + 0.5 * cx + 0.25 * ex, 0.25 * sy + 0.5 * cy + 0.25 * ey
            jalur = (
                f'<path d="M{sx:.1f} {sy:.1f} Q{cx:.1f} {cy:.1f} {ex:.1f} {ey:.1f}" fill="none" stroke="rgba(163,62,67,.35)" stroke-width="5"/>'
                f'<path d="M{x1:.1f} {y1:.1f} Q{cx:.1f} {cy:.1f} {x2:.1f} {y2:.1f}" fill="none" stroke="{col_q}" stroke-width="2.3" class="flow" marker-end="url(#{mk_q})"/>'
            )
        else:
            dist = ((ex - sx) ** 2 + (ey - sy) ** 2) ** 0.5 or 1.0
            x1, y1 = sx + (ex - sx) / dist * 16, sy + (ey - sy) / dist * 16
            x2, y2 = ex - (ex - sx) / dist * 21, ey - (ey - sy) / dist * 21
            lx, ly = (sx + ex) / 2, (sy + ey) / 2
            jalur = (
                f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="rgba(163,62,67,.35)" stroke-width="5" stroke-linecap="round"/>'
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col_q}" stroke-width="2.3" class="flow" marker-end="url(#{mk_q})"/>'
            )
        elems.append(
            f'<g><title>{tip}</title>{jalur}'
            f'<rect x="{lx - bw / 2:.1f}" y="{ly - 9.5:.1f}" width="{bw:.1f}" height="19" rx="5" fill="{C_BG}" stroke="{col_q}" stroke-width="1"/>'
            f'<text x="{lx:.1f}" y="{ly + 3.5:.1f}" text-anchor="middle" fill="{C_CREAM}" font-family="monospace" font-size="9.5" font-weight="600">{esc(lbl)}</text></g>'
        )

    for nm in nodes:
        x, y = coords[nm]
        qe = res["debit_simpul"][nm]
        col = C_GREEN if qe > 0 else ("#FFB4B8" if qe < 0 else C_CREAM)
        ring = "rgba(217,255,210,.22)" if qe > 0 else ("rgba(163,62,67,.38)" if qe < 0 else "rgba(251,242,218,.18)")
        panah = ""
        if abs(qe) > 1e-9:
            vx = sum((coords[b][0] - x) / (((coords[b][0] - x) ** 2 + (coords[b][1] - y) ** 2) ** 0.5 or 1.0) for b in adj[nm])
            vy = sum((coords[b][1] - y) / (((coords[b][0] - x) ** 2 + (coords[b][1] - y) ** 2) ** 0.5 or 1.0) for b in adj[nm])
            vm = (vx ** 2 + vy ** 2) ** 0.5
            ux, uy = (-vx / vm, -vy / vm) if vm > 0.2 else (0.0, -1.0)
            a1, a2, mk = (46.0, 21.0, "arrG") if qe > 0 else (17.0, 46.0, "arrR")
            tx, ty = max(24, min(W - 24, x + ux * 58)), max(14, min(H - 8, y + uy * 56))
            panah = (
                f'<line x1="{x + ux * a1:.1f}" y1="{y + uy * a1:.1f}" x2="{x + ux * a2:.1f}" y2="{y + uy * a2:.1f}" stroke="{col}" stroke-width="2" marker-end="url(#{mk})"/>'
                f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="middle" dominant-baseline="middle" fill="{col}" font-family="monospace" font-size="10.5" font-weight="700">{qe:+g}</text>'
            )
        elems.append(
            f'<g><title>Simpul {esc(nm)} | Q_ext={qe:+g} | Sisa K-I ({mode})={saldo.get(nm, 0.0):.2e}</title>{panah}'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="21" fill="{ring}"/>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="15" fill="{C_BG}" stroke="{col}" stroke-width="2.4"/>'
            f'<text x="{x:.1f}" y="{y + 4:.1f}" text-anchor="middle" fill="{C_CREAM}" font-family="sans-serif" font-size="12" font-weight="800">{esc(nm)}</text></g>'
        )

    return (
        f'<html><head><style>body{{margin:0;background:transparent;font-family:sans-serif;overflow:hidden;}}'
        f'.box{{background:{C_CARD};border:1px solid {C_MAUVE}73;border-radius:10px;padding:6px 8px 4px;}}'
        f'.flow{{stroke-dasharray:6 5;animation:d 1.2s linear infinite;}}@keyframes d{{to{{stroke-dashoffset:-22;}}}}'
        f'.leg{{display:flex;justify-content:center;gap:14px;font-size:10.5px;color:{C_CREAM};opacity:.82;padding:4px 0 2px;flex-wrap:wrap;}}'
        f'.dot{{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:4px;vertical-align:middle;}}</style></head><body>'
        f'<div class="box"><svg viewBox="0 0 {W} {H}" width="100%" height="316" style="display:block;">'
        f'<defs><marker id="arrB" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1.5L10 5L0 8.5z" fill="{C_BLUE}"/></marker>'
        f'<marker id="arrG" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1.5L10 5L0 8.5z" fill="{C_GREEN}"/></marker>'
        f'<marker id="arrR" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto"><path d="M0 1.5L10 5L0 8.5z" fill="#FFB4B8"/></marker></defs>'
        f'{"".join(elems)}</svg><div class="leg">'
        f'<span><span class="dot" style="background:{C_GREEN};"></span>Sumber (+Q)</span>'
        f'<span><span class="dot" style="background:#FFB4B8;"></span>Keluar (-Q)</span>'
        f'<span><span class="dot" style="background:{C_CREAM};"></span>Transisi (0)</span>'
        f'<span><span class="dot" style="background:{col_q};border-radius:1px;width:12px;height:3px;"></span>Arah Aliran {lbl_q}</span></div></div></body></html>'
    )


def buat_grafik(res, view="Iterasi HC", metode="B"):
    """Membentuk grafik interaktif Plotly (Iterasi HC, Iterasi NR, atau HC vs NR)."""
    fig = go.Figure()
    if view == "HC vs NR":
        lx = [f"Pipa {p}" for p in res["daftar_urutan_pipa"]]
        fig.add_trace(go.Bar(x=lx, y=[res["Q_hc"][p] for p in res["daftar_urutan_pipa"]], name="Q<sub>HC</sub> (Hardy Cross)", marker_color=C_BLUE))
        fig.add_trace(go.Bar(x=lx, y=[res["Q_nr"][p] for p in res["daftar_urutan_pipa"]], name="Q<sub>NR</sub> (Newton-Raphson)", marker_color=C_GREEN))
        judul, x_lbl = f"Perbandingan Debit Akhir: HC vs NR (Tol {res['toleransi']})", "Pipa"
        fig.update_layout(barmode="group")
    else:
        is_hc = view == "Iterasi HC"
        it, dq = (res["catatan_iterasi"], res["catatan_Q"]) if is_hc else (res["catatan_iterasi_nr"], res["catatan_Q_nr"])
        for i, (nm, vals) in enumerate(dq.items()):
            c = PALET[i % len(PALET)]
            fig.add_trace(go.Scatter(
                x=it, y=vals, mode="lines+markers", name=f"Q<sub>{nm}</sub>",
                line=dict(color=c, width=2.2, dash="solid" if i % 2 == 0 else "dash"),
                marker=dict(color=c, size=7, symbol="circle" if i % 2 == 0 else "square"),
            ))
        judul = f"Grafik Perubahan Debit — {'Hardy Cross' if is_hc else 'Newton-Raphson'} (Metode {metode} | Tol {res['toleransi']})"
        x_lbl = "Iterasi ke-"

    fig.update_layout(
        title=judul, xaxis_title=x_lbl, yaxis_title="Debit (<i>Q</i>)",
        paper_bgcolor=C_CARD, plot_bgcolor=C_CARD, font=dict(color=C_CREAM),
        xaxis=dict(gridcolor="rgba(163,62,67,.3)", fixedrange=True),
        yaxis=dict(gridcolor="rgba(163,62,67,.3)", fixedrange=True),
        dragmode=False, hovermode="x unified",
        hoverlabel=dict(bgcolor=C_HEAD, bordercolor=C_MAUVE, font=dict(color=C_CREAM, family="monospace")),
        legend=dict(bgcolor=C_BG, bordercolor=C_MAUVE, borderwidth=1),
        margin=dict(l=46, r=18, t=42, b=42), height=326,
    )
    return fig


# ==============================================================================
# 4. ANTARMUKA UTAMA STREAMLIT
# ==============================================================================
st.markdown(STYLE_CSS, unsafe_allow_html=True)

for k, v in {
    "nodes": [dict(x) for x in DEFAULT_SIMPUL],
    "pipes": [{"name": p["name"], "k": p["k"], "loops": list(p["loops"])} for p in DEFAULT_PIPA],
    "loop_count": 2, "form_ver": 0, "up_ver": 0, "last_sig": {},
    "metode": "B", "tol": 0.001, "n_exp": 2.0, "max_iter": 100,
    "hasil": None, "snapshot": None,
}.items():
    st.session_state.setdefault(k, v)


def snap():
    return (
        [(n["name"], round(float(n["q"]), 8)) for n in st.session_state.nodes],
        [(p["name"], round(float(p["k"]), 8), tuple(p["loops"])) for p in st.session_state.pipes],
        st.session_state.loop_count, float(st.session_state.tol),
        float(st.session_state.n_exp), int(st.session_state.max_iter),
    )


def hitung():
    st.session_state.hasil = jalankan_analisis_asli(
        st.session_state.nodes, st.session_state.pipes, st.session_state.loop_count,
        st.session_state.tol, st.session_state.n_exp, st.session_state.max_iter,
    )
    st.session_state.snapshot = snap()


def segarkan():
    st.session_state.form_ver += 1


st.title("💧 HydroFlow Studio")
st.caption("Analisis Jaringan Pipa Tertutup — Metode **Hardy Cross** & **Newton-Raphson**")

# --- Baris 1: Import File & Metode Ketelitian ---
c_imp, c_par = st.columns([7, 5])
with c_imp, st.container(border=True):
    h1, b_xl, b_tx, b_rs = st.columns([4, 2, 2, 2])
    h1.subheader("Import Data File")
    b_xl.download_button("Template .XLSX", template_excel(), "Template_Pipa_Simpul.xlsx", use_container_width=True)
    b_tx.download_button("Template .TXT", template_txt(), "Template_Pipa_Simpul.txt", use_container_width=True)
    if b_rs.button("🔄 Data Contoh", use_container_width=True):
        st.session_state.nodes = [dict(x) for x in DEFAULT_SIMPUL]
        st.session_state.pipes = [{"name": p["name"], "k": p["k"], "loops": list(p["loops"])} for p in DEFAULT_PIPA]
        st.session_state.loop_count, st.session_state.last_sig, st.session_state.up_ver = 2, {}, st.session_state.up_ver + 1
        segarkan()
        st.rerun()

    uv, berubah = st.session_state.up_ver, False
    u1, u2, u3 = st.columns(3)
    try:
        for kunci, fobj in (
            ("xl", u1.file_uploader("Upload Excel (.xlsx)", type=["xlsx", "xls"], key=f"xl_{uv}")),
            ("p", u2.file_uploader("Upload PIPA (.txt)", type=["txt"], key=f"pp_{uv}")),
            ("s", u3.file_uploader("Upload SIMPUL (.txt)", type=["txt"], key=f"sp_{uv}")),
        ):
            if not fobj or st.session_state.last_sig.get(kunci) == (fobj.name, len(fobj.getvalue())):
                continue
            raw = fobj.getvalue()
            st.session_state.pipes, st.session_state.loop_count, st.session_state.nodes = proses_upload(
                kunci, raw, st.session_state.nodes, st.session_state.pipes, st.session_state.loop_count
            )
            st.session_state.last_sig[kunci], berubah = (fobj.name, len(raw)), True
    except Exception as e:
        st.error(f"Gagal membaca file: {e}")
    if berubah:
        segarkan()
        st.rerun()

with c_par, st.container(border=True):
    st.subheader("Pilih Metode Ketelitian")
    cb = st.columns(4)
    for i, (kode, lbl, val, ket) in enumerate([("A", "Metode A", 0.01, "0.01"), ("B", "Metode B", 0.001, "0.001"), ("C", "Metode C", 1e-5, "1e-5"), ("Custom", "Custom", None, "Bebas")]):
        if cb[i].button(lbl, key=f"mb_{kode}", type="primary" if st.session_state.metode == kode else "secondary", use_container_width=True):
            st.session_state.metode = kode
            if val is not None:
                st.session_state.tol = val
            segarkan()
            st.rerun()
        cb[i].markdown(f'<div class="hf-cap">{ket}</div>', unsafe_allow_html=True)
    ver, (p1, p2, p3) = st.session_state.form_ver, st.columns(3)
    st.session_state.tol = p1.number_input(r"Toleransi ($\varepsilon$)", min_value=1e-10, value=float(st.session_state.tol), format="%.6g", key=f"tol_{ver}")
    st.session_state.n_exp = p2.number_input(r"Eksponen ($n$)", min_value=1.0, max_value=3.0, value=float(st.session_state.n_exp), step=0.05, key=f"n_{ver}")
    st.session_state.max_iter = int(p3.number_input("Maks Iterasi", min_value=1, max_value=5000, value=int(st.session_state.max_iter), step=10, key=f"mi_{ver}"))

# --- Baris 2: Editor Simpul & Pipa ---
ver = st.session_state.form_ver
cn, cp = st.columns([4, 8])
with cn, st.container(border=True):
    nh, nb = st.columns([3, 1.5])
    nh.subheader("🟡 Data Simpul")
    if nb.button("➕ Simpul", use_container_width=True):
        ada = {x["name"] for x in st.session_state.nodes}
        calon = chr(65 + len(ada) % 26)
        st.session_state.nodes.append({"name": calon if calon not in ada else f"N{len(ada) + 1}", "q": 0.0})
        segarkan()
        st.rerun()
    for col, txt in zip(st.columns([1.4, 2.3, 0.7]), ("**SIMPUL**", "**DEBIT (+MASUK/-KELUAR)**", "**AKSI**")):
        col.caption(txt)
    del_n = None
    for i, node in enumerate(st.session_state.nodes):
        r = st.columns([1.4, 2.3, 0.7])
        node["name"] = r[0].text_input(f"s{i}", value=node["name"], key=f"sn_{ver}_{i}", label_visibility="collapsed").strip().upper()
        node["q"] = r[1].number_input(f"q{i}", value=float(node["q"]), step=5.0, format="%.2f", key=f"sq_{ver}_{i}", label_visibility="collapsed")
        if r[2].button("🗑️", key=f"dn_{ver}_{i}"):
            del_n = i
    if del_n is not None and len(st.session_state.nodes) > 2:
        st.session_state.nodes.pop(del_n)
        segarkan()
        st.rerun()
    tot_q = sum(float(x["q"]) for x in st.session_state.nodes)
    st.markdown(f'<div class="{"hf-ok" if abs(tot_q) <= 1e-6 else "hf-bad"}" style="display:flex;justify-content:space-between;padding:8px 12px;border-radius:8px;margin-top:8px;"><span>Total Debit Luar (&sum;<i>Q</i><sub>ext</sub>):</span><b>{tot_q:.4f}</b></div>', unsafe_allow_html=True)

with cp, st.container(border=True):
    ph, b_pl, b_ml, b_pp = st.columns([4.5, 1.3, 1.3, 1.3])
    ph.subheader("🔵 Data Pipa & Arah Loop")
    ph.caption("1 = Searah jarum jam • -1 = Berlawanan • 0 = Tidak masuk loop")
    if b_pl.button("➕ Loop", use_container_width=True):
        st.session_state.loop_count += 1
        for p in st.session_state.pipes:
            p["loops"].append(0)
        segarkan()
        st.rerun()
    if b_ml.button("➖ Loop", use_container_width=True) and st.session_state.loop_count > 1:
        st.session_state.loop_count -= 1
        for p in st.session_state.pipes:
            p["loops"].pop()
        segarkan()
        st.rerun()
    if b_pp.button("➕ Pipa", use_container_width=True):
        st.session_state.pipes.append({"name": f"{st.session_state.nodes[0]['name']}{st.session_state.nodes[-1]['name']}", "k": 1.0, "loops": [0] * st.session_state.loop_count})
        segarkan()
        st.rerun()
    lc = st.session_state.loop_count
    lebar = [1.4, 1.6] + [1.05] * lc + [0.65]
    for col, txt in zip(st.columns(lebar), ["**PIPA**", "**K (RESISTANSI)**", *[f"**LOOP {j + 1}**" for j in range(lc)], "**AKSI**"]):
        col.caption(txt)
    del_p, opsi = None, [1, 0, -1]
    for i, pipe in enumerate(st.session_state.pipes):
        pipe["loops"].extend([0] * max(0, lc - len(pipe["loops"])))
        r = st.columns(lebar)
        pipe["name"] = r[0].text_input(f"p{i}", value=pipe["name"], key=f"pn_{ver}_{i}", label_visibility="collapsed").strip().upper()
        pipe["k"] = r[1].number_input(f"k{i}", value=max(float(pipe["k"]), 1e-4), min_value=1e-4, step=0.5, format="%.2f", key=f"pk_{ver}_{i}", label_visibility="collapsed")
        for j in range(lc):
            pipe["loops"][j] = r[2 + j].selectbox(f"l{i}_{j}", opsi, index=opsi.index(pipe["loops"][j] if pipe["loops"][j] in opsi else 0), key=f"pl_{ver}_{i}_{j}", label_visibility="collapsed")
        if r[-1].button("🗑️", key=f"dp_{ver}_{i}"):
            del_p = i
    if del_p is not None and len(st.session_state.pipes) > 1:
        st.session_state.pipes.pop(del_p)
        segarkan()
        st.rerun()
    st.caption(f"Ringkasan: **{len(st.session_state.pipes)} Pipa • {len(st.session_state.nodes)} Simpul • {lc} Loop**")

# --- Tombol Hitung & Kartu KPI ---
if st.session_state.hasil is None or "uji_nr_valid" not in st.session_state.hasil:
    hitung()
if st.session_state.snapshot != snap():
    st.warning("Data input atau parameter berubah. Klik tombol **Hitung Analisis** di bawah untuk memperbarui hasil.")
if st.button("▶️ Hitung Analisis Hardy Cross & Newton-Raphson", type="primary", use_container_width=True):
    hitung()
    st.rerun()

res = st.session_state.hasil
k1, k2, k3, k4 = st.columns(4)
with k1, st.container(border=True):
    kpi("Iterasi Hardy Cross", f"{res['iterasi_hc']} iterasi", f"Residual maks: {max((abs(x) for x in res['res_hc']), default=0.0):.2e}", "hf-sub-blue")
with k2, st.container(border=True):
    kpi("Iterasi Newton-Raphson", f"{res['iterasi_nr']} iterasi", f"Residual maks: {max((abs(x) for x in res['res_nr']), default=0.0):.2e}", "hf-sub-green")
with k3, st.container(border=True):
    kpi("Selisih Maks |<i>Q</i><sub>HC</sub> - <i>Q</i><sub>NR</sub>|", f"{res['max_selisih']:.2e}", f"Batas &varepsilon; = {res['toleransi']} | K-I: {max(res['max_err_hc'], res['max_err_nr']):.1e}", "hf-sub-cream")
with k4, st.container(border=True):
    if res["semua_cocok"]:
        kpi("Validasi & Kecocokan", "✓ COCOK & VALID", f"K-I, &Delta;<i>Q</i><sub>NR</sub> ({res['max_koreksi_NR']:.1e}) &amp; HC-NR OK", "hf-sub-green", True, C_GREEN)
    else:
        gagal = [t for cek, t in (
            (not res["kirchhoff_i_valid"], "&sum;<i>Q</i><sub>ext</sub> &ne; 0" if abs(res["total_net_simpul"]) > 1e-5 else "K-I gagal (cek pipa)"),
            (not res["uji_nr_valid"], f"&Delta;<i>Q</i><sub>NR</sub> ({res['max_koreksi_NR']:.1e}) &gt; &varepsilon;"),
            (not res["selisih_valid"], f"|HC-NR| ({res['max_selisih']:.1e}) &gt; &varepsilon;"),
        ) if cek]
        if gagal and max(res["iterasi_hc"], res["iterasi_nr"]) >= res["max_iterasi"]:
            gagal.append("naikkan Maks Iterasi")
        kpi("Validasi & Kecocokan", "✗ BELUM COCOK", " | ".join(gagal) or "Cek data &amp; loop", "hf-sub-bad", True, "#FFB4B8")

with st.expander("ℹ️ Rumus Perhitungan & Arti Status Validasi"):
    st.markdown(r"""
**1. Headloss & Koreksi Hardy Cross:** $h_f = K \cdot Q |Q|^{n-1}, \quad \Delta Q = -\dfrac{\sum (K Q |Q|^{n-1})}{\sum (n K |Q|^{n-1})}$

**2. Newton-Raphson (Matriks Jacobian $m \times m$):** $F_i(Q) = \sum_{\text{pipa}\in\text{loop } i} h_f, \quad J_{ij} = \dfrac{\partial F_i}{\partial Q_{\text{loop } j}}, \quad J \cdot \Delta Q_{\text{loop}} = -F$

**3. Syarat Validasi:**
- **Kirchhoff I:** $\sum Q_{\text{masuk}} - \sum Q_{\text{keluar}} = 0$ di tiap simpul ($\max|\text{error}| \le 10^{-5}$).
- **Uji Koreksi Jacobian NR pada $Q_{\text{HC}}$:** $\Delta Q_{\text{NR}} = -J(Q_{\text{HC}})^{-1} F(Q_{\text{HC}})$, valid bila $\max|\Delta Q_{\text{NR}}| \le \varepsilon$ (satuan debit $Q$, selaras dengan syarat berhenti).
- **Selisih Metode:** $\max|Q_{\text{HC}} - Q_{\text{NR}}| \le \varepsilon$.
""")

# --- Baris 3: Skema Aliran Pipa & Grafik Plotly ---
col_sk, col_gr = st.columns([5, 7])
with col_sk, st.container(border=True):
    sh1, sh2 = st.columns([3.2, 1.8])
    sh1.subheader("Skema Aliran Pipa")
    mode_sk = sh2.radio("Metode Skema", ["HC", "NR"], horizontal=True, label_visibility="collapsed", key="sk_mode")
    st.caption(rf"Arah panah mengikuti debit akhir $Q_{{\text{{{mode_sk}}}}}$ — arahkan kursor untuk detail `Q_HC` & `Q_NR`.")
    render_html(buat_skema_svg(res, mode_sk), height=354)
with col_gr, st.container(border=True):
    mode_gr = st.radio("Mode Grafik", ["Iterasi HC", "Iterasi NR", "HC vs NR"], horizontal=True, label_visibility="collapsed", key="gr_mode")
    st.plotly_chart(buat_grafik(res, mode_gr, st.session_state.metode), use_container_width=True, config=PLOTLY_CONFIG)

# --- Baris 4: Tabel Pembuktian, Residual & Log Iterasi ---
with st.container(border=True):
    th, bx, bt = st.columns([6, 1.5, 1.5])
    th.subheader("Hasil Pembuktian: Hardy Cross vs Newton-Raphson")
    th.markdown(r"Perbandingan $Q_{\text{awal}}$ (Spanning Tree), $Q_{\text{HC}}$, $Q_{\text{NR}}$, dan selisih $|Q_{\text{HC}} - Q_{\text{NR}}|$:")
    bx.download_button("Export .XLSX", export_excel(res), "Hasil_HC_vs_NR.xlsx", use_container_width=True)
    bt.download_button("Export .TXT", export_txt(res, st.session_state.metode), "Laporan_HC_vs_NR.txt", use_container_width=True)
    rows_q = [[
        f"<b>{esc(p)}</b>", f"{res['data_pipa'][p]['K']:.2f}", f"{res['Q_awal'][p]:.4f}",
        f'<b style="color:{C_BLUE}">{res["Q_hc"][p]:.6f}</b>',
        f'<b style="color:{C_GREEN}">{res["Q_nr"][p]:.6f}</b>',
        f"{abs(res['Q_hc'][p] - res['Q_nr'][p]):.2e}",
        f"{pecah_ujung(p)[0]} &rarr; {pecah_ujung(p)[1]}" if res["Q_hc"][p] >= 0 else f"{pecah_ujung(p)[1]} &rarr; {pecah_ujung(p)[0]}",
    ] for p in res["daftar_urutan_pipa"]]
    st.markdown(tabel_html(["Pipa", "<i>K</i>", "<i>Q</i><sub>awal</sub>", "<i>Q</i><sub>HC</sub>", "<i>Q</i><sub>NR</sub>", "|<i>Q</i><sub>HC</sub> - <i>Q</i><sub>NR</sub>|", "Arah Aliran"], rows_q, ["left", "right", "right", "right", "right", "right", "center"]), unsafe_allow_html=True)

c_bk, c_lg = st.columns([5, 7])
with c_bk, st.container(border=True):
    st.subheader("Residual Loop & Uji Jacobian NR")
    st.markdown(r"Evaluasi $\sum h_f$ tiap loop (HC & NR) serta uji 1 langkah $\Delta Q_{\text{NR}} = -J^{-1} F(Q_{\text{HC}})$:")
    rows_b = [[f"<b>Loop {i + 1}</b>", f'<span style="color:{C_BLUE}">{res["res_hc"][i]:.8f}</span>', f'<span style="color:{C_GREEN}">{res["res_nr"][i]:.8f}</span>', f'{res["dQ_nr_bukti"][i]:.8f}'] for i in range(len(res["res_hc"]))]
    st.markdown(tabel_html(["Loop", "Res HC (&sum;<i>h</i><sub><i>f</i></sub>)", "Res NR (&sum;<i>h</i><sub><i>f</i></sub>)", "Uji &Delta;<i>Q</i><sub>NR</sub>"], rows_b, ["left", "right", "right", "right"]), unsafe_allow_html=True)
with c_lg, st.container(border=True):
    lh1, lh2 = st.columns([2.6, 2.4])
    lh1.subheader("Log Nilai Debit per Iterasi")
    is_lhc = lh2.radio("Metode Log", ["Hardy Cross", "Newton-Raphson"], horizontal=True, label_visibility="collapsed", key="lg_mode") == "Hardy Cross"
    it_list, q_raw = (res["catatan_iterasi"], res["catatan_Q_raw"]) if is_lhc else (res["catatan_iterasi_nr"], res["catatan_Q_nr_raw"])
    st.markdown(r"Nilai debit $Q$ searah definisi pipa (grafik di atas memakai arah patokan loop).")
    rows_l = [[f"<b>{it}</b>"] + [f"{q_raw[p][idx]:.4f}" for p in res["daftar_urutan_pipa"]] for idx, it in enumerate(it_list)]
    st.markdown('<div style="max-height:220px;overflow:auto;">' + tabel_html(["Iter"] + [f"<i>Q</i><sub>{esc(p)}</sub>" for p in res["daftar_urutan_pipa"]], rows_l, ["left"] + ["right"] * len(res["daftar_urutan_pipa"])) + "</div>", unsafe_allow_html=True)
