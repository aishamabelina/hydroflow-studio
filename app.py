import html
import io
import math
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

# ==============================================================================
# KONFIGURASI HALAMAN & DATA DEFAULT (warna diatur di .streamlit/config.toml)
# ==============================================================================
st.set_page_config(page_title="HydroFlow Studio", page_icon="💧", layout="wide")

C_BG, C_CARD, C_MAUVE = "#450C21", "#2E0715", "#A33E43"
C_BLUE, C_GREEN, C_CREAM = "#75C3D1", "#D9FFD2", "#FBF2DA"
WARNA_GARIS = [C_BLUE, C_GREEN, C_CREAM, "#E8999E", C_MAUVE, "#56A8B8", "#B8E6B0"]
PLOTLY_CONFIG = {
    "displaylogo": False,
    "displayModeBar": "hover",
    "modeBarButtons": [["toImage"]],
    "toImageButtonOptions": {
        "format": "png",
        "filename": "grafik_debit_hydroflow",
        "scale": 2,
    },
}

DEFAULT_SIMPUL = [
    {"name": "A", "q": 100.0},
    {"name": "B", "q": -20.0},
    {"name": "C", "q": -30.0},
    {"name": "D", "q": -50.0},
]
DEFAULT_PIPA = [
    {"name": "AB", "k": 2.0, "loops": [1, 0]},
    {"name": "BC", "k": 1.0, "loops": [1, -1]},
    {"name": "AC", "k": 4.0, "loops": [-1, 0]},
    {"name": "BD", "k": 5.0, "loops": [0, 1]},
    {"name": "CD", "k": 1.0, "loops": [0, -1]},
]


# ==============================================================================
# ★ BAGIAN INTI — CODINGAN ASLI HARDY CROSS & NEWTON-RAPHSON
#   (Langsung dari hardy_cross_new_(1) (1).py: sel 1–3 iterasi NR + sel 4 uji J)
# ==============================================================================
def pecah_ujung(nama):
    if "-" in nama:
        bagian = nama.split("-", 1)
        return bagian[0].strip(), bagian[1].strip()
    return (nama[0], nama[1]) if len(nama) >= 2 else (nama, nama)


def jalankan_analisis_asli(list_simpul, list_pipa, jumlah_loop, toleransi, n=2.0, max_iterasi=100):
    # --- 2. Susun debit_simpul, data_pipa, dan struktur_jaringan ---
    debit_simpul = {s["name"]: float(s["q"]) for s in list_simpul if s["name"]}
    loop_kolom = [{} for _ in range(jumlah_loop)]
    data_pipa = {}
    daftar_urutan_pipa = []

    for p in list_pipa:
        nama = p["name"].strip().upper()
        if not nama:
            continue
        K = max(float(p["k"]), 1e-9)
        data_pipa[nama] = {"Q": 0.0, "K": K}
        daftar_urutan_pipa.append(nama)

        for idx_loop in range(jumlah_loop):
            arah = int(p["loops"][idx_loop]) if idx_loop < len(p["loops"]) else 0
            if arah != 0:
                loop_kolom[idx_loop][nama] = arah

    struktur_jaringan = [loop for loop in loop_kolom if len(loop) > 0]
    m_loop = len(struktur_jaringan)

    for nama in daftar_urutan_pipa:
        u, v = pecah_ujung(nama)
        debit_simpul.setdefault(u, 0.0)
        debit_simpul.setdefault(v, 0.0)

    total_net_simpul = sum(debit_simpul.values())

    # --- 3. Tentukan Q awal otomatis dari file PIPA & SIMPUL (Spanning Tree) ---
    adj = {s: [] for s in debit_simpul}
    for nama in daftar_urutan_pipa:
        u, v = pecah_ujung(nama)
        if u != v:
            adj[u].append((v, nama, 1.0))
            adj[v].append((u, nama, -1.0))

    dikunjungi, pipa_pohon = set(), set()

    def bangun_pohon_jaringan(node):
        dikunjungi.add(node)
        for tetangga, nama_p, _ in adj[node]:
            if tetangga not in dikunjungi:
                pipa_pohon.add(nama_p)
                bangun_pohon_jaringan(tetangga)

    dikunjungi_debit = set()

    def hitung_Q_otomatis(node):
        dikunjungi_debit.add(node)
        kebutuhan_node = -debit_simpul[node]
        for tetangga, nama_p, tanda in adj[node]:
            if tetangga not in dikunjungi_debit and nama_p in pipa_pohon:
                aliran_anak = hitung_Q_otomatis(tetangga)
                data_pipa[nama_p]["Q"] = aliran_anak * tanda
                kebutuhan_node += aliran_anak
        return kebutuhan_node

    if debit_simpul:
        simpul_start = max(debit_simpul.keys(), key=lambda s: debit_simpul[s])
        bangun_pohon_jaringan(simpul_start)
        hitung_Q_otomatis(simpul_start)
        for s in debit_simpul:
            if s not in dikunjungi:
                bangun_pohon_jaringan(s)
                hitung_Q_otomatis(s)

    for nama in daftar_urutan_pipa:
        if nama not in pipa_pohon:
            data_pipa[nama]["Q"] = 0.0

    Q_awal = {nama: data_pipa[nama]["Q"] for nama in daftar_urutan_pipa}

    def arah_patokan(nama):
        for loop in struktur_jaringan:
            if nama in loop:
                return loop[nama]
        return 1

    # --- 4. Jalankan Metode Hardy Cross ---
    Q_hc = {nama: Q_awal[nama] for nama in daftar_urutan_pipa}
    catatan_iterasi = [0]
    catatan_Q = {nama: [Q_hc[nama] * arah_patokan(nama)] for nama in daftar_urutan_pipa}
    catatan_Q_raw = {nama: [Q_hc[nama]] for nama in daftar_urutan_pipa}

    iterasi_hc = 0
    if m_loop > 0:
        while True:
            iterasi_hc += 1
            belum_akurat = 0

            for rute_loop in struktur_jaringan:
                sum_h = 0.0
                sum_d = 0.0

                for nama_pipa, arah in rute_loop.items():
                    Q_loop = Q_hc[nama_pipa] * arah
                    K = data_pipa[nama_pipa]["K"]
                    sum_h += K * Q_loop * (abs(Q_loop) ** (n - 1))
                    sum_d += n * K * (abs(Q_loop) ** (n - 1))

                if sum_d == 0:
                    continue

                delta_Q = -sum_h / sum_d
                if abs(delta_Q) > toleransi:
                    belum_akurat += 1

                for nama_pipa, arah in rute_loop.items():
                    Q_hc[nama_pipa] += delta_Q * arah

            catatan_iterasi.append(iterasi_hc)
            for nama in daftar_urutan_pipa:
                catatan_Q[nama].append(Q_hc[nama] * arah_patokan(nama))
                catatan_Q_raw[nama].append(Q_hc[nama])

            if belum_akurat == 0 or iterasi_hc >= max_iterasi:
                break

    # --- 5. Jalankan Metode Newton-Raphson (Iterasi Penuh — Sel 1–3) ---
    Q_nr = {nama: Q_awal[nama] for nama in daftar_urutan_pipa}
    catatan_iterasi_nr = [0]
    catatan_Q_nr = {nama: [Q_nr[nama] * arah_patokan(nama)] for nama in daftar_urutan_pipa}
    catatan_Q_nr_raw = {nama: [Q_nr[nama]] for nama in daftar_urutan_pipa}

    iterasi_nr = 0
    if m_loop > 0:
        while True:
            iterasi_nr += 1
            F = np.zeros(m_loop, dtype=float)
            J = np.zeros((m_loop, m_loop), dtype=float)

            for i, loop_i in enumerate(struktur_jaringan):
                for nama_pipa, arah_i in loop_i.items():
                    Q_p = Q_nr[nama_pipa]
                    K_p = data_pipa[nama_pipa]["K"]

                    Q_loop_i = Q_p * arah_i
                    F[i] += K_p * Q_loop_i * (abs(Q_loop_i) ** (n - 1))

                    dhf_dQp = arah_i * n * K_p * (abs(Q_p) ** (n - 1))
                    for j, loop_j in enumerate(struktur_jaringan):
                        if nama_pipa in loop_j:
                            J[i, j] += dhf_dQp * loop_j[nama_pipa]

            try:
                delta_Q_loop = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                delta_Q_loop, _, _, _ = np.linalg.lstsq(J, -F, rcond=None)

            perubahan_pipa = {nama: 0.0 for nama in daftar_urutan_pipa}
            for idx_l, loop_l in enumerate(struktur_jaringan):
                for nama_pipa, arah_l in loop_l.items():
                    perubahan_pipa[nama_pipa] += arah_l * delta_Q_loop[idx_l]

            for nama_pipa, dQ in perubahan_pipa.items():
                Q_nr[nama_pipa] += dQ

            catatan_iterasi_nr.append(iterasi_nr)
            for nama in daftar_urutan_pipa:
                catatan_Q_nr[nama].append(Q_nr[nama] * arah_patokan(nama))
                catatan_Q_nr_raw[nama].append(Q_nr[nama])

            max_koreksi = max(
                float(np.max(np.abs(delta_Q_loop))),
                max((abs(v) for v in perubahan_pipa.values()), default=0.0),
            )
            if max_koreksi <= toleransi or iterasi_nr >= max_iterasi:
                break

    # --- 6. Residual Loop (HC & NR), Uji 1-Langkah Jacobian & Kontinuitas K-I ---
    def hitung_residual_loop(Q_dict):
        res = []
        for loop in struktur_jaringan:
            s_h = 0.0
            for nama_p, arah in loop.items():
                q_l = Q_dict[nama_p] * arah
                k_p = data_pipa[nama_p]["K"]
                s_h += k_p * q_l * (abs(q_l) ** (n - 1))
            res.append(s_h)
        return res

    res_hc = hitung_residual_loop(Q_hc)
    res_nr = hitung_residual_loop(Q_nr)

    # Uji ekuivalensi 1 langkah Jacobian pada titik Q_hc (Sel 4)
    F_bukti = np.array(res_hc, dtype=float)
    J_bukti = np.zeros((m_loop, m_loop), dtype=float)
    for i, loop_i in enumerate(struktur_jaringan):
        for nama_pipa, arah_i in loop_i.items():
            dhf_dQp = arah_i * n * data_pipa[nama_pipa]["K"] * (abs(Q_hc[nama_pipa]) ** (n - 1))
            for j, loop_j in enumerate(struktur_jaringan):
                if nama_pipa in loop_j:
                    J_bukti[i, j] += dhf_dQp * loop_j[nama_pipa]

    if m_loop > 0:
        try:
            dQ_nr_bukti = np.linalg.solve(J_bukti, -F_bukti)
        except np.linalg.LinAlgError:
            dQ_nr_bukti, _, _, _ = np.linalg.lstsq(J_bukti, -F_bukti, rcond=None)
        max_koreksi_NR = float(np.max(np.abs(dQ_nr_bukti)))
    else:
        dQ_nr_bukti = np.zeros(0, dtype=float)
        max_koreksi_NR = 0.0

    def hitung_saldo_simpul(Q_dict):
        saldo = {s: debit_simpul[s] for s in debit_simpul}
        for nama in daftar_urutan_pipa:
            u, v = pecah_ujung(nama)
            saldo[u] -= Q_dict[nama]
            saldo[v] += Q_dict[nama]
        return saldo

    saldo_hc = hitung_saldo_simpul(Q_hc)
    saldo_nr = hitung_saldo_simpul(Q_nr)
    max_err_hc = max((abs(v) for v in saldo_hc.values()), default=0.0)
    max_err_nr = max((abs(v) for v in saldo_nr.values()), default=0.0)
    max_selisih = max((abs(Q_hc[p] - Q_nr[p]) for p in daftar_urutan_pipa), default=0.0)

    # Opsi A (selaras sel 4 Colab): validasi memakai satuan debit Q yang konsisten
    kirchhoff_i_valid = (max_err_hc <= 1e-5) and (max_err_nr <= 1e-5)
    uji_nr_valid = max_koreksi_NR <= toleransi
    selisih_valid = max_selisih <= toleransi
    semua_cocok = kirchhoff_i_valid and uji_nr_valid and selisih_valid

    return {
        "daftar_urutan_pipa": daftar_urutan_pipa,
        "data_pipa": data_pipa,
        "debit_simpul": debit_simpul,
        "total_net_simpul": total_net_simpul,
        "Q_awal": Q_awal,
        "Q_hc": Q_hc,
        "Q_nr": Q_nr,
        "iterasi_hc": iterasi_hc,
        "iterasi_nr": iterasi_nr,
        "catatan_iterasi": catatan_iterasi,
        "catatan_iterasi_nr": catatan_iterasi_nr,
        "catatan_Q": catatan_Q,
        "catatan_Q_nr": catatan_Q_nr,
        "catatan_Q_raw": catatan_Q_raw,
        "catatan_Q_nr_raw": catatan_Q_nr_raw,
        "res_hc": res_hc,
        "res_nr": res_nr,
        "F_bukti": F_bukti,
        "dQ_nr_bukti": dQ_nr_bukti,
        "saldo_hc": saldo_hc,
        "saldo_nr": saldo_nr,
        "max_err_hc": max_err_hc,
        "max_err_nr": max_err_nr,
        "max_selisih": max_selisih,
        "max_koreksi_NR": max_koreksi_NR,
        "kirchhoff_i_valid": kirchhoff_i_valid,
        "uji_nr_valid": uji_nr_valid,
        "selisih_valid": selisih_valid,
        "semua_cocok": semua_cocok,
        "toleransi": toleransi,
        "max_iterasi": max_iterasi,
        "n": n,
    }


# ==============================================================================
# BANTUAN RINGKAS: BACA FILE, EXPORT, TABEL HTML, SKEMA SVG & GRAFIK INTERAKTIF
# ==============================================================================
def _baca_pipa(lines):
    pipa, max_l = [], 0
    for raw in lines:
        s = str(raw).strip()
        if not s or s.upper() == "[PIPA]" or s.upper().startswith("PIPA"):
            continue
        tok = [t for t in re.split(r"[\t,;]+|\s+", s) if t]
        if len(tok) < 3:
            continue
        k_val = float(tok[1].replace(",", "."))
        loops = [1 if int(float(x)) > 0 else (-1 if int(float(x)) < 0 else 0) for x in tok[2:]]
        max_l = max(max_l, len(loops))
        pipa.append({"name": tok[0].upper(), "k": max(k_val, 0.0001), "loops": loops})
    if not pipa:
        raise ValueError("Data pipa kosong atau tidak ditemukan.")
    for p in pipa:
        p["loops"].extend([0] * (max_l - len(p["loops"])))
    return pipa, max(1, max_l)


def _baca_simpul(lines):
    simpul = []
    for raw in lines:
        s = str(raw).strip()
        if not s or s.upper() == "[SIMPUL]" or s.upper().startswith("SIMPUL"):
            continue
        tok = [t for t in re.split(r"[\t,;]+|\s+", s) if t]
        if len(tok) >= 2:
            simpul.append({"name": tok[0].upper(), "q": float(tok[1].replace(",", "."))})
    if not simpul:
        raise ValueError("Data simpul kosong atau tidak ditemukan.")
    return simpul


def _parse_txt_gabungan(text):
    bagian, lp, ls = "", [], []
    for raw in text.splitlines():
        s = raw.strip()
        if s.upper() == "[PIPA]":
            bagian = "PIPA"
        elif s.upper() == "[SIMPUL]":
            bagian = "SIMPUL"
        elif s and bagian == "PIPA":
            lp.append(s)
        elif s and bagian == "SIMPUL":
            ls.append(s)
    return _baca_pipa(lp), _baca_simpul(ls)


def _lengkapi_simpul():
    ada = {n["name"] for n in st.session_state.nodes}
    for p in st.session_state.pipes:
        for s in pecah_ujung(p["name"]):
            if s and s not in ada:
                st.session_state.nodes.append({"name": s, "q": 0.0})
                ada.add(s)


def _tabel_html(headers, rows, aligns=None):
    aligns = aligns or ["left"] * len(headers)
    th = "".join(f'<th style="text-align:{aligns[i]}">{h}</th>' for i, h in enumerate(headers))
    trs = "".join("<tr>" + "".join(f'<td style="text-align:{aligns[i]}">{c}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="hf-wrap"><table class="hf-tbl"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>'


def _kpi(label_html, val, sub_html, cls_sub="hf-sub-blue", status=False, color=C_CREAM):
    cls = "hf-kpi-st" if status else "hf-kpi-val"
    st.markdown(
        f'<div class="hf-kpi-lbl">{label_html}</div>'
        f'<div class="{cls}" style="color:{color};">{html.escape(val)}</div>'
        f'<span class="hf-pill {cls_sub}">{sub_html}</span>',
        unsafe_allow_html=True,
    )


def _skema_svg(res, mode="HC"):
    nodes = list(res["debit_simpul"].keys())
    if not nodes:
        return '<div style="color:#FBF2DA;text-align:center;padding:40px;">Tidak ada data simpul.</div>'

    is_hc = mode == "HC"
    q_map = res["Q_hc"] if is_hc else res["Q_nr"]
    saldo_map = res["saldo_hc"] if is_hc else res["saldo_nr"]
    warna_aliran = C_BLUE if is_hc else C_GREEN
    id_panah = "arrB" if is_hc else "arrG"
    lbl_q = "Q<sub>HC</sub>" if is_hc else "Q<sub>NR</sub>"

    adj = {s: set() for s in nodes}
    for nama in res["daftar_urutan_pipa"]:
        u, v = pecah_ujung(nama)
        if u != v and u in adj and v in adj:
            adj[u].add(v)
            adj[v].add(u)

    # Susun posisi simpul otomatis per lapisan BFS (sumber terbesar di kiri -> keluar ke kanan)
    sumber = max(nodes, key=lambda s: res["debit_simpul"][s])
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

    max_lvl = max(lvl.values())
    cols = [[] for _ in range(max_lvl + 1)]
    for n in nodes:
        cols[lvl[n]].append(n)

    W, H, px, py = 540, 316, 86, 58
    coords, pos_grid, y_norm = {}, {}, {}
    for ci, col in enumerate(cols):
        if ci == 0:
            col.sort()
        else:
            col.sort(key=lambda n: (
                sum(y_norm[nb] for nb in adj[n] if nb in y_norm)
                / max(1, sum(1 for nb in adj[n] if nb in y_norm)),
                n,
            ))
        x = (W / 2) if max_lvl == 0 else (px + (ci / max_lvl) * (W - 2 * px))
        for ri, n in enumerate(col):
            yn = 0.5 if len(col) == 1 else (ri / (len(col) - 1))
            y_norm[n] = yn
            coords[n] = (x, py + yn * (H - 2 * py))
            pos_grid[n] = (ci, ri)

    elems = []
    for nama in res["daftar_urutan_pipa"]:
        u, v = pecah_ujung(nama)
        if u == v or u not in coords or v not in coords:
            continue
        q_val = q_map[nama]
        s_node, e_node = (u, v) if q_val >= 0 else (v, u)
        sx, sy = coords[s_node]
        ex, ey = coords[e_node]
        dx, dy = ex - sx, ey - sy
        dist = math.hypot(dx, dy) or 1.0
        pad = 21.0
        diff = abs(res["Q_hc"][nama] - res["Q_nr"][nama])
        tip = (
            f"Pipa {html.escape(nama)} | K = {res['data_pipa'][nama]['K']:.2f} | "
            f"Q_awal = {res['Q_awal'][nama]:.4f} | Q_HC = {res['Q_hc'][nama]:.4f} | "
            f"Q_NR = {res['Q_nr'][nama]:.4f} | |HC-NR| = {diff:.2e} ({s_node} → {e_node})"
        )
        lbl = f"{nama}: {abs(q_val):.2f}"
        bw = max(58, len(lbl) * 6.2 + 12)

        cu, ru = pos_grid[u]
        cv, rv = pos_grid[v]
        if cu == cv and abs(ru - rv) > 1:
            mx, my = (sx + ex) / 2, (sy + ey) / 2
            cx, cy = mx + (-42 if cu == 0 else 42), my
            d_s = math.hypot(cx - sx, cy - sy) or 1.0
            d_e = math.hypot(ex - cx, ey - cy) or 1.0
            x1, y1 = sx + (cx - sx) / d_s * 16, sy + (cy - sy) / d_s * 16
            x2, y2 = ex - (ex - cx) / d_e * pad, ey - (ey - cy) / d_e * pad
            lx, ly = 0.25 * sx + 0.5 * cx + 0.25 * ex, 0.25 * sy + 0.5 * cy + 0.25 * ey
            jalur = (
                f'<path d="M {sx:.1f} {sy:.1f} Q {cx:.1f} {cy:.1f} {ex:.1f} {ey:.1f}" '
                f'fill="none" stroke="rgba(163,62,67,.35)" stroke-width="5"/>'
                f'<path d="M {x1:.1f} {y1:.1f} Q {cx:.1f} {cy:.1f} {x2:.1f} {y2:.1f}" '
                f'fill="none" stroke="{warna_aliran}" stroke-width="2.3" class="flow" marker-end="url(#{id_panah})"/>'
            )
        else:
            x1, y1 = sx + dx / dist * 16, sy + dy / dist * 16
            x2, y2 = ex - dx / dist * pad, ey - dy / dist * pad
            lx, ly = (sx + ex) / 2, (sy + ey) / 2
            jalur = (
                f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" '
                f'stroke="rgba(163,62,67,.35)" stroke-width="5" stroke-linecap="round"/>'
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke="{warna_aliran}" stroke-width="2.3" class="flow" marker-end="url(#{id_panah})"/>'
            )

        elems.append(
            f'<g><title>{tip}</title>{jalur}'
            f'<rect x="{lx - bw / 2:.1f}" y="{ly - 9.5:.1f}" width="{bw:.1f}" height="19" rx="5" '
            f'fill="{C_BG}" stroke="{warna_aliran}" stroke-width="1"/>'
            f'<text x="{lx:.1f}" y="{ly + 3.5:.1f}" text-anchor="middle" fill="{C_CREAM}" '
            f'font-family="monospace" font-size="9.5" font-weight="600">{html.escape(lbl)}</text></g>'
        )

    for nama in nodes:
        x, y = coords[nama]
        q_ext = res["debit_simpul"][nama]
        err_s = saldo_map.get(nama, 0.0)
        warna = C_GREEN if q_ext > 0 else ("#FFB4B8" if q_ext < 0 else C_CREAM)
        ring = "rgba(217,255,210,.22)" if q_ext > 0 else ("rgba(163,62,67,.38)" if q_ext < 0 else "rgba(251,242,218,.18)")

        panah_ext = ""
        if abs(q_ext) > 1e-9:
            vx = sum((coords[nb][0] - x) / (math.hypot(coords[nb][0] - x, coords[nb][1] - y) or 1.0) for nb in adj[nama])
            vy = sum((coords[nb][1] - y) / (math.hypot(coords[nb][0] - x, coords[nb][1] - y) or 1.0) for nb in adj[nama])
            vm = math.hypot(vx, vy)
            ux, uy = (-vx / vm, -vy / vm) if vm > 0.2 else (0.0, -1.0)
            p_in, p_out = 21.0, 46.0
            if q_ext > 0:
                ax1, ay1, ax2, ay2, mk = x + ux * p_out, y + uy * p_out, x + ux * p_in, y + uy * p_in, "arrG"
            else:
                ax1, ay1, ax2, ay2, mk = x + ux * 17.0, y + uy * 17.0, x + ux * p_out, y + uy * p_out, "arrR"
            tx = max(24, min(W - 24, x + ux * 58))
            ty = max(14, min(H - 8, y + uy * 56))
            panah_ext = (
                f'<line x1="{ax1:.1f}" y1="{ay1:.1f}" x2="{ax2:.1f}" y2="{ay2:.1f}" '
                f'stroke="{warna}" stroke-width="2" marker-end="url(#{mk})"/>'
                f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="middle" dominant-baseline="middle" '
                f'fill="{warna}" font-family="monospace" font-size="10.5" font-weight="700">{q_ext:+g}</text>'
            )

        elems.append(
            f'<g><title>Simpul {html.escape(nama)} | Q_ext = {q_ext:+g} | Sisa K-I ({mode}) = {err_s:.2e}</title>'
            f'{panah_ext}'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="21" fill="{ring}"/>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="15" fill="{C_BG}" stroke="{warna}" stroke-width="2.4"/>'
            f'<text x="{x:.1f}" y="{y + 4:.1f}" text-anchor="middle" fill="{C_CREAM}" '
            f'font-family="sans-serif" font-size="12" font-weight="800">{html.escape(nama)}</text></g>'
        )

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    body{{margin:0;background:transparent;font-family:sans-serif;overflow:hidden;}}
    .box{{background:{C_CARD};border:1px solid rgba(163,62,67,.45);border-radius:10px;padding:6px 8px 4px;}}
    .flow{{stroke-dasharray:6 5;animation:dash 1.2s linear infinite;}}
    @keyframes dash{{to{{stroke-dashoffset:-22;}}}}
    .leg{{display:flex;justify-content:center;gap:14px;font-size:10.5px;color:{C_CREAM};opacity:.82;padding:4px 0 2px;flex-wrap:wrap;}}
    .dot{{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:4px;vertical-align:middle;}}
    </style></head><body><div class="box">
    <svg viewBox="0 0 {W} {H}" width="100%" height="316" style="display:block;">
      <defs>
        <marker id="arrB" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M0 1.5L10 5L0 8.5z" fill="{C_BLUE}"/></marker>
        <marker id="arrG" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M0 1.5L10 5L0 8.5z" fill="{C_GREEN}"/></marker>
        <marker id="arrR" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
          <path d="M0 1.5L10 5L0 8.5z" fill="#FFB4B8"/></marker>
      </defs>
      {"".join(elems)}
    </svg>
    <div class="leg">
      <span><span class="dot" style="background:{C_GREEN};"></span>Sumber (+Q)</span>
      <span><span class="dot" style="background:#FFB4B8;"></span>Keluar (-Q)</span>
      <span><span class="dot" style="background:{C_CREAM};"></span>Transisi (0)</span>
      <span><span class="dot" style="background:{warna_aliran};border-radius:1px;width:12px;height:3px;"></span>Arah Aliran {lbl_q}</span>
    </div></div></body></html>"""


def _grafik(res, view="Iterasi HC"):
    fig = go.Figure()
    if view == "HC vs NR":
        label_x = [f"Pipa {p}" for p in res["daftar_urutan_pipa"]]
        fig.add_trace(go.Bar(x=label_x, y=[res["Q_hc"][p] for p in res["daftar_urutan_pipa"]], name="Q<sub>HC</sub> (Hardy Cross)", marker_color=C_BLUE))
        fig.add_trace(go.Bar(x=label_x, y=[res["Q_nr"][p] for p in res["daftar_urutan_pipa"]], name="Q<sub>NR</sub> (Newton-Raphson)", marker_color=C_GREEN))
        judul = f"Perbandingan Debit Akhir: Hardy Cross vs Newton-Raphson (Tol {res['toleransi']})"
        x_lbl = "Pipa"
        fig.update_layout(barmode="group")
    else:
        is_hc = view == "Iterasi HC"
        sumber_it = res["catatan_iterasi"] if is_hc else res["catatan_iterasi_nr"]
        sumber_q = res["catatan_Q"] if is_hc else res["catatan_Q_nr"]
        for nomor, (nama_pipa, daftar_Q) in enumerate(sumber_q.items(), 1):
            c = WARNA_GARIS[(nomor - 1) % len(WARNA_GARIS)]
            fig.add_trace(go.Scatter(
                x=sumber_it, y=daftar_Q, mode="lines+markers", name=f"Q<sub>{nama_pipa}</sub>",
                line=dict(color=c, width=2.2, dash="solid" if nomor % 2 == 1 else "dash"),
                marker=dict(color=c, size=7, symbol="circle" if nomor % 2 == 1 else "square"),
            ))
        nama_mt = "Hardy Cross" if is_hc else "Newton-Raphson"
        judul = f"Grafik Perubahan Debit — {nama_mt} (Metode {st.session_state.metode} | Tol {res['toleransi']})"
        x_lbl = "Iterasi ke-"

    fig.update_layout(
        title=judul, xaxis_title=x_lbl, yaxis_title="Debit (<i>Q</i>)",
        paper_bgcolor=C_CARD, plot_bgcolor=C_CARD, font=dict(color=C_CREAM),
        xaxis=dict(gridcolor="rgba(163,62,67,.3)", fixedrange=True),
        yaxis=dict(gridcolor="rgba(163,62,67,.3)", fixedrange=True),
        dragmode=False,
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#170209", bordercolor=C_MAUVE, font=dict(color=C_CREAM, family="monospace")),
        legend=dict(bgcolor=C_BG, bordercolor=C_MAUVE, borderwidth=1),
        margin=dict(l=46, r=18, t=42, b=42), height=326,
    )
    return fig


def _export_excel(res):
    buf = io.BytesIO()
    df_q = pd.DataFrame([
        {
            "Pipa": p, "K": res["data_pipa"][p]["K"], "Q_Awal": res["Q_awal"][p],
            "Q_Hardy_Cross": res["Q_hc"][p], "Q_Newton_Raphson": res["Q_nr"][p],
            "Selisih_HC_NR": abs(res["Q_hc"][p] - res["Q_nr"][p]),
            "Status": "COCOK" if abs(res["Q_hc"][p] - res["Q_nr"][p]) <= res["toleransi"] else "BELUM COCOK",
        }
        for p in res["daftar_urutan_pipa"]
    ])
    df_res = pd.DataFrame([
        {"Loop": f"Loop {i + 1}", "Residual_HC": res["res_hc"][i], "Residual_NR": res["res_nr"][i], "Uji_dQ_NR_pada_Q_HC": res["dQ_nr_bukti"][i]}
        for i in range(len(res["res_hc"]))
    ])
    df_lhc = pd.DataFrame({"Iterasi": res["catatan_iterasi"], **res["catatan_Q_raw"]})
    df_lnr = pd.DataFrame({"Iterasi": res["catatan_iterasi_nr"], **res["catatan_Q_nr_raw"]})
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df_q.to_excel(w, sheet_name="Hasil_HC_vs_NR", index=False)
        df_res.to_excel(w, sheet_name="Residual_dan_Bukti_NR", index=False)
        df_lhc.to_excel(w, sheet_name="Log_Iterasi_HC", index=False)
        df_lnr.to_excel(w, sheet_name="Log_Iterasi_NR", index=False)
    return buf.getvalue()


def _export_txt(res):
    lines = [
        "=== HASIL PEMBUKTIAN: HARDY CROSS VS NEWTON-RAPHSON ===",
        f"Metode: {st.session_state.metode} (Tol: {res['toleransi']}) | n: {res['n']} | Iterasi HC: {res['iterasi_hc']} | Iterasi NR: {res['iterasi_nr']}",
        "Pipa   | Q Awal       | Q Hardy Cross   | Q Newton-Raphson | Selisih |HC-NR| | Status",
        "-" * 86,
        *[
            f"{p:<6} | {res['Q_awal'][p]:>12.4f} | {res['Q_hc'][p]:>15.8f} | {res['Q_nr'][p]:>16.8f} | "
            f"{abs(res['Q_hc'][p] - res['Q_nr'][p]):>15.2e} | {'COCOK' if abs(res['Q_hc'][p] - res['Q_nr'][p]) <= res['toleransi'] else 'BELUM'}"
            for p in res["daftar_urutan_pipa"]
        ],
        f"\nSelisih maks |HC-NR|      : {res['max_selisih']:.2e}",
        f"Residual loop (HC)        : {[round(x, 8) for x in res['res_hc']]}",
        f"Residual loop (NR)        : {[round(x, 8) for x in res['res_nr']]}",
        f"Uji dQ_NR pada Q_hc       : {[round(float(x), 8) for x in res['dQ_nr_bukti']]}",
        f"Uji maks |dQ_NR|          : {res['max_koreksi_NR']:.2e} (batas {res['toleransi']})",
        f"Error simpul K-I (HC/NR)  : {res['max_err_hc']:.2e} / {res['max_err_nr']:.2e}",
        f"Status Akhir              : {'COCOK & VALID' if res['semua_cocok'] else 'BELUM COCOK'}",
    ]
    return "\n".join(lines) + "\n"


def _template_txt():
    return "[PIPA]\nPipa\tK\tLoop1\tLoop2\nAB\t2\t1\t0\nBC\t1\t1\t-1\nAC\t4\t-1\t0\nBD\t5\t0\t1\nCD\t1\t0\t-1\n\n[SIMPUL]\nSimpul\tDebit\nA\t100\nB\t-20\nC\t-30\nD\t-50\n"


def _template_excel():
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        pd.DataFrame([["AB", 2, 1, 0], ["BC", 1, 1, -1], ["AC", 4, -1, 0], ["BD", 5, 0, 1], ["CD", 1, 0, -1]], columns=["Pipa", "K", "Loop1", "Loop2"]).to_excel(w, sheet_name="PIPA", index=False)
        pd.DataFrame([["A", 100], ["B", -20], ["C", -30], ["D", -50]], columns=["Simpul", "Debit"]).to_excel(w, sheet_name="SIMPUL", index=False)
    return buf.getvalue()


# ==============================================================================
# ANTARMUKA WEB STREAMLIT (UI RINGKAS)
# ==============================================================================
st.markdown(f"""<style>
.hf-wrap {{overflow-x:auto;border:1px solid rgba(163,62,67,.55);border-radius:10px;background:{C_CARD};}}
.hf-tbl {{width:100%;border-collapse:collapse;font-size:13px;font-family:monospace;color:{C_CREAM};}}
.hf-tbl th {{padding:8px 10px;background:#21040E;color:{C_BLUE};border-bottom:1px solid {C_MAUVE};font-size:11px;}}
.hf-tbl td {{padding:7px 10px;border-bottom:1px solid rgba(163,62,67,.25);}}
.hf-tbl tr:last-child td {{border-bottom:none;}}
.hf-pill {{display:inline-block;padding:2px 9px;border-radius:99px;font-size:11px;font-weight:600;}}
.hf-ok,.hf-sub-green {{background:rgba(217,255,210,.15);color:{C_GREEN};border:1px solid rgba(217,255,210,.45);}}
.hf-bad,.hf-sub-bad {{background:rgba(163,62,67,.28);color:#FFB4B8;border:1px solid {C_MAUVE};}}
.hf-sub-blue {{background:rgba(117,195,209,.15);color:{C_BLUE};}}
.hf-sub-cream {{background:rgba(251,242,218,.12);color:{C_CREAM};}}
.hf-kpi-lbl {{font-size:12px;color:{C_CREAM};opacity:.8;margin-bottom:5px;}}
.hf-kpi-val {{font-size:19px;font-weight:800;font-family:monospace;margin-bottom:7px;}}
.hf-kpi-st {{font-size:15px;font-weight:800;margin-bottom:7px;}}
.hf-cap {{text-align:center;font-size:11px;color:{C_CREAM};opacity:.75;margin-top:-10px;margin-bottom:6px;font-family:monospace;}}
[data-testid="stPlotlyChart"] [data-testid="StyledFullScreenButton"],
[data-testid="stPlotlyChart"] [data-testid="stElementToolbar"],
[data-testid="stPlotlyChart"] .modebar-btn[data-title*="fullscreen" i],
[data-testid="stPlotlyChart"] .modebar-btn[data-title*="expand" i],
[data-testid="stPlotlyChart"] button[title*="fullscreen" i],
[data-testid="stPlotlyChart"] button[aria-label*="fullscreen" i] {{display:none !important;}}
</style>""", unsafe_allow_html=True)

for k, v in {
    "nodes": [dict(x) for x in DEFAULT_SIMPUL],
    "pipes": [{"name": p["name"], "k": p["k"], "loops": list(p["loops"])} for p in DEFAULT_PIPA],
    "loop_count": 2, "form_ver": 0, "up_ver": 0, "last_sig": {},
    "metode": "B", "tol": 0.001, "n_exp": 2.0, "max_iter": 100,
    "hasil": None, "snapshot": None,
}.items():
    st.session_state.setdefault(k, v)


def _segarkan():
    st.session_state.form_ver += 1


def _snap():
    return (
        [(n["name"], round(float(n["q"]), 8)) for n in st.session_state.nodes],
        [(p["name"], round(float(p["k"]), 8), tuple(p["loops"])) for p in st.session_state.pipes],
        st.session_state.loop_count, float(st.session_state.tol),
        float(st.session_state.n_exp), int(st.session_state.max_iter),
    )


st.title("💧 HydroFlow Studio")
st.caption("Analisis Jaringan Pipa Tertutup — Metode **Hardy Cross** & **Newton-Raphson**")

# --- BARIS 1: UPLOAD FILE & PILIH METODE KETELITIAN ---
c_imp, c_par = st.columns([7, 5])
with c_imp, st.container(border=True):
    h1, b_xl, b_tx, b_rs = st.columns([4, 2, 2, 2])
    h1.subheader("Import Data File")
    b_xl.download_button("Template .XLSX", _template_excel(), "Template_Pipa_Simpul.xlsx", use_container_width=True)
    b_tx.download_button("Template .TXT", _template_txt(), "Template_Pipa_Simpul.txt", use_container_width=True)
    if b_rs.button("🔄 Data Contoh", use_container_width=True):
        st.session_state.nodes = [dict(x) for x in DEFAULT_SIMPUL]
        st.session_state.pipes = [{"name": p["name"], "k": p["k"], "loops": list(p["loops"])} for p in DEFAULT_PIPA]
        st.session_state.loop_count, st.session_state.last_sig = 2, {}
        st.session_state.up_ver += 1
        _segarkan()
        st.rerun()

    uv = st.session_state.up_ver
    u1, u2, u3 = st.columns(3)
    f_xl = u1.file_uploader("Upload Excel (.xlsx)", type=["xlsx", "xls"], key=f"xl_{uv}")
    f_p = u2.file_uploader("Upload PIPA (.txt)", type=["txt"], key=f"pp_{uv}")
    f_s = u3.file_uploader("Upload SIMPUL (.txt)", type=["txt"], key=f"sp_{uv}")

    berubah = False
    try:
        for kunci, fobj in (("xl", f_xl), ("p", f_p), ("s", f_s)):
            if fobj is None:
                continue
            raw = fobj.getvalue()
            sig = (fobj.name, len(raw))
            if st.session_state.last_sig.get(kunci) == sig:
                continue
            if kunci == "xl":
                xl = pd.ExcelFile(io.BytesIO(raw))
                sp = next((s for s in xl.sheet_names if "PIPA" in s.upper()), xl.sheet_names[0])
                ss = next((s for s in xl.sheet_names if "SIMPUL" in s.upper()), xl.sheet_names[1] if len(xl.sheet_names) > 1 else None)
                st.session_state.pipes, st.session_state.loop_count = _baca_pipa(["\t".join("" if pd.isna(x) else str(x) for x in r) for r in pd.read_excel(io.BytesIO(raw), sheet_name=sp, header=None).values])
                st.session_state.nodes = _baca_simpul(["\t".join("" if pd.isna(x) else str(x) for x in r) for r in pd.read_excel(io.BytesIO(raw), sheet_name=ss, header=None).values]) if ss else st.session_state.nodes
                if not ss:
                    _lengkapi_simpul()
            else:
                txt = raw.decode("utf-8", errors="ignore")
                if "[PIPA]" in txt.upper() and "[SIMPUL]" in txt.upper():
                    (st.session_state.pipes, st.session_state.loop_count), st.session_state.nodes = _parse_txt_gabungan(txt)
                elif kunci == "p":
                    st.session_state.pipes, st.session_state.loop_count = _baca_pipa(txt.splitlines())
                    _lengkapi_simpul()
                else:
                    st.session_state.nodes = _baca_simpul(txt.splitlines())
            st.session_state.last_sig[kunci] = sig
            berubah = True
    except Exception as e:
        st.error(f"Gagal membaca file: {e}")

    if berubah:
        _segarkan()
        st.rerun()

with c_par, st.container(border=True):
    st.subheader("Pilih Metode Ketelitian")
    cb = st.columns(4)
    for i, (kode, lbl, val, ket) in enumerate([("A", "Metode A", 0.01, "0.01"), ("B", "Metode B", 0.001, "0.001"), ("C", "Metode C", 1e-5, "1e-5"), ("Custom", "Custom", None, "Bebas")]):
        if cb[i].button(lbl, key=f"mb_{kode}", type="primary" if st.session_state.metode == kode else "secondary", use_container_width=True):
            st.session_state.metode = kode
            if val is not None:
                st.session_state.tol = val
            _segarkan()
            st.rerun()
        cb[i].markdown(f'<div class="hf-cap">{ket}</div>', unsafe_allow_html=True)

    ver = st.session_state.form_ver
    p1, p2, p3 = st.columns(3)
    st.session_state.tol = p1.number_input(r"Toleransi ($\varepsilon$)", min_value=1e-10, value=float(st.session_state.tol), format="%.6g", key=f"tol_{ver}")
    st.session_state.n_exp = p2.number_input(r"Eksponen ($n$)", min_value=1.0, max_value=3.0, value=float(st.session_state.n_exp), step=0.05, key=f"n_{ver}")
    st.session_state.max_iter = int(p3.number_input("Maks Iterasi", min_value=1, max_value=5000, value=int(st.session_state.max_iter), step=10, key=f"mi_{ver}"))

# --- BARIS 2: EDITOR BARIS INTERAKTIF SIMPUL & PIPA ---
ver = st.session_state.form_ver
cn, cp = st.columns([4, 8])

with cn, st.container(border=True):
    nh, nb = st.columns([3, 1.5])
    nh.subheader("🟡 Data Simpul")
    if nb.button("➕ Simpul", use_container_width=True):
        ada = {x["name"] for x in st.session_state.nodes}
        calon = chr(65 + len(ada) % 26)
        st.session_state.nodes.append({"name": calon if calon not in ada else f"N{len(ada) + 1}", "q": 0.0})
        _segarkan()
        st.rerun()

    ch = st.columns([1.4, 2.3, 0.7])
    ch[0].caption("**SIMPUL**"); ch[1].caption("**DEBIT (+MASUK/-KELUAR)**"); ch[2].caption("**AKSI**")
    del_n = None
    for i, node in enumerate(st.session_state.nodes):
        r = st.columns([1.4, 2.3, 0.7])
        node["name"] = r[0].text_input(f"s{i}", value=node["name"], key=f"sn_{ver}_{i}", label_visibility="collapsed").strip().upper()
        node["q"] = r[1].number_input(f"q{i}", value=float(node["q"]), step=5.0, format="%.2f", key=f"sq_{ver}_{i}", label_visibility="collapsed")
        if r[2].button("🗑️", key=f"dn_{ver}_{i}"):
            del_n = i
    if del_n is not None and len(st.session_state.nodes) > 2:
        st.session_state.nodes.pop(del_n)
        _segarkan()
        st.rerun()

    tot_q = sum(float(x["q"]) for x in st.session_state.nodes)
    cls_q = "hf-ok" if abs(tot_q) <= 1e-6 else "hf-bad"
    st.markdown(
        f'<div class="{cls_q}" style="display:flex;justify-content:space-between;padding:8px 12px;border-radius:8px;margin-top:8px;">'
        f'<span>Total Debit Luar (&sum;<i>Q</i><sub>ext</sub>):</span><b>{tot_q:.4f}</b></div>',
        unsafe_allow_html=True,
    )

with cp, st.container(border=True):
    ph, b_pl, b_ml, b_pp = st.columns([4.5, 1.3, 1.3, 1.3])
    ph.subheader("🔵 Data Pipa & Arah Loop")
    ph.caption("1 = Searah jarum jam • -1 = Berlawanan • 0 = Tidak masuk loop")
    if b_pl.button("➕ Loop", use_container_width=True):
        st.session_state.loop_count += 1
        for p in st.session_state.pipes:
            p["loops"].append(0)
        _segarkan(); st.rerun()
    if b_ml.button("➖ Loop", use_container_width=True) and st.session_state.loop_count > 1:
        st.session_state.loop_count -= 1
        for p in st.session_state.pipes:
            p["loops"].pop()
        _segarkan(); st.rerun()
    if b_pp.button("➕ Pipa", use_container_width=True):
        st.session_state.pipes.append({"name": f"{st.session_state.nodes[0]['name']}{st.session_state.nodes[-1]['name']}", "k": 1.0, "loops": [0] * st.session_state.loop_count})
        _segarkan(); st.rerun()

    lc = st.session_state.loop_count
    lebar = [1.4, 1.6] + [1.05] * lc + [0.65]
    hd = st.columns(lebar)
    hd[0].caption("**PIPA**"); hd[1].caption("**K (RESISTANSI)**")
    for j in range(lc):
        hd[2 + j].caption(f"**LOOP {j + 1}**")
    hd[-1].caption("**AKSI**")

    del_p, opsi = None, [1, 0, -1]
    for i, pipe in enumerate(st.session_state.pipes):
        pipe["loops"].extend([0] * max(0, lc - len(pipe["loops"])))
        r = st.columns(lebar)
        pipe["name"] = r[0].text_input(f"p{i}", value=pipe["name"], key=f"pn_{ver}_{i}", label_visibility="collapsed").strip().upper()
        pipe["k"] = r[1].number_input(f"k{i}", value=max(float(pipe["k"]), 0.0001), min_value=0.0001, step=0.5, format="%.2f", key=f"pk_{ver}_{i}", label_visibility="collapsed")
        for j in range(lc):
            cur = pipe["loops"][j] if pipe["loops"][j] in opsi else 0
            pipe["loops"][j] = r[2 + j].selectbox(f"l{i}_{j}", opsi, index=opsi.index(cur), key=f"pl_{ver}_{i}_{j}", label_visibility="collapsed")
        if r[-1].button("🗑️", key=f"dp_{ver}_{i}"):
            del_p = i
    if del_p is not None and len(st.session_state.pipes) > 1:
        st.session_state.pipes.pop(del_p)
        _segarkan(); st.rerun()
    st.caption(f"Ringkasan: **{len(st.session_state.pipes)} Pipa • {len(st.session_state.nodes)} Simpul • {lc} Loop**")

# --- TOMBOL HITUNG (TIDAK BERUBAH OTOMATIS SEBELUM DIKLIK) ---
if st.session_state.hasil is None or "uji_nr_valid" not in st.session_state.hasil:
    st.session_state.hasil = jalankan_analisis_asli(st.session_state.nodes, st.session_state.pipes, st.session_state.loop_count, st.session_state.tol, st.session_state.n_exp, st.session_state.max_iter)
    st.session_state.snapshot = _snap()

if st.session_state.snapshot != _snap():
    st.warning("Data input atau parameter berubah. Klik tombol **Hitung Analisis** di bawah untuk memperbarui hasil.")

if st.button("▶️ Hitung Analisis Hardy Cross & Newton-Raphson", type="primary", use_container_width=True):
    st.session_state.hasil = jalankan_analisis_asli(st.session_state.nodes, st.session_state.pipes, st.session_state.loop_count, st.session_state.tol, st.session_state.n_exp, st.session_state.max_iter)
    st.session_state.snapshot = _snap()
    st.rerun()

res = st.session_state.hasil
max_res_hc = max((abs(x) for x in res["res_hc"]), default=0.0)
max_res_nr = max((abs(x) for x in res["res_nr"]), default=0.0)

# --- BARIS 3: KARTU KPI RINGKAS & RUMUS ---
k1, k2, k3, k4 = st.columns(4)
with k1, st.container(border=True):
    _kpi("Iterasi Hardy Cross", f"{res['iterasi_hc']} iterasi", f"Residual maks: {max_res_hc:.2e}", "hf-sub-blue")
with k2, st.container(border=True):
    _kpi("Iterasi Newton-Raphson", f"{res['iterasi_nr']} iterasi", f"Residual maks: {max_res_nr:.2e}", "hf-sub-green")
with k3, st.container(border=True):
    _kpi("Selisih Maks |<i>Q</i><sub>HC</sub> - <i>Q</i><sub>NR</sub>|", f"{res['max_selisih']:.2e}", f"Batas &varepsilon; = {res['toleransi']} | K-I: {max(res['max_err_hc'], res['max_err_nr']):.1e}", "hf-sub-cream")
with k4, st.container(border=True):
    if res["semua_cocok"]:
        _kpi("Validasi & Kecocokan", "✓ COCOK & VALID", f"K-I, &Delta;<i>Q</i><sub>NR</sub> ({res['max_koreksi_NR']:.1e}) &amp; HC-NR OK", "hf-sub-green", status=True, color=C_GREEN)
    else:
        gagal = []
        if not res["kirchhoff_i_valid"]:
            gagal.append("&sum;<i>Q</i><sub>ext</sub> &ne; 0" if abs(res["total_net_simpul"]) > 1e-5 else "K-I gagal (cek pipa)")
        if not res["uji_nr_valid"]:
            gagal.append(f"&Delta;<i>Q</i><sub>NR</sub> ({res['max_koreksi_NR']:.1e}) &gt; &varepsilon;")
        if not res["selisih_valid"]:
            gagal.append(f"|HC-NR| ({res['max_selisih']:.1e}) &gt; &varepsilon;")
        if gagal and (res["iterasi_hc"] >= res["max_iterasi"] or res["iterasi_nr"] >= res["max_iterasi"]):
            gagal.append("naikkan Maks Iterasi")
        ket_gagal = " | ".join(gagal) if gagal else "Cek data &amp; loop"
        _kpi("Validasi & Kecocokan", "✗ BELUM COCOK", ket_gagal, "hf-sub-bad", status=True, color="#FFB4B8")

with st.expander("ℹ️ Rumus Perhitungan & Arti Status Validasi"):
    st.markdown(r"""
**1. Persamaan Headloss & Koreksi Hardy Cross (tiap loop):**
$$h_f = K \cdot Q |Q|^{n-1}, \qquad \Delta Q = -\frac{\sum \left(K Q |Q|^{n-1}\right)}{\sum \left(n K |Q|^{n-1}\right)}$$

**2. Metode Newton-Raphson (iterasi simultan menggunakan matriks Jacobian $m \times m$):**
$$F_i(Q) = \sum_{\text{pipa} \in \text{loop } i} h_f, \qquad J_{ij} = \frac{\partial F_i}{\partial Q_{\text{loop } j}}, \qquad J \cdot \Delta Q_{\text{loop}} = -F$$

**3. Validasi Hukum Kirchhoff I, Uji Koreksi Jacobian & Kecocokan:**
- **Kirchhoff I:** $\sum Q_{\text{masuk}} - \sum Q_{\text{keluar}} = 0$ di setiap simpul ($\max |\text{error}| \le 10^{-5}$).
- **Uji Koreksi Jacobian NR pada $Q_{\text{HC}}$:** $\Delta Q_{\text{NR}} = -J(Q_{\text{HC}})^{-1} F(Q_{\text{HC}})$, valid bila $\max |\Delta Q_{\text{NR}}| \le \varepsilon$ (satuannya sama-sama debit $Q$, selaras dengan syarat berhenti $|\Delta Q| \le \varepsilon$).
- **Selisih Metode:** $\max |Q_{\text{HC}} - Q_{\text{NR}}| \le \varepsilon$.
- **✓ COCOK & VALID:** Ketiga syarat di atas terpenuhi. Nilai residual $\sum h_f$ tetap ditampilkan pada kartu KPI dan tabel untuk memantau sisa *headloss* tiap loop.
- **✗ BELUM COCOK:** Kartu status akan menyebut syarat mana yang gagal — periksa $\sum Q_{\text{ext}} = 0$, arah loop (`1 / 0 / -1`), atau naikkan **Maks Iterasi**.
""")

# --- BARIS 4: SKEMA JARINGAN PIPA (HC / NR) & GRAFIK INTERAKTIF (HC / NR / HC vs NR) ---
col_sk, col_gr = st.columns([5, 7])
with col_sk, st.container(border=True):
    sh1, sh2 = st.columns([3.2, 1.8])
    sh1.subheader("Skema Aliran Pipa")
    mode_skema = sh2.radio("Metode Skema", ["HC", "NR"], horizontal=True, label_visibility="collapsed", key="sk_mode")
    st.caption(
        rf"Arah panah mengikuti debit akhir $Q_{{\text{{{mode_skema}}}}}$ — arahkan kursor untuk detail `Q_HC` & `Q_NR`."
    )
    components.html(_skema_svg(res, mode_skema), height=354)

with col_gr, st.container(border=True):
    mode_grafik = st.radio("Mode Grafik", ["Iterasi HC", "Iterasi NR", "HC vs NR"], horizontal=True, label_visibility="collapsed", key="gr_mode")
    st.plotly_chart(_grafik(res, mode_grafik), use_container_width=True, config=PLOTLY_CONFIG)

# --- BARIS 5: TABEL HASIL PEMBUKTIAN (HARDY CROSS VS NEWTON-RAPHSON) ---
with st.container(border=True):
    th, bx, bt = st.columns([6, 1.5, 1.5])
    th.subheader("Hasil Pembuktian: Hardy Cross vs Newton-Raphson")
    th.markdown(r"Perbandingan $Q_{\text{awal}}$ (Spanning Tree), $Q_{\text{HC}}$, $Q_{\text{NR}}$, dan selisih $|Q_{\text{HC}} - Q_{\text{NR}}|$:")
    bx.download_button("Export .XLSX", _export_excel(res), "Hasil_HC_vs_NR.xlsx", use_container_width=True)
    bt.download_button("Export .TXT", _export_txt(res), "Laporan_HC_vs_NR.txt", use_container_width=True)
    rows_q = []
    for p in res["daftar_urutan_pipa"]:
        diff = abs(res["Q_hc"][p] - res["Q_nr"][p])
        u, v = pecah_ujung(p)
        arah_txt = f"{u} &rarr; {v}" if res["Q_hc"][p] >= 0 else f"{v} &rarr; {u}"
        rows_q.append([
            f"<b>{html.escape(p)}</b>", f"{res['data_pipa'][p]['K']:.2f}", f"{res['Q_awal'][p]:.4f}",
            f'<b style="color:{C_BLUE}">{res["Q_hc"][p]:.6f}</b>', f'<b style="color:{C_GREEN}">{res["Q_nr"][p]:.6f}</b>',
            f"{diff:.2e}", arah_txt,
        ])
    st.markdown(
        _tabel_html(
            ["Pipa", "<i>K</i>", "<i>Q</i><sub>awal</sub>", "<i>Q</i><sub>HC</sub>", "<i>Q</i><sub>NR</sub>", "|<i>Q</i><sub>HC</sub> - <i>Q</i><sub>NR</sub>|", "Arah Aliran"],
            rows_q,
            ["left", "right", "right", "right", "right", "right", "center"],
        ),
        unsafe_allow_html=True,
    )

# --- BARIS 6: RESIDUAL LOOP, UJI JACOBIAN & LOG ITERASI (HC / NR) ---
c_bk, c_lg = st.columns([5, 7])
with c_bk, st.container(border=True):
    st.subheader("Residual Loop & Uji Jacobian NR")
    st.markdown(r"Evaluasi $\sum h_f$ tiap loop (HC & NR) serta uji koreksi 1 langkah $\Delta Q_{\text{NR}} = -J^{-1} F(Q_{\text{HC}})$:")
    rows_b = [
        [
            f"<b>Loop {i + 1}</b>",
            f'<span style="color:{C_BLUE}">{res["res_hc"][i]:.8f}</span>',
            f'<span style="color:{C_GREEN}">{res["res_nr"][i]:.8f}</span>',
            f'{res["dQ_nr_bukti"][i]:.8f}',
        ]
        for i in range(len(res["res_hc"]))
    ]
    st.markdown(
        _tabel_html(
            ["Loop", "Res HC (&sum;<i>h</i><sub><i>f</i></sub>)", "Res NR (&sum;<i>h</i><sub><i>f</i></sub>)", "Uji &Delta;<i>Q</i><sub>NR</sub>"],
            rows_b,
            ["left", "right", "right", "right"],
        ),
        unsafe_allow_html=True,
    )

with c_lg, st.container(border=True):
    lh1, lh2 = st.columns([2.6, 2.4])
    lh1.subheader("Log Nilai Debit per Iterasi")
    mode_log = lh2.radio("Metode Log", ["Hardy Cross", "Newton-Raphson"], horizontal=True, label_visibility="collapsed", key="lg_mode")
    is_log_hc = mode_log == "Hardy Cross"
    it_list = res["catatan_iterasi"] if is_log_hc else res["catatan_iterasi_nr"]
    q_raw = res["catatan_Q_raw"] if is_log_hc else res["catatan_Q_nr_raw"]
    st.markdown(r"Nilai debit $Q$ searah definisi pipa (grafik di atas memakai arah patokan loop).")
    rows_l = [[f"<b>{it}</b>"] + [f"{q_raw[p][idx]:.4f}" for p in res["daftar_urutan_pipa"]] for idx, it in enumerate(it_list)]
    st.markdown(
        '<div style="max-height:220px;overflow:auto;">'
        + _tabel_html(["Iter"] + [f"<i>Q</i><sub>{html.escape(p)}</sub>" for p in res["daftar_urutan_pipa"]], rows_l, ["left"] + ["right"] * len(res["daftar_urutan_pipa"]))
        + "</div>",
        unsafe_allow_html=True,
    )