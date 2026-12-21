import numpy as np


# ==============================================================================
# UTILITAS UJUNG PIPA
# ==============================================================================
def pecah_ujung(nama):
    """Memecah nama pipa menjadi dua simpul ujung (contoh: 'AB' -> ('A', 'B'), 'A1-B2' -> ('A1', 'B2'))."""
    if "-" in nama:
        u, v = nama.split("-", 1)
        return u.strip(), v.strip()
    return (nama[0], nama[1]) if len(nama) >= 2 else (nama, nama)


# ==============================================================================
# ALGORITMA INTI ASLI — SPANNING TREE, HARDY CROSS & NEWTON-RAPHSON
# ==============================================================================
def jalankan_analisis_asli(list_simpul, list_pipa, jumlah_loop, toleransi, n=2.0, max_iterasi=100):
    """
    Menjalankan analisis jaringan pipa tertutup secara lengkap:
      1. Penyusunan struktur jaringan (simpul, pipa, resistansi K, dan arah loop).
      2. Pembentukan debit awal otomatis (Q_awal) memakai Spanning Tree.
      3. Iterasi Metode Hardy Cross (koreksi satu per satu tiap loop).
      4. Iterasi penuh Metode Newton-Raphson (matriks Jacobian m x m simultan).
      5. Validasi akhir: Hukum Kirchhoff I, uji 1-langkah Jacobian NR, dan selisih HC-NR.
    """
    # --------------------------------------------------------------------------
    # A. Susun debit_simpul, data_pipa, dan struktur_jaringan (loop yang aktif)
    # --------------------------------------------------------------------------
    debit_simpul = {s["name"]: float(s["q"]) for s in list_simpul if s["name"]}
    loop_kolom = [{} for _ in range(jumlah_loop)]
    data_pipa = {}
    daftar_urutan_pipa = []

    for p in list_pipa:
        nama = p["name"].strip().upper()
        if not nama:
            continue
        # Pastikan K selalu positif agar pembagian dan headloss valid
        data_pipa[nama] = {"Q": 0.0, "K": max(float(p["k"]), 1e-9)}
        daftar_urutan_pipa.append(nama)

        # Catat keanggotaan & arah pipa (1 / -1) di setiap loop
        for j in range(jumlah_loop):
            arah = int(p["loops"][j]) if j < len(p["loops"]) else 0
            if arah != 0:
                loop_kolom[j][nama] = arah

        # Tambahkan simpul ujung yang belum terdaftar dengan debit eksternal 0
        for s in pecah_ujung(nama):
            debit_simpul.setdefault(s, 0.0)

    # Ambil hanya loop yang memiliki minimal 1 pipa
    struktur_jaringan = [lp for lp in loop_kolom if lp]
    m_loop = len(struktur_jaringan)

    # --------------------------------------------------------------------------
    # B. Hitung Q_awal Otomatis dengan Spanning Tree (dari sumber terbesar)
    # --------------------------------------------------------------------------
    adj = {s: [] for s in debit_simpul}
    for nama in daftar_urutan_pipa:
        u, v = pecah_ujung(nama)
        if u != v:
            adj[u].append((v, nama, 1.0))   # searah u -> v bernilai positif (+1)
            adj[v].append((u, nama, -1.0))  # berlawanan v -> u bernilai negatif (-1)

    dikunjungi = set()
    pipa_pohon = set()
    dikunjungi_q = set()

    def bangun_pohon(node):
        """Menandai pipa-pipa yang membentuk pohon rentang (Spanning Tree) tanpa loop."""
        dikunjungi.add(node)
        for tetangga, nm, _ in adj[node]:
            if tetangga not in dikunjungi:
                pipa_pohon.add(nm)
                bangun_pohon(tetangga)

    def hitung_Q_awal(node):
        """Menghitung aliran dari daun pohon ke akar sehingga Kirchhoff I langsung terpenuhi."""
        dikunjungi_q.add(node)
        kebutuhan = -debit_simpul[node]
        for tetangga, nm, tanda in adj[node]:
            if tetangga not in dikunjungi_q and nm in pipa_pohon:
                aliran = hitung_Q_awal(tetangga)
                data_pipa[nm]["Q"] = aliran * tanda
                kebutuhan += aliran
        return kebutuhan

    if debit_simpul:
        sumber = max(debit_simpul, key=debit_simpul.get)
        for s in [sumber, *debit_simpul]:
            if s not in dikunjungi:
                bangun_pohon(s)
                hitung_Q_awal(s)

    # Pipa di luar pohon (chord) diberi tebakan awal 0 agar saldo simpul tetap 0
    Q_awal = {p: data_pipa[p]["Q"] if p in pipa_pohon else 0.0 for p in daftar_urutan_pipa}
    # Arah patokan pertama masing-masing pipa dipakai untuk keseragaman grafik konvergensi
    patokan = {p: next((lp[p] for lp in struktur_jaringan if p in lp), 1) for p in daftar_urutan_pipa}

    # --------------------------------------------------------------------------
    # Fungsi Bantu Matematika: Residual, Jacobian m x m, Solver Linear & Saldo
    # --------------------------------------------------------------------------
    def hitung_residual(Q_d):
        """Menghitung vektor residual headloss F_i(Q) = sum(K * Q_loop * |Q_loop|^(n-1)) tiap loop."""
        return [
            sum(data_pipa[p]["K"] * (Q_d[p] * a) * abs(Q_d[p] * a) ** (n - 1) for p, a in lp.items())
            for lp in struktur_jaringan
        ]

    def hitung_jacobian(Q_d):
        """Membentuk matriks Jacobian J (m x m) dengan elemen J_ij = dF_i / dQ_loop_j."""
        J = np.zeros((m_loop, m_loop))
        for i, lp_i in enumerate(struktur_jaringan):
            for p, a_i in lp_i.items():
                turunan = a_i * n * data_pipa[p]["K"] * abs(Q_d[p]) ** (n - 1)
                for j, lp_j in enumerate(struktur_jaringan):
                    if p in lp_j:
                        J[i, j] += turunan * lp_j[p]
        return J

    def selesaikan(J, F):
        """Menyelesaikan sistem linear J * dQ = -F (fallback lstsq bila matriks singular)."""
        vektor_rhs = -np.asarray(F, float)
        try:
            return np.linalg.solve(J, vektor_rhs)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(J, vektor_rhs, rcond=None)[0]

    def hitung_saldo(Q_d):
        """Memeriksa sisa debit di tiap simpul (Hukum Kirchhoff I: idealnya = 0)."""
        saldo = dict(debit_simpul)
        for p in daftar_urutan_pipa:
            u, v = pecah_ujung(p)
            saldo[u] -= Q_d[p]
            saldo[v] += Q_d[p]
        return saldo

    # --------------------------------------------------------------------------
    # C. Iterasi Metode Hardy Cross (Koreksi Bertahap per Loop)
    # --------------------------------------------------------------------------
    Q_hc = dict(Q_awal)
    it_hc = [0]
    log_hc = {p: [Q_awal[p] * patokan[p]] for p in daftar_urutan_pipa}
    raw_hc = {p: [Q_awal[p]] for p in daftar_urutan_pipa}
    iterasi_hc = 0

    while m_loop > 0:
        iterasi_hc += 1
        belum_akurat = 0

        for lp in struktur_jaringan:
            # Pembilang (sum_h) dan penyebut (sum_d) rumus koreksi Hardy Cross
            sum_h = sum(data_pipa[p]["K"] * (Q_hc[p] * a) * abs(Q_hc[p] * a) ** (n - 1) for p, a in lp.items())
            sum_d = sum(n * data_pipa[p]["K"] * abs(Q_hc[p] * a) ** (n - 1) for p, a in lp.items())
            if sum_d == 0:
                continue

            dQ = -sum_h / sum_d
            if abs(dQ) > toleransi:
                belum_akurat += 1

            # Perbarui debit seluruh pipa pada loop tersebut
            for p, a in lp.items():
                Q_hc[p] += dQ * a

        it_hc.append(iterasi_hc)
        for p in daftar_urutan_pipa:
            log_hc[p].append(Q_hc[p] * patokan[p])
            raw_hc[p].append(Q_hc[p])

        if belum_akurat == 0 or iterasi_hc >= max_iterasi:
            break

    # --------------------------------------------------------------------------
    # D. Iterasi Penuh Newton-Raphson (Matriks Jacobian m x m Simultan)
    # --------------------------------------------------------------------------
    Q_nr = dict(Q_awal)
    it_nr = [0]
    log_nr = {p: [Q_awal[p] * patokan[p]] for p in daftar_urutan_pipa}
    raw_nr = {p: [Q_awal[p]] for p in daftar_urutan_pipa}
    iterasi_nr = 0

    while m_loop > 0:
        iterasi_nr += 1

        # Selesaikan J * dQ_loop = -F secara simultan untuk seluruh loop
        dQ_loop = selesaikan(hitung_jacobian(Q_nr), hitung_residual(Q_nr))

        # Gabungkan koreksi loop menjadi perubahan debit tiap pipa
        delta_p = {p: 0.0 for p in daftar_urutan_pipa}
        for i, lp in enumerate(struktur_jaringan):
            for p, a in lp.items():
                delta_p[p] += a * dQ_loop[i]

        for p, dQ in delta_p.items():
            Q_nr[p] += dQ

        it_nr.append(iterasi_nr)
        for p in daftar_urutan_pipa:
            log_nr[p].append(Q_nr[p] * patokan[p])
            raw_nr[p].append(Q_nr[p])

        max_k = max(
            float(np.max(np.abs(dQ_loop))),
            max((abs(v) for v in delta_p.values()), default=0.0),
        )
        if max_k <= toleransi or iterasi_nr >= max_iterasi:
            break

    # --------------------------------------------------------------------------
    # E. Validasi Akhir (Kirchhoff I, Uji 1-Langkah Jacobian NR & Selisih HC-NR)
    # --------------------------------------------------------------------------
    res_hc = hitung_residual(Q_hc)
    res_nr = hitung_residual(Q_nr)

    # Uji 1 langkah Jacobian pada solusi akhir Hardy Cross (satuan debit Q)
    dQ_nr_bukti = selesaikan(hitung_jacobian(Q_hc), res_hc) if m_loop > 0 else np.zeros(0)
    max_koreksi_NR = float(np.max(np.abs(dQ_nr_bukti))) if m_loop > 0 else 0.0

    # Evaluasi keseimbangan simpul (Kirchhoff I) untuk kedua metode
    saldo_hc = hitung_saldo(Q_hc)
    saldo_nr = hitung_saldo(Q_nr)
    max_err_hc = max(map(abs, saldo_hc.values()), default=0.0)
    max_err_nr = max(map(abs, saldo_nr.values()), default=0.0)

    # Selisih debit maksimum antara hasil Hardy Cross dan Newton-Raphson
    max_selisih = max((abs(Q_hc[p] - Q_nr[p]) for p in daftar_urutan_pipa), default=0.0)

    k1_ok = max_err_hc <= 1e-5 and max_err_nr <= 1e-5
    uji_ok = max_koreksi_NR <= toleransi
    diff_ok = max_selisih <= toleransi

    return {
        "daftar_urutan_pipa": daftar_urutan_pipa,
        "data_pipa": data_pipa,
        "debit_simpul": debit_simpul,
        "total_net_simpul": sum(debit_simpul.values()),
        "Q_awal": Q_awal,
        "Q_hc": Q_hc,
        "Q_nr": Q_nr,
        "iterasi_hc": iterasi_hc,
        "iterasi_nr": iterasi_nr,
        "catatan_iterasi": it_hc,
        "catatan_iterasi_nr": it_nr,
        "catatan_Q": log_hc,
        "catatan_Q_nr": log_nr,
        "catatan_Q_raw": raw_hc,
        "catatan_Q_nr_raw": raw_nr,
        "res_hc": res_hc,
        "res_nr": res_nr,
        "dQ_nr_bukti": dQ_nr_bukti,
        "saldo_hc": saldo_hc,
        "saldo_nr": saldo_nr,
        "max_err_hc": max_err_hc,
        "max_err_nr": max_err_nr,
        "max_selisih": max_selisih,
        "max_koreksi_NR": max_koreksi_NR,
        "kirchhoff_i_valid": k1_ok,
        "uji_nr_valid": uji_ok,
        "selisih_valid": diff_ok,
        "semua_cocok": k1_ok and uji_ok and diff_ok,
        "toleransi": toleransi,
        "max_iterasi": max_iterasi,
        "n": n,
    }