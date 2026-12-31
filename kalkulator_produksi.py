from fractions import Fraction
import pandas as pd
import streamlit as st

def minor(A, i, j):
    return [r[:j] + r[j+1:] for k, r in enumerate(A) if k != i]

def det(A):
    """Determinan dengan ekspansi kofaktor baris pertama."""
    if len(A) == 1:
        return A[0][0]
    return sum((-1) ** j * A[0][j] * det(minor(A, 0, j)) for j in range(len(A)))

def invers(A):
    """Invers = adjoin / determinan."""
    n, d = len(A), det(A)
    if d == 0:
        return None
    K = [[(-1) ** (i + j) * det(minor(A, i, j)) for j in range(n)] for i in range(n)]
    return [[K[j][i] / d for j in range(n)] for i in range(n)]

def cramer(A, b):
    d = det(A)
    if d == 0:
        return None, []
    Di = [det([r[:i] + [b[k]] + r[i+1:] for k, r in enumerate(A)]) for i in range(len(A))]
    return [x / d for x in Di], Di


def gauss_jordan(A):
    """Invers dengan eliminasi baris [A | I] -> [I | A^-1], beserta langkahnya."""
    n = len(A)
    M = [r[:] + [Fraction(i == j) for j in range(n)] for i, r in enumerate(A)]
    langkah = [("Matriks augmented [A | I]", [r[:] for r in M])]
    def catat(t): langkah.append((t, [r[:] for r in M]))
    for c in range(n):
        p = next((i for i in range(c, n) if M[i][c] != 0), None)
        if p is None:
            return None, langkah
        if p != c:
            M[c], M[p] = M[p], M[c]; catat(f"Tukar B{c+1} dengan B{p+1}")
        if M[c][c] != 1:
            v = M[c][c]; M[c] = [x / v for x in M[c]]; catat(f"B{c+1} dibagi {v}")
        for i in range(n):
            f = M[i][c]
            if i != c and f != 0:
                M[i] = [x - f * y for x, y in zip(M[i], M[c])]
                catat(f"B{i+1} − ({f}) × B{c+1}")
    return [r[n:] for r in M], langkah

def tex(M):
    def t(v):
        if v.denominator == 1: return str(v.numerator)
        return ("-" if v < 0 else "") + rf"\frac{{{abs(v.numerator)}}}{{{v.denominator}}}"
    return r"\begin{bmatrix}" + r"\\".join("&".join(map(t, r)) for r in M) + r"\end{bmatrix}"

def input_grid(kunci, kolom, baris, data):
    df = pd.DataFrame([[str(v) for v in r] for r in data], columns=kolom, index=baris)
    hasil = st.data_editor(df, key=kunci)
    try:
        return [[Fraction(str(v).replace(",", ".").strip()) for v in r] for r in hasil.values.tolist()]
    except (ValueError, ZeroDivisionError):
        st.error("Isi semua kotak dengan angka, desimal, atau pecahan (mis. 3/4)."); st.stop()

def tampilkan(A, b, nama):
    n, d = len(A), det(A)
    x, Di = cramer(A, b)
    t1, t2, t3 = st.tabs(["Determinan", "Invers", "Cramer"])
    with t1:
        suku = []
        for j in range(n):
            C = (-1) ** j * det(minor(A, 0, j))
            st.latex(rf"C_{{1{j+1}}} = (-1)^{{{j+2}}}\det {tex(minor(A, 0, j))} = {C}")
            suku.append(f"({A[0][j]})({C})")
        st.latex(r"\det A = " + " + ".join(suku) + f" = {d}")
    with t2:
        if d == 0:
            st.error("det(A) = 0, jadi matriks tidak punya invers.")
        else:
            adj = [[v * d for v in r] for r in invers(A)]
            st.markdown("**Metode adjoin**")
            st.latex(r"\text{adj}(A) = " + tex(adj))
            st.latex(rf"A^{{-1}} = \frac{{1}}{{{d}}}\,\text{{adj}}(A) = " + tex(invers(A)))
            hasil, langkah = gauss_jordan(A)
            with st.expander("Metode eliminasi baris (langkah demi langkah)"):
                for judul, M in langkah:
                    st.caption(judul); st.latex(tex(M))
            if hasil == invers(A):
                st.success("Adjoin dan eliminasi baris memberi hasil yang sama.")
    with t3:
        if x is None:
            st.error("det(A) = 0, aturan Cramer tidak bisa dipakai.")
        else:
            for i in range(n):
                Ai = [r[:i] + [b[k]] + r[i+1:] for k, r in enumerate(A)]
                st.latex(rf"x_{{{i+1}}} = \frac{{\det {tex(Ai)}}}{{\det A}} = \frac{{{Di[i]}}}{{{d}}} = {x[i]}")
            cek = [sum(A[i][j] * x[j] for j in range(n)) for i in range(n)]
            if cek == b:
                st.success("Terverifikasi: A·x = b")
    return x

st.set_page_config(page_title="DapurMatriks", page_icon="🥐", layout="centered")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Baloo+2:wght@600;800&family=Nunito:wght@400;700&display=swap');
html, body, p, label {font-family:'Nunito',sans-serif}
h1, h2, h3 {font-family:'Baloo 2',sans-serif !important}
.papan {background:#22443A;border:10px solid #A8682A;border-radius:14px;padding:18px 24px;margin-bottom:16px}
.papan h1 {color:#FFF8E7;margin:0;padding:0}
.papan p {color:#F6D58E;margin:0;font-size:1.05rem}
[data-testid="stMetric"] {background:#FFF;border:2px solid #F2B33D;border-radius:14px;padding:12px;text-align:center}
</style>
<div class="papan"><h1>🥐 DapurMatriks</h1>
<p>Mau bikin berapa hari ini? Isi stok bahan, kami hitungkan.</p></div>""", unsafe_allow_html=True)
menu = st.sidebar.radio("Menu", ["🏭 Studi kasus produksi", "🧮 Kalkulator matriks", "✅ Pengujian"])
n = 3 if menu.startswith("✅") else st.sidebar.radio("Jumlah produk / ukuran", [3, 2], format_func=lambda v: f"{v}×{v}")

def isi_stok(n, nilai):
    for i, v in enumerate(nilai):
        st.session_state[f"s{n}{i}"] = float(v)

if menu.startswith("🏭"):
    produk = ["Roti", "Donat", "Kue"][:n]
    ikon = ["🍞", "🍩", "🍰"][:n]
    bahan = ["Tepung", "Gula", "Telur"][:n]
    R = [[2, 1, 3], [1, 2, 1], [3, 1, 2]] if n == 3 else [[2, 1], [1, 3]]
    S = [100, 90, 110] if n == 3 else [50, 75]
    with st.expander("❓ Cara pakai"):
        st.markdown("1. Isi stok bahan yang kamu punya.\n2. Lihat jumlah yang harus dibuat.\n3. Buka cara menghitung kalau ingin tahu prosesnya.")
    st.subheader("Stok bahan hari ini")
    if f"s{n}0" not in st.session_state:
        isi_stok(n, S)
    k1, k2 = st.columns(2)
    k1.button("Pakai stok contoh", on_click=isi_stok, args=(n, S), width="stretch")
    k2.button("Coba tambah 8 tepung", on_click=isi_stok, args=(n, [S[0] + 8] + S[1:]), width="stretch")
    b = [Fraction(str(kol.number_input(f"{t} (takaran)", min_value=0.0, step=1.0, key=f"s{n}{i}")))
         for i, (kol, t) in enumerate(zip(st.columns(n), bahan))]
    with st.expander("📖 Buku resep: bahan untuk 1 produk (bisa diubah)"):
        A = input_grid(f"r{n}", produk, bahan, R)
    if any(v < 0 for r in A for v in r):
        st.error("Isi resep dengan angka 0 atau lebih."); st.stop()
    x, _ = cramer(A, b)
    st.subheader("Yang harus dibuat")
    if x is None:
        st.error("Resep ini tidak bisa dihitung (det = 0). Ubah salah satu resep di buku resep.")
    elif any(v < 0 for v in x):
        st.warning("Stok ini tidak bisa dihabiskan persis (hasil negatif). Coba seimbangkan jumlah bahannya.")
    else:
        for kol, e, p, v in zip(st.columns(n), ikon, produk, x):
            kol.metric(f"{e} {p}", str(v))
        if any(v.denominator != 1 for v in x):
            st.warning("Ada hasil pecahan. Jika dibulatkan, stok tidak habis persis.")
        else:
            st.success("Semua stok habis terpakai.")
        st.bar_chart(pd.DataFrame({"Jumlah": [float(v) for v in x]}, index=produk), color="#8A4B14")
        tabel = pd.DataFrame({"Produk": produk, "Jumlah": [str(v) for v in x]})
        st.download_button("⬇️ Unduh rencana produksi", tabel.to_csv(index=False), "rencana_produksi.csv", "text/csv")
    with st.expander("🔍 Lihat cara menghitung"):
        tampilkan(A, b, produk)
elif menu.startswith("🧮"):
    idx = [f"B{i+1}" for i in range(n)]
    st.markdown("**Matriks A**")
    A = input_grid(f"a{n}", [f"x{j+1}" for j in range(n)], idx, [[int(i == j) for j in range(n)] for i in range(n)])
    st.markdown("**Vektor b**")
    b = [r[0] for r in input_grid(f"b{n}", ["b"], idx, [[1]] * n)]
    tampilkan(A, b, idx)
else:
    F = Fraction
    kasus = [("2×2", [[2, 1], [1, 3]], 5, [[F(3,5), F(-1,5)], [F(-1,5), F(2,5)]]),
             ("3×3", [[2, 1, 3], [1, 2, 1], [3, 1, 2]], -8,
              [[F(v, -8) for v in r] for r in [[3, 1, -5], [1, -5, 1], [-5, 1, 3]]]),
             ("3×3 singular", [[1, 2, 3], [4, 5, 6], [7, 8, 9]], 0, None)]
    for i, (nama, M, d_man, inv_man) in enumerate(kasus, 1):
        M = [[F(v) for v in r] for r in M]
        st.subheader(f"Kasus {i}: {nama}")
        st.latex("A = " + tex(M))
        st.write(f"det program = {det(M)}, det manual = {d_man}")
        if inv_man:
            st.latex("A^{-1} = " + tex(invers(M)))
        ok = det(M) == d_man and invers(M) == inv_man
        (st.success if ok else st.error)("Sesuai hitungan manual" if ok else "Tidak sesuai")