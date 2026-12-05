import re
import os
import joblib
import pandas as pd
import streamlit as st
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

st.set_page_config(page_title="Deteksi SMS Spam Indonesia", page_icon="🛡️", layout="centered")

@st.cache_resource
def load_assets():
    if not os.path.exists("spam_model.pkl") or not os.path.exists("tfidf_vectorizer.pkl"):
        return None, None, None, None
    model = joblib.load("spam_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    stemmer = StemmerFactory().create_stemmer()
    stopword = StopWordRemoverFactory().create_stop_word_remover()
    return model, vectorizer, stemmer, stopword

model, vectorizer, stemmer, stopword_remover = load_assets()

kamus_slang = {
    "yg": "yang", "dg": "dengan", "dgn": "dengan", "utk": "untuk", "u/": "untuk",
    "bpk": "bapak", "sdh": "sudah", "blm": "belum", "tdk": "tidak", "gak": "tidak",
    "ga": "tidak", "gk": "tidak", "krn": "karena", "dr": "dari", "kpd": "kepada",
    "no": "nomor", "rek": "rekening", "info": "informasi", "hub": "hubungi",
    "tlp": "telepon", "telp": "telepon", "wa": "whatsapp", "jt": "juta",
    "rb": "ribu", "disc": "diskon", "grts": "gratis", "slmt": "selamat",
    "mhn": "mohon", "trims": "terima kasih", "mksh": "terima kasih", "sy": "saya",
    "km": "kamu", "kmu": "kamu", "bs": "bisa", "skrg": "sekarang", "bsk": "besok",
    "dpt": "dapat", "hr": "hari", "tgl": "tanggal"
}

def bersihkan_teks(teks):
    teks = str(teks).lower()
    teks = re.sub(r'http\S+|www\.\S+|bit\.ly/\S+|s\.id/\S+', ' tokenurl ', teks)
    teks = re.sub(r'\b(\+62|62|08)[0-9\-]{7,13}\b', ' tokennomor ', teks)
    teks = re.sub(r'[^a-z\s]', ' ', teks)
    teks = re.sub(r'\s+', ' ', teks).strip()
    kata_list = [kamus_slang.get(k, k) for k in teks.split()]
    teks = " ".join(kata_list)
    teks = stopword_remover.remove(teks)
    teks = stemmer.stem(teks)
    return teks

st.title("🛡️ Deteksi SMS Spam & Penipuan")
st.caption("Klasifikasi Pesan SMS Bahasa Indonesia menggunakan TF-IDF & Machine Learning")

if model is None:
    st.error("File `spam_model.pkl` dan `tfidf_vectorizer.pkl` belum ditemukan di folder yang sama dengan `app.py`.")
    st.stop()

tab1, tab2 = st.tabs(["🔍 Cek Pesan Satuan", "📂 Cek Massal (CSV)"])

with tab1:
    if "input_sms" not in st.session_state:
        st.session_state.input_sms = ""

    col_ex1, col_ex2 = st.columns(2)
    with col_ex1:
        if st.button("Isi Contoh SMS Penipuan"):
            st.session_state.input_sms = "Selamat! Nomor Anda menang hadiah Rp 50 Juta. Klik http://bit.ly/klaim-hadiah atau hub 081234567890"
    with col_ex2:
        if st.button("Isi Contoh SMS Normal"):
            st.session_state.input_sms = "Besok jadi kumpul jam 9 pagi di kampus buat bahas tugas NLP?"

    pesan = st.text_area("Masukkan teks pesan SMS:", key="input_sms", height=130, placeholder="Ketik atau tempel isi SMS di sini...")

    if st.button("Analisis Pesan", type="primary"):
        if pesan.strip() == "":
            st.warning("Silakan masukkan teks pesan terlebih dahulu.")
        else:
            teks_bersih = bersihkan_teks(pesan)
            fitur = vectorizer.transform([teks_bersih])
            prediksi = model.predict(fitur)[0]
            probabilitas = model.predict_proba(fitur)[0]

            if prediksi == 1:
                st.error(f"🚨 **TERDETEKSI SPAM / PENIPUAN** (Tingkat Keyakinan: {probabilitas[1]*100:.1f}%)")
            else:
                st.success(f"✅ **PESAN AMAN / BUKAN SPAM** (Tingkat Keyakinan: {probabilitas[0]*100:.1f}%)")

            with st.expander("Lihat Detail Preprocessing"):
                st.write("**Teks Asli:**", pesan)
                st.write("**Hasil Preprocessing:**", teks_bersih if teks_bersih else "(kosong setelah filtering)")

with tab2:
    uploaded_file = st.file_uploader("Unggah file CSV berisi daftar pesan SMS", type=["csv"])
    if uploaded_file is not None:
        df_upload = pd.read_csv(uploaded_file)
        kolom_teks = st.selectbox("Pilih kolom yang berisi teks pesan:", df_upload.columns)

        if st.button("Proses Klasifikasi CSV"):
            with st.spinner("Sedang menganalisis seluruh pesan..."):
                hasil_bersih = df_upload[kolom_teks].apply(bersihkan_teks)
                fitur_batch = vectorizer.transform(hasil_bersih)
                pred_batch = model.predict(fitur_batch)
                df_upload["Status_Prediksi"] = ["SPAM" if p == 1 else "AMAN" for p in pred_batch]

            jml_spam = (df_upload["Status_Prediksi"] == "SPAM").sum()
            jml_aman = (df_upload["Status_Prediksi"] == "AMAN").sum()

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Pesan", len(df_upload))
            m2.metric("Terdeteksi SPAM", jml_spam)
            m3.metric("Pesan AMAN", jml_aman)

            st.dataframe(df_upload, use_container_width=True)
            csv_hasil = df_upload.to_csv(index=False).encode("utf-8")
            st.download_button("Unduh Hasil Prediksi (.csv)", data=csv_hasil, file_name="hasil_deteksi_spam.csv", mime="text/csv")