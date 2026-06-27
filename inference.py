import joblib
import re
import sys
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
import nltk

# Download stopwords jika belum ada
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

# --- KONFIGURASI SISTEM ---
MAX_CHAR_LIMIT = 1000  # Batas maksimal karakter input (mencegah memory overload)

print("======================================================")
print(" 🏭 OSHA Workplace Injury Source Classification ")
print("======================================================")
print("[INFO] Memuat artefak model dan vectorizer...")

# 1. Load otak model dan transformer bahasa
try:
    tfidf = joblib.load('model_artifacts/tfidf_vectorizer.joblib')
    svm_model = joblib.load('model_artifacts/source_classifier.joblib')
    stemmer = SnowballStemmer("english")
    stop_en = set(stopwords.words("english"))
    print("[INFO] Model berhasil dimuat!\n")
except FileNotFoundError:
    print("[ERROR] File .joblib tidak ditemukan! Pastikan Anda menjalankan skrip ini dari root folder proyek.")
    print("        Jalankan notebook terlebih dahulu untuk menghasilkan artefak model.")
    sys.exit(1)

# 2. Fungsi prapemrosesan teks (KONSISTEN dengan pipeline training di notebook)
#    Pipeline: lowercase → hapus non-alfabet → stopword removal → stemming
def preprocess_text(text):
    text = re.sub(r'[^a-z\s]', ' ', text.lower())
    words = [w for w in text.split() if w not in stop_en and len(w) > 2]
    return " ".join([stemmer.stem(w) for w in words])

print("Ketik 'exit' atau 'q' untuk keluar dari program.\n")

# 3. Looping I/O Interaktif untuk User
while True:
    try:
        user_input = input(">> Masukkan narasi kronologi kecelakaan (English): ")
        
        # Cek perintah keluar
        if user_input.lower() in ['exit', 'q']:
            print("Mematikan program. Terima kasih!")
            break
            
        # Validasi 1: Input Kosong
        if len(user_input.strip()) == 0:
            print("[PERINGATAN] Input tidak boleh kosong! Silakan coba lagi.\n")
            continue
            
        # Validasi 2: Batas Karakter (Character Limit)
        if len(user_input) > MAX_CHAR_LIMIT:
            print(f"[PERINGATAN] Teks terlalu panjang! Maksimal {MAX_CHAR_LIMIT} karakter.")
            print(f"             (Teks Anda: {len(user_input)} karakter). Silakan dipersingkat.\n")
            continue
            
        # Proses Eksekusi (Inference)
        narasi_bersih = preprocess_text(user_input)
        vektor_fitur = tfidf.transform([narasi_bersih])
        prediksi_divisi = svm_model.predict(vektor_fitur)[0]
        
        # Tampilkan Hasil
        print(f"\n[HASIL PREDIKSI]")
        print(f"Sumber Cedera (OIICS Division): ---> [ {prediksi_divisi} ] <--- \n")
        print("-" * 54)

    except KeyboardInterrupt:
        # Menangani jika user menekan Ctrl+C
        print("\n\n[INFO] Program dihentikan paksa oleh pengguna.")
        break
    except Exception as e:
        print(f"\n[ERROR] Terjadi kesalahan sistem: {str(e)}\n")
