import argparse
import http.server
import json
import math
import os
import random
import secrets
import threading
import urllib.parse
import webbrowser
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.tree import DecisionTreeClassifier, export_text

# butuh: pip install scikit-learn pandas

# konfigurasi
NAMA_APP = "Distraction Tracker"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DEFAULT = os.path.join(BASE_DIR, "student_productivity_distraction_dataset_20000.csv")
UI_PATH = os.path.join(BASE_DIR, "ui_distraction_tracker.html")

LABELS = ["rendah", "sedang", "tinggi"]
FITUR_MODEL = ["hiburan_efektif", "study_hours_per_day", "phone_usage_hours"]
NAMA_MODEL = {"hiburan_efektif": "Hiburan efektif", "study_hours_per_day": "Jam belajar per hari",
              "phone_usage_hours": "Pemakaian HP per hari"}

# kolom csv, nama di UI, satuan, min, maks, nilai awal, langkah slider
FITUR = [
    ("social_media_hours", "Media sosial per hari", "jam", 0, 8, 4.0, 0.5),
    ("youtube_hours", "YouTube per hari", "jam", 0, 6, 3.0, 0.5),
    ("gaming_hours", "Game per hari", "jam", 0, 6, 3.0, 0.5),
    ("study_hours_per_day", "Jam belajar per hari", "jam", 0.5, 10, 5.0, 0.5),
    ("phone_usage_hours", "Pemakaian HP per hari", "jam", 0.5, 12, 6.0, 0.5),
]

# bobot rumus skor (poin per jam), sama dengan program utama
BOBOT = {
    "social_media_hours": 1.0,
    "youtube_hours": 0.5,
    "gaming_hours": 1.0,
    "phone_usage_hours": 0.25,
    "study_hours_per_day": -0.5,
}
KOLOM_DISTRAKSI = ["social_media_hours", "youtube_hours", "gaming_hours"]
NAMA_DISTRAKSI = {"social_media_hours": "media sosial", "youtube_hours": "YouTube",
                  "gaming_hours": "game"}

SARAN = {
    "rendah": "Bagus! Distraksimu masih terkendali. Pertahankan.",
    "sedang": "Distraksimu mulai tinggi. Kurangi {top} dan lindungi jam belajarmu.",
    "tinggi": "Distraksi TINGGI! Waktu banyak terpakai untuk hiburan dan HP. Batasi {top} "
              "dan coba teknik belajar Pomodoro.",
}


# data dan label
def hiburan_efektif(nilai):
    return sum(BOBOT[c] * nilai[c] for c in KOLOM_DISTRAKSI)


def siapkan_data(csv_path):
    df = pd.read_csv(csv_path, usecols=list(BOBOT)).dropna()
    # fitur turunan: hiburan berbobot
    df["hiburan_efektif"] = sum(BOBOT[c] * df[c] for c in KOLOM_DISTRAKSI)
    # skor rumus -> label lewat persentil 33% dan 67%
    skor = sum(BOBOT[c] * df[c] for c in BOBOT)
    a, b = skor.quantile(1 / 3), skor.quantile(2 / 3)
    df["label"] = pd.cut(skor, [-float("inf"), a, b, float("inf")], labels=LABELS)
    return df, (round(a, 2), round(b, 2))


# latih model dan evaluasi
def latih(csv_path, tampil=True):
    df, ambang = siapkan_data(csv_path)
    X, y = df[FITUR_MODEL], df["label"].astype(str)
    if tampil:
        print(f"Dataset: {len(df)} baris, ambang skor: rendah <= {ambang[0]}, sedang <= {ambang[1]}")

    # split 80/20, seed 42 (acakan sama dengan program utama, supaya hasilnya bisa dibandingkan)
    idx = list(range(len(df)))
    random.Random(42).shuffle(idx)
    cut = int(len(idx) * 0.8)
    X_latih, X_uji = X.iloc[idx[:cut]], X.iloc[idx[cut:]]
    y_latih, y_uji = y.iloc[idx[:cut]], y.iloc[idx[cut:]]

    # decision tree dengan kriteria entropy (information gain)
    model = DecisionTreeClassifier(criterion="entropy", max_depth=5,
                                   min_samples_leaf=len(X_latih) // 200, random_state=42)
    model.fit(X_latih, y_latih)

    acc_uji = model.score(X_uji, y_uji)
    model.meta = {"ambang": list(ambang), "akurasi_uji": round(acc_uji, 4),
                  "n_latih": len(X_latih), "n_uji": len(X_uji)}
    if not tampil:
        return model

    baseline = y_uji.value_counts(normalize=True).max()
    print(f"\nAkurasi data latih : {100 * model.score(X_latih, y_latih):.2f}%")
    print(f"Akurasi data uji   : {100 * acc_uji:.2f}%")
    print(f"Baseline           : {100 * baseline:.2f}%")
    print(f"Jumlah daun        : {model.get_n_leaves()}")

    print("\nPrecision / Recall / F1:")
    print(classification_report(y_uji, model.predict(X_uji), labels=LABELS, digits=2))
    print("Confusion matrix (baris = aktual, kolom = prediksi):")
    print(pd.DataFrame(confusion_matrix(y_uji, model.predict(X_uji), labels=LABELS),
                       index=LABELS, columns=LABELS))

    print("\nPentingnya fitur:")
    for nama, v in sorted(zip(FITUR_MODEL, model.feature_importances_), key=lambda t: -t[1]):
        print(f"  {nama:<22} {v:.3f}")

    print("\nAturan pohon:")
    print(export_text(model, feature_names=FITUR_MODEL))
    return model


# prediksi
def validasi(nilai):
    # cek input dari UI, hasilnya (data, None) atau (None, pesan error)
    if not isinstance(nilai, dict):
        return None, "Data tidak valid."
    bersih = {}
    for col, nama, satuan, lo, hi, *_ in FITUR:
        if col not in nilai:
            return None, f"'{nama}' belum diisi."
        try:
            v = float(nilai[col])
        except (TypeError, ValueError):
            return None, f"'{nama}' harus berupa angka."
        if not math.isfinite(v) or not lo <= v <= hi:
            return None, f"'{nama}' harus antara {lo} dan {hi}."
        bersih[col] = v
    return bersih, None


def prediksi(model, nilai):
    # 5 isian jadi 3 fitur untuk pohon
    x = [hiburan_efektif(nilai), nilai["study_hours_per_day"], nilai["phone_usage_hours"]]
    t = model.tree_
    # telusuri pohon dari akar sampai daun, langkahnya disimpan untuk " alasan model"
    node, langkah = 0, []
    while t.children_left[node] != -1:
        i, thr = t.feature[node], t.threshold[node]
        kiri = x[i] <= thr
        langkah.append({"col": FITUR_MODEL[i], "nama": NAMA_MODEL[FITUR_MODEL[i]], "satuan": "jam",
                        "nilai": x[i], "op": "<=" if kiri else ">", "thr": round(float(thr), 3)})
        node = t.children_left[node] if kiri else t.children_right[node]
    # sebaran kelas di daun = keyakinan model
    proba = model.predict_proba(pd.DataFrame([x], columns=FITUR_MODEL))[0]
    probs = {l: float(p) for l, p in zip(model.classes_, proba)}
    level = max(probs, key=probs.get)
    return level, langkah, probs[level], int(t.n_node_samples[node]), probs


def buat_saran(level, nilai):
    top = max(KOLOM_DISTRAKSI, key=lambda c: BOBOT[c] * nilai[c])  # penyumbang distraksi terbesar
    teks = SARAN[level].format(top=NAMA_DISTRAKSI[top])
    if nilai["study_hours_per_day"] < 3:
        teks += f" Jam belajarmu baru {nilai['study_hours_per_day']:g} jam per hari; coba tambah porsinya."
    if nilai["phone_usage_hours"] > 8:
        teks += (f" Pemakaian HP {nilai['phone_usage_hours']:g} jam per hari cukup tinggi; "
                 "coba aktifkan batas waktu layar.")
    return teks


# demo dan input manual
def demo(model):
    skenario = [
        ("Mahasiswa fokus", (0.5, 0.5, 0.2, 7, 3)),
        ("Hiburan sedang-sedang saja", (3.5, 3, 2.5, 4, 5)),
        ("Hiburan 8 jam, belajar 1 jam", (3.5, 2.5, 2, 1, 5)),
        ("Hiburan 8 jam, belajar 9 jam", (3.5, 2.5, 2, 9, 5)),
        ("Hampir seharian di hiburan", (7, 5, 5, 2, 10)),
    ]
    for nama, (s, y, g, b, h) in skenario:
        nilai = {"social_media_hours": s, "youtube_hours": y, "gaming_hours": g,
                 "study_hours_per_day": b, "phone_usage_hours": h}
        level, _, yakin, _, _ = prediksi(model, nilai)
        print(f"{nama:<32} -> {level.upper():<7} (keyakinan {100 * yakin:.0f}%, "
              f"hiburan efektif {hiburan_efektif(nilai):.2f} jam)")


def tanya(model):
    print("Isi kebiasaan harianmu (jam per hari):")
    nilai = {c: float(input(f"  {nama}: ")) for c, nama, *_ in FITUR}
    level, langkah, yakin, n, _ = prediksi(model, nilai)
    print(f"\nTingkat distraksi: {level.upper()} (keyakinan {100 * yakin:.0f}% dari {n} data latih)")
    for l in langkah:
        print(f"  - {l['nama']} = {l['nilai']:g} jam {l['op']} {l['thr']:g} jam")


# ui web (memakai ui_distraction_tracker.html yang sama)
def info_payload(model):
    fitur = [{"col": col, "nama": nama, "satuan": satuan, "min": lo, "max": hi,
              "default": default, "step": step,
              "grup": "hiburan" if col in KOLOM_DISTRAKSI else "lain"}
             for col, nama, satuan, lo, hi, default, step in FITUR]
    teks_bobot = ", ".join(f"{NAMA_DISTRAKSI[c]} {BOBOT[c]:g}x" for c in KOLOM_DISTRAKSI)
    return {"app": NAMA_APP, "fitur": fitur, "model": {"app": NAMA_APP, **model.meta},
            "bobot": {c: BOBOT[c] for c in KOLOM_DISTRAKSI}, "bobot_teks": teks_bobot}


def hasil_payload(model, nilai):
    level, langkah, yakin, n, probs = prediksi(model, nilai)
    return {"level": level, "keyakinan": yakin, "n": n, "probs": probs,
            "hiburan_efektif": hiburan_efektif(nilai),
            "saran": buat_saran(level, nilai), "jalur": langkah}


def start_ui(model):
    if not os.path.exists(UI_PATH):
        print(f"[!] File UI tidak ditemukan: {UI_PATH}")
        print(f"    Taruh {os.path.basename(UI_PATH)} di folder yang sama dengan program ini.")
        return

    token = secrets.token_hex(16)
    holder = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):  # matikan log request
            pass

        def _kirim(self, kode, isi, tipe="application/json; charset=utf-8"):
            data = isi if isinstance(isi, bytes) else str(isi).encode("utf-8")
            self.send_response(kode)
            self.send_header("Content-Type", tipe)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, kode, obj):
            self._kirim(kode, json.dumps(obj))

        def _boleh(self):
            # hanya terima dari localhost dan token yang cocok
            host = (self.headers.get("Host") or "").split(":")[0]
            return host in ("127.0.0.1", "localhost") and self.headers.get("x-token") == token

        def do_GET(self):
            path = urllib.parse.urlparse(self.path).path
            if path in ("/", "/index.html"):
                host = (self.headers.get("Host") or "").split(":")[0]
                if host not in ("127.0.0.1", "localhost"):
                    return self._json(403, {"error": "ditolak"})
                with open(UI_PATH, encoding="utf-8") as fh:
                    html = fh.read().replace("__TOKEN__", token)
                return self._kirim(200, html, "text/html; charset=utf-8")
            if not self._boleh():
                return self._json(403, {"error": "ditolak"})
            if path == "/api/info":
                return self._json(200, info_payload(model))
            if path == "/api/ping":
                return self._json(200, {"ok": True})
            self._json(404, {"error": "tidak ditemukan"})

        def do_POST(self):
            path = urllib.parse.urlparse(self.path).path
            if not self._boleh():
                return self._json(403, {"error": "ditolak"})
            try:
                panjang = min(int(self.headers.get("Content-Length") or 0), 20000)
                body = json.loads(self.rfile.read(panjang) or b"{}")
            except (ValueError, json.JSONDecodeError):
                return self._json(400, {"error": "Permintaan tidak valid."})
            if path == "/api/predict":
                bersih, err = validasi(body.get("values") if isinstance(body, dict) else None)
                if err:
                    return self._json(400, {"error": err})
                return self._json(200, hasil_payload(model, bersih))
            if path == "/api/quit":
                self._json(200, {"ok": True})
                threading.Thread(target=holder["server"].shutdown, daemon=True).start()
                return
            self._json(404, {"error": "tidak ditemukan"})

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    holder["server"] = server
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"=== {NAMA_APP.upper()} (scikit-learn) - UI ===")
    print(f"UI berjalan di {url}")
    print("Browser akan terbuka otomatis. Jika tidak, salin alamat di atas ke browser.")
    print("Tekan Ctrl+C di terminal ini (atau tombol 'Keluar dari program' di UI) untuk berhenti.\n")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print("UI dihentikan.")


def main():
    p = argparse.ArgumentParser(description=f"{NAMA_APP} - versi scikit-learn")
    p.add_argument("command", nargs="?", default="ui", choices=["train", "demo", "predict", "ui"],
                   help="kosongkan untuk membuka UI")
    p.add_argument("--csv", default=CSV_DEFAULT)
    a = p.parse_args()

    if a.command == "train":
        model = latih(a.csv)
        print("\n--- Demo ---")
        demo(model)
    elif a.command == "demo":
        demo(latih(a.csv, tampil=False))
    elif a.command == "predict":
        tanya(latih(a.csv, tampil=False))
    else:
        print("[i] Melatih model...")
        start_ui(latih(a.csv, tampil=False))


if __name__ == "__main__":
    main()
