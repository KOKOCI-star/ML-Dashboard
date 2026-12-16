# BGS BD — ML Workspace

Frontend dashboard untuk proyek Machine Learning: Classification, Clustering, Regression.

## Teknologi
- HTML5
- CSS3
- Vanilla JavaScript
- Chart.js (CDN) untuk visualisasi

## Menjalankan project
1. Ekstrak folder `BGS-BD-ML-Workspace`.
2. Buka folder `frontend` di VS Code.
3. Jalankan `frontend/index.html` menggunakan Live Server.
4. Dashboard akan terbuka pada browser.

## Struktur
```
BGS-BD-ML-Workspace/
├── README.md
└── frontend/
    ├── index.html
    └── assets/
        ├── styles.css
        └── app.js
```

## Catatan integrasi model
Dashboard saat ini merupakan frontend. Untuk mengaktifkan prediksi langsung, siapkan:
- Model `.joblib` / `.pkl` dari setiap notebook.
- Preprocessing pipeline (encoder, scaler, imputasi jika digunakan).
- API backend (misalnya FastAPI/Flask) untuk menerima input dan mengembalikan prediksi.
- File CSV asli untuk Dataset Explorer dan visualisasi data mentah.

Nilai yang belum tersedia dari notebook tidak dibuat-buat. Classification menampilkan rentang akurasi yang terlihat pada eksperimen; detail per skenario menunggu tabel evaluasi lengkap. Distribusi cluster dan koordinat PCA juga menunggu ekspor data asli.
