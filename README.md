# Introduction to Machine Learning with Python

Repositori ini berisi reproduksi kode, catatan teori berbahasa Indonesia, serta ringkasan setiap bab dari buku ***Introduction to Machine Learning with Python: A Guide for Data Scientists*** karya Andreas C. Müller dan Sarah Guido (O'Reilly, 2017).

Seluruh notebook telah disesuaikan agar berjalan tanpa error pada lingkungan **Python 3.10–3.13** dan **`scikit-learn` 1.5/1.6+** di Google Colab (cukup jalankan **Runtime → Restart session and run all**) dengan output angka dan grafik tersimpan di tiap file.

## Daftar Isi Repositori

| Bab | File Notebook | Ringkasan Materi Utama |
| :--- | :--- | :--- |
| **Bab 1** | [Bab_1_Introduction.ipynb](https://www.google.com/search?q=Bab_1_Introduction.ipynb) | Konsep *supervised* vs *unsupervised learning*, pustaka inti Python (`NumPy`, `SciPy` CSR/COO, `matplotlib`, `pandas`), klasifikasi bunga Iris dengan *k-NN*, serta uji stabilitas `random_state` dan nilai $k$. |
| **Bab 2** | [Bab_2_Supervised_Learning.ipynb](https://www.google.com/search?q=Bab_2_Supervised_Learning.ipynb) | Generalisasi (*overfitting* vs *underfitting*), *k-NN*, model linear (*OLS*, *Ridge*, *Lasso*, *LogisticRegression*, *LinearSVC*, *OvR*), *Naive Bayes*, *Decision Trees* (termasuk batas ekstrapolasi regresi RAM), *Random Forests*, *Gradient Boosting*, *Kernelized SVM* + *scaling*, *MLP*, dan estimasi ketidakpastian (`decision_function`, `predict_proba`). |
| **Bab 3** | [Bab_3_Unsupervised_Learning_and_Preprocessing.ipynb](https://www.google.com/search?q=Bab_3_Unsupervised_Learning_and_Preprocessing.ipynb) | Empat jenis *scaler* (`StandardScaler`, `RobustScaler`, `MinMaxScaler`, `Normalizer`), reduksi dimensi (`PCA` + *Eigenfaces*, `NMF`, `t-SNE`), algoritma *clustering* (`KMeans`, *Agglomerative* + *Dendrogram*, `DBSCAN`), serta evaluasi `ARI` vs *Silhouette Score*. |
| **Bab 4** | [Bab_4_Representing_Data_and_Engineering_Features.ipynb](https://www.google.com/search?q=Bab_4_Representing_Data_and_Engineering_Features.ipynb) | *One-Hot Encoding* (`pd.get_dummies`, `OneHotEncoder`, `ColumnTransformer` pada *Adult Census*), *binning* (`KBinsDiscretizer`), fitur interaksi & polinomial (`PolynomialFeatures`), transformasi `log1p`, seleksi fitur otomatis (`SelectPercentile`, `SelectFromModel`, `RFE`), dan studi kasus pengetahuan domain **Citi Bike**. |
| **Bab 5** | [Bab_5_Model_Evaluation_and_Improvement.ipynb](https://www.google.com/search?q=Bab_5_Model_Evaluation_and_Improvement.ipynb) | *Cross-Validation* (`KFold`, `StratifiedKFold`, `LeaveOneOut`, `ShuffleSplit`, `GroupKFold`), *Grid Search* (3-way split, `GridSearchCV` + heatmap, ruang pencarian non-grid, *Nested CV*), metrik kelas tidak seimbang (*Confusion Matrix*, *Precision-Recall*, *ROC-AUC*, *F1* multikelas), dan parameter `scoring`. |
| **Bab 6** | [Bab_6_Algorithm_Chains_and_Pipelines.ipynb](https://www.google.com/search?q=Bab_6_Algorithm_Chains_and_Pipelines.ipynb) | Pembuktian bahaya *information leakage* saat *preprocessing* di luar CV, `Pipeline`, `make_pipeline`, akses `named_steps`, *grid search* parameter *preprocessing* + model (Boston Housing), dan seleksi antar-algoritma (`SVC` vs `RandomForestClassifier`). |
| **Bab 7** | [Bab_7_Working_with_Text_Data.ipynb](https://www.google.com/search?q=Bab_7_Working_with_Text_Data.ipynb) | Pemrosesan ulasan film IMDb, *Bag-of-Words* (`CountVectorizer`), penyaringan `min_df` dan *stopwords*, pembobotan `TfidfVectorizer`, konteks frasa *n-grams*, perbandingan *stemming* vs *lemmatization* (`nltk`), dan *topic modeling* dengan *Latent Dirichlet Allocation* (LDA). |
| **Bab 8** | [Bab_8_Wrapping_Up.ipynb](https://www.google.com/search?q=Bab_8_Wrapping_Up.ipynb) | Perumusan masalah ML & *humans in the loop*, transisi prototipe ke produksi (*A/B testing*), membuat *custom estimator* (`BaseEstimator`, `TransformerMixin`) yang kompatibel dengan `Pipeline` & `GridSearchCV`, serialisasi `joblib`, dan *out-of-core learning* (`SGDClassifier.partial_fit`). |

## Catatan Penyesuaian Kompatibilitas (`scikit-learn` Modern)

Buku asli menggunakan `scikit-learn` 0.18 (2017). Penyesuaian berikut diterapkan agar seluruh kode tetap valid dan bebas error pada `scikit-learn` 1.5/1.6+:

* **Dataset Boston Housing:** `load_boston()` telah dihapus sejak `scikit-learn` 1.2, diganti dengan `fetch_openml(data_id=531)` (dan `PolynomialFeatures(degree=2)` untuk versi *extended*).
* **Nama parameter & metode baru:** `OneHotEncoder(sparse_output=False)` menggantikan `sparse=False`; `get_feature_names_out()` menggantikan `get_feature_names()`; `LatentDirichletAllocation(n_components=10)` menggantikan `n_topics=10`.
* **Konvergensi & default:** `LogisticRegression(max_iter=5000)` dipakai agar solver `lbfgs` konvergen bersih; `cv=3` atau `cv=5` serta `gamma` pada `SVC` ditulis eksplisit.
* **Visualisasi pohon & data otomatis:** Menggunakan `sklearn.tree.plot_tree` (tidak bergantung pada binary sistem Graphviz), serta pengunduhan otomatis `mglearn`, `nltk`, dan arsip IMDb langsung dari dalam sel notebook.

## Cara Menjalankan

### Opsi 1 — Google Colab (Disarankan)

1. Buka file `.ipynb` yang ingin dijalankan dari repositori ini, lalu klik lencana **Open in Colab** (atau buka lewat `colab.research.google.com/github/dwikidias/Introduction-to-Machine-Learning-with-Python`).
2. Klik **Runtime → Restart session and run all**. Sel pertama pada setiap notebook akan memasang `mglearn` (dan `nltk` untuk Bab 7) secara otomatis jika belum tersedia.

### Opsi 2 — Menjalankan secara Lokal

```bash
git clone https://github.com/dwikidias/Introduction-to-Machine-Learning-with-Python.git
cd Introduction-to-Machine-Learning-with-Python
pip install numpy scipy pandas matplotlib scikit-learn mglearn nltk joblib jupyter
jupyter notebook
```

## Referensi

Andreas C. Müller & Sarah Guido (2017). *Introduction to Machine Learning with Python: A Guide for Data Scientists*. O'Reilly Media.
