# Mikroskop görüntülerinde hücre sayımı

Bu projede, ardışık mikroskop görüntülerindeki hücreler klasik görüntü işleme yöntemleriyle sayılır. Seçilen yöntem, Otsu tabanlı başlangıç yöntemiyle karşılaştırılır.

## Veri seti

[Cell Tracking Challenge — Fluo-N2DH-GOWT1 eğitim arşivi](https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip)

Arşivi `data/Fluo-N2DH-GOWT1.zip` konumuna koyun. Seed **29051**. Veri, 10 geliştirme, 5 doğrulama ve 15 test karesine ayrılır.

## Çalıştırma

Python 3.11 kullanın. Jupyter için proje klasöründe şu komutları çalıştırın.

```bash
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab
```

Jupyter'da `main.ipynb` dosyasının bir kopyasını açın. Colab'da proje klasörüne geçip `%pip install -r requirements.txt` çalıştırın. Hücreleri yukarıdan aşağıya yürütün. Notebook kare seçimini, 28 geliştirme deneyini ve üç adayın doğrulamasını tekrar hesaplar. Kayıtlı bağımsız test tablolarından zamansal grafikleri üretir.

## Nihai yöntem

Parlaklık aralığı genişletilir, görüntü 3×3 konvolüsyonla keskinleştirilir ve Otsu ile maskeye çevrilir. Bağlı bölgeler etiketlenir, 80 pikselden küçük bölgeler elenir ve kalanlar sayılır. E10, doğrulamada **2,2 hücre MAE** ile seçildi.

## Çıktılar

- `artifacts/selected_frames.csv` seçilen kareleri, `artifacts/experiments.csv` deney karşılaştırmalarını gösterir.
- `artifacts/validation_results.csv` adayların sonuçlarını, `artifacts/final_pipeline.json` seçilen yöntemin ayarlarını saklar.
- `artifacts/test_predictions_locked.csv` kilitli tahminleri içerir. `test_results.csv` ve `test_metrics.csv` bağımsız değerlendirmeden sonra oluşur.
- `reports/figures/` işlem aşamalarını, yöntem karşılaştırmalarını ve üç test bloğunun zaman grafiklerini içerir.
Teknik rapor STIX için ayrı PDF dosyasıdır.

## Bağımsız test

Bağımsız değerlendirme 29 Kasım 2026’da tamamlandı. Bu repo, son kodu ve sonuç tablolarını içeren tek commit’lik teslim sürümüdür. Deney sırası, çalışmanın yürütüldüğü repodaki [tahmin kilidi](https://github.com/gurlermertcan/sayisal-goruntu-254327025/commit/3873354) ve [ayrı test sonuçları commit’i](https://github.com/gurlermertcan/sayisal-goruntu-254327025/commit/8858b86) ile belgelenir.

İlk referans erişimi `artifacts/test_evaluation_audit.json` dosyasında kayıtlıdır. Notebook mevcut bağımsız değerlendirme tablolarını kullanır. `artifacts/lock_manifest.json` bu teslim sürümünün dosya özetlerini ve özgün deney kayıtlarının bağlantılarını içerir.
