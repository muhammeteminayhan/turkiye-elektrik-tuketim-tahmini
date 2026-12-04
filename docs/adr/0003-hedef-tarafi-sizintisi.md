# ADR 0003: Hedef tarafı sızıntısı ayrıca kapatılır

- **Durum:** Kabul edildi
- **Tarih:** 2026-12-03
- **Bağlam fazı:** Faz 5 (model ve geriye dönük test)

## Bağlam

Özellik tarafı kapatıldıktan sonra geriye dönük testin eğitim seçimi hâlâ
sızdırıyordu, ve bu sızıntı ilk bakışta görünmüyor.

Matristeki bir satır D gününde üretilir ama **D+1 ile etiketlenir**. B günü
için eğitim kümesini `issue_date < B` ile seçmek bu yüzden yeterli değil:
D = B−1 satırının etiketi B gününün kendisine ait. Yani model, tahmin etmek
üzere olduğu günün öğleden sonrasını görmüş oluyor.

Bariz filtre doğru görünüyor, ölçtüğümde 15 gerçek satırın sızdığı çıktı.

## Karar

Eğitim satırları da özelliklerle aynı kapıdan geçer
(`backtest/walkforward.trainable_rows`): bir satır ancak **etiketinin ait
olduğu saat** tahmin anında yayımlanmışsa eğitime girer.

```python
cutoff = latest_known_instant("consumption", issue_date, settings)
usable = matrix.loc[(matrix[TS] <= cutoff) & matrix[TARGET_COLUMN].notna()]
```

Ayrı bir eşik ya da ayrı bir kural yok; kapı aynı kapı.

## Sonuçlar

Olumlu: geriye dönük testin "bunu tahmin sabahı yapabilirdim" iddiası artık
hem özellikler hem etiketler için geçerli. Canlı yol (`live/forecast.py`) da
aynı fonksiyonu çağırıyor, yani iki yol aynı kuralı paylaşıyor.

Olumsuz: her fold, en taze bir günlük etiketli veriden mahrum kalıyor. Bu,
ödenmesi gereken doğru bedel.

Bu, projedeki en önemli sızıntıydı — hava sızıntısından açık ara daha
değerliydi; deney hava sızıntısının yalnızca %2 kazandırdığını ölçtü.
Görünmez olması da bundan: bariz filtre doğru görünüyor.
