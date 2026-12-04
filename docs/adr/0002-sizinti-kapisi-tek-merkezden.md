# ADR 0002: Sızıntı kapısı tek merkezden geçer

- **Durum:** Kabul edildi
- **Tarih:** 2026-12-03
- **Bağlam fazı:** Faz 4 (özellik matrisi)

## Bağlam

Bu projenin iddiası model karmaşıklığı değil, mühendislik disiplini. O
iddianın tek bir testi var: tahmin anında bilinemeyecek hiçbir değerin
modele girmemesi. Pratikte sızıntı, kötü niyetten değil, her özelliğin kendi
yerinde "bu değer zaten var" varsayımından doğar.

Kaynakların yayın biçimleri birbirinden farklı:

1. **Yuvarlanan besleme.** Gerçekleşen tüketim, sabit bir gecikmeyle sürekli
   yayımlanır (ölçülen: 1,70 saat).
2. **Günlük parti.** Yük planı, D gününde belirli bir yerel saatte D+1'in
   tamamı için yayımlanır.
3. **Sabit önden tahmin.** Hava tahmini, her koşuda birkaç gün ileriyi verir.

Her özelliğin bu üç biçimden hangisine tabi olduğunu kendi içinde bilmesi,
üç ayrı yerde üç ayrı hata demektir.

## Karar

Tek bir kapı: `features/cutoff.py`. Üç yayın biçimi birer tip
(`RollingFeed`, `DailyBatch`, `FixedLeadForecast`), ve yalnızca sonuncusu
hedef gününe ait değer verebilir. Her özellik bloğu, **okumak üzere olduğu
zaman damgalarını** kapıdan geçirir — girdi çerçevesini değil. Fark önemli:
damgaları geçirmek gecikme aritmetiğinin kendisini sınar.

İhlal `LeakageError` ile durur. Dürüst girdinin **yokluğu** ayrı bir hata
(`FeatureGapError`); ikisini karıştırmak, eksik veriyi sızıntı gibi
raporlayıp gerçek sızıntıyı gürültüye gömerdi.

## Sonuçlar

Olumlu: tek bir yerde doğru olan kural her yerde doğru. Gecikme yeniden
ölçüldüğünde tek bir sabit değişiyor — nitekim ingest'teki yarım saat
koruması da aynı sabiti okuyor, kendi eşiğini uydurmuyor.

**Kabul edilen sınır, açıkça:** kapı bir değerin *ne zaman* yayımlanabilir
olduğunu dayatır, *neyin* ürettiğini değil. ERA5 gerçekleşen sıcaklıklarını
tahmin yuvasına koymak bütün kontrollerden geçer. Bu bir kusur değil, bilinçli
bir sınır: `backtest/leakage_experiment.py` tam da bu açığı kullanarak sızıntının
ne kadar değer taşıdığını ölçüyor. Test geçerdi; o yüzden test değil, rapor.
