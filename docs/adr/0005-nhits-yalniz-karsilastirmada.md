# ADR 0005: N-HiTS yalnızca geriye dönük karşılaştırmada koşar

- **Durum:** Kabul edildi
- **Tarih:** 2026-12-04
- **Bağlam fazı:** Faz 5 (model karşılaştırması)

## Bağlam

LightGBM yükü **elle kurulmuş gecikmeler** üzerinden görüyor: altı günlük
gecikme, üç yuvarlanan pencere, aynı gün adı ortalaması. Bu özellikler
geçmişin hangi kısmının önemli olduğuna dair bir önsav taşıyor. N-HiTS'e
saatlik serinin kendisi verilip bu yapıyı kendisinin bulması isteniyor; iki
model arasındaki fark, o önsavın gerçekten iş görüp görmediğini söyler.

Ama `neuralforecast` torch'u getiriyor (~2,5 GB). Günlük tahmin işi her sabah
bunu indirirse, iş yavaşlar ve kırılganlaşır.

## Karar

N-HiTS **isteğe bağlı bir ekstra** (`uv sync --extra dl`) ve yalnızca geriye
dönük karşılaştırmada koşar. Günlük canlı iş ve CI tablosal kalır.

Adaptör kütüphanenin kolayına değil, **kapıya** uydurulmuştur:

- Geçmiş `latest_known_instant("consumption", issue_date)` ile kesilir —
  gecikmelerin kurulduğu kesim noktasının aynısı.
- Ufuk kapıdan hesaplanır, varsayılmaz: mevcut yayın biçimlerinde 39 saat.
  Sabit 24, kesim ile hedef günün başlangıcı arasındaki boşluğu ıskalardı.
- Her tahmin kendi geçmişinden tahmin edilir, fold'un eğitim kesiminden
  değil; aksi hâlde ağ kapının izin verdiğinden bir aya kadar daha bayat olurdu.
- Dışsal sıcaklık hem geçmiş hem ufuk saatleri için **gün öncesi tahmindir**.
  Geçmişte gözlem, ufukta tahmin kullanmak, ağı tahmin anında hiç
  karşılaşmayacağı bir ilişkiyle eğitirdi.

Matristeki 22 günlük boşluk için ağa, boşluktan **sonraki kesintisiz dilim**
veriliyor; üç haftalık tüketim uydurmak yerine karşılaştırma penceresi
kısalıyor ve bu söyleniyor.

## Ölçülen sonuç

`reports/headtohead_summary.json`, 2025-01-01 – 2026-12-02, 701 gün, iki modelin de tahmin verdiği saatler:

| | LightGBM | N-HiTS |
|---|---|---|
| MAPE | %2,285 | %3,015 |
| MAE (MWh) | 917 | 1184 |
| Kapsama (nominal %80) | %83,9 | %43,6 |
| Bant (MWh) | 3930 | 1426 |
| Pinball | 318,4 | 463,8 |
| Resmî plana karşı beceri | +%20,2 | -%5,2 |

Tablosal model her eksende kazandı. Kararı pekiştiren asıl bulgu aralıkta: N-HiTS'in bandı nominalin çok altında kapsıyor, yani kötü noktaya olduğundan fazla güveniyor. Bu rakamlar elle yazılmadı; `loadforecast backtest --compare-nhits` ürettiği rapordan alındı.

## Sonuçlar

Olumlu: CI ve günlük iş hafif kalıyor. Karşılaştırma, aynı kapıdan geçen iki
model arasında yapılıyor, yani fark mimariye atfedilebiliyor.

**Açıkça bildirilen sınır:** N-HiTS mütevazı bir adım bütçesiyle koşuyor,
çünkü geriye dönük test onu karşılaştırma penceresinde 24 kez yeniden uyduruyor. Bu, benzer emekle
eğitilmiş iki modelin adil karşılaştırmasıdır; ulaşılabilir en iyi N-HiTS'in
araştırması değil.

`neuralforecast` import'u `fit` içinde; böylece ekstrayı kurmayan bir CI
işinde modül yine içe aktarılabiliyor, uçtan uca test kendini atlıyor, ama
karşılaştırmayı bozabilecek seri ve ufuk testleri koşmaya devam ediyor.
