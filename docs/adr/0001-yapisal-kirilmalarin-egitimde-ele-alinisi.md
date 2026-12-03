# ADR 0001: Yapısal kırılmaların eğitimde ele alınışı

- **Durum:** Kabul edildi
- **Tarih:** 2026-12-03
- **Bağlam fazı:** Faz 3 (Türkiye takvimi ve yapısal kırılmalar)

## Bağlam

Elimizdeki 2016–2026 tüketim geçmişi iki dönemde kendi kurallarına göre
davranıyor; bu dönemlerde yük–hava ilişkisi, hafta içi profili ve tatil
etkileri olağan hâlinden sapıyor:

1. **Pandemi.** Kapanmalar ve kısıtlamalar sanayi ile ticari yükü keserken
   konut yükünü yükseltti; yalnızca seviyeyi değil gün içi şekli de değiştirdi.
2. **6 Şubat 2023 depremleri.** Güneydoğudaki iller yıkım ve göç nedeniyle
   kalıcı olarak talep kaybetti. Bu illerden Gaziantep ve Adana bizim hava
   ağırlıklarımızda yer alıyor.

Bu veriyi olağan gözlem gibi eğitime vermek, modele bir daha
gerçekleşmeyecek bir dünyayı öğretir. Üç seçenek var: **bayrak** eklemek,
**ağırlık düşürmek**, ya da **dışlamak**. Dönemlerin hepsi aynı cinsten
olmadığı için tek bir karar hepsine uymuyor.

Bir de şu teknik kısıt var: tahmin anında bu bayrakların değeri bellidir.
Pandemi bayrağı bugün 0'dır; deprem bayrağı ise 2023 Şubat'tan sonra başlayan
her eğitim penceresinde **sabit 1**'dir. Sabit bir özellik bilgi taşımaz.

## Karar

| Dönem | Süre | Karar | Gerekçe |
|---|---|---|---|
| `covid_full_lockdown` (29.04–17.05.2021) | 19 gün | **Eğitimden dışla** | Kayıttaki en uç talep dönemi. Bayrak olarak tutulsa çok az gözlemden kestirilir; bir gün-öncesi modelin yeniden kullanabileceği hiçbir yapı taşımıyor. Ayrıca Ramazan Bayramı 2021'i içine aldığı için o günlerin tatil etkisi zaten ayrıştırılamıyor. |
| `covid_regime` (16.03.2020–30.06.2021) | ~15,5 ay | **Tut, `is_pandemic` bayrağıyla** | Erken walk-forward katmanları için atılacak kadar küçük bir veri değil. Bayrak dönemin seviye kaymasını üstlenirken hava ve takvim katsayıları gözlemlerden yararlanmayı sürdürür. Tahmin anında 0 olması doğrudur: o rejimde değiliz. |
| `earthquake_acute` (06–19.02.2023) | 14 gün | **Eğitimden dışla** | Bu günlerdeki düşüş davranış değil **arz kesintisi**. Talebi değil şebekenin o anki hâlini ölçüyor. |
| Deprem sonrası kalıcı kayma (20.02.2023→) | açık uçlu | **Bayraksız tut** | Bu artık yeni normal. 2023 Şubat'tan sonra başlayan her eğitim penceresinde bayrak sabit 1 olurdu, yani bilgi taşımazdı; seviye kayması verinin kendisinden öğrenilir. Yalnızca eğitim penceresi 06.02.2023'ü ortadan kesen katmanlar bir ayrımdan yararlanabilirdi, onlarda da akut pencere zaten dışlanmış durumda. |

Ağırlık düşürmeyi hiçbir dönem için seçmedik: dışlanacak kadar kısa olanlar
(33 gün toplam) ağırlıkla uğraşmaya değmiyor, tutulacak kadar uzun olan
pandemi rejiminde ise bayrak zaten seviye kaymasını üstlendiği için ağırlık
ikinci bir serbestlik derecesi eklemekten başka iş yapmaz.

## Sınırların kanıt sınıfı

`breaks.py` her sınırı `sourced` ya da `modelling_choice` olarak işaretler.
Bu ayrım bilerek konuldu: kısıtlamalar aylar boyunca parça parça kaldırıldığı
için pandemi rejiminin **bitiş** tarihi belgelenmiş bir olay değil, bizim
çizdiğimiz sınırdır. Kaynaklı tarihle modelleme tercihini aynı alanda
göstermek, bir yargıyı atıf gibi gösterirdi.

- `covid_regime` başlangıcı 16.03.2020: okulların kapanması — kaynaklı.
- `covid_regime` bitişi 30.06.2021: **modelleme tercihi.**
- `covid_full_lockdown` 29.04–17.05.2021: iki ucu da kaynaklı.
- `earthquake_2023` başlangıcı 06.02.2023: kaynaklı (04:17:35 Mw 7,8 ve
  13:24:49 Mw 7,5 yerel saat).
- `earthquake_2023` bitişi yok: **modelleme tercihi** olarak açık uçlu.

## Sonuçlar

- Eğitimden toplam 33 gün dışlanıyor (19 + 14), yani ~4000 günlük kaydın
  %0,8'i. Kayıp ihmal edilebilir, kazanç ise uç rejimlerin katsayıları
  bozmaması.
- `backtest_start_date` 2023-01-01 olduğu için pandemi dönemi **hiçbir zaman
  test verisinde** değil, yalnızca erken katmanların eğitim verisinde.
- Deprem sınırı test penceresinin içinde kalıyor; bu kasıtlı, çünkü modelin
  kalıcı seviye kaymasına uyum sağlayabildiğini ölçmek istiyoruz.
- Bu karar Faz 5'te ölçümle yeniden sınanacak: pandemi bayrağının ve akut
  pencere dışlamasının metriklere katkısı backtest'te karşılaştırılacak.
  Katkı çıkmazsa karar sadeleştirilecek.

## Alternatifler ve neden seçilmedi

- **Her şeyi dışlamak (2020–2021'i tamamen atmak).** 15,5 ay veri kaybı,
  karşılığında elde edilen tek şey basitlik. Erken katmanların eğitim verisini
  gereksiz yere daraltırdı.
- **Hiçbir şey yapmamak.** Tam kapanma günleri hafta içi ve tatil
  katsayılarını sistematik olarak aşağı çeker; bu, bir daha olmayacak bir
  rejimi kalıcı parametreye yazmak olurdu.
- **Deprem için bayrak eklemek.** Sabit özellik; bilgi taşımadığı gibi
  modelin düzenlileştirmesinde yer işgal ederdi.
