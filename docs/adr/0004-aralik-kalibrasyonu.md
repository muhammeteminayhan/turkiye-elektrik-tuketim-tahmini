# ADR 0004: Aralık kalibrasyonu fold-dışı artıklarla yapılır

- **Durum:** Kabul edildi
- **Tarih:** 2026-12-04
- **Bağlam fazı:** Faz 5 sonrası kontrol noktası

## Bağlam

P10–P90 bandı gözlemlerin %73,6'sını kapsıyordu; nominal %80. Olasılıksal bir
tahminde bu, iddia edilenden daha emin görünmek demek — yani en tehlikeli
yönde bir hata.

İki makul açıklama ölçüldü ve **ikisi de çürüdü**:

1. *Aralığı p50 + artık kantilleriyle kur.* Test kümesinde hesaplanan bir
   kâhin kurgusu dış boosterları değersiz gösteriyordu, ama kâhin tahmin
   anında yok: aynı foldlarda havuzlanmış %70,7, saat bazlı %65,9, boosterlar
   %73,6.
2. *Daha sık yeniden eğit.* Kadans 30→7 gün: ortalama bayatlık 14,2 günden
   3,0 güne indi, **kapsama kılını kıpırdatmadı** (%75,9 → %75,0).

Gerçek mekanizma takvim mesafesi değil, kalibrasyon kuyruğunun **nereye
komşu** olduğuydu: boosterların erken durdurmayla seçildiği doğrulama
kuyruğunun hemen bitişiğinde, dolayısıyla artıkları iyimser biçimde küçük.

## Karar

Eğitim penceresi zaman sıralı bloklara bölünür; her blok, kendisinden
öncekilerle eğitilmiş bir gölge modelle tahmin edilir; kalibrasyon artıkları
oradan toplanır (`lgbm_calibration_folds = 3`).

İki koruma, **aynı ilkenin iki ucu** — gölge model kalibre edilene benzemeli:

- `lgbm_calibration_min_block_days = 14`: çok ince bloklar reddedilir.
- `lgbm_calibration_min_shadow_fraction = 0.5`: pencerenin yarısından azını
  görmüş gölge modelin artıkları toplanmaz.

Gölge modeller gerçek modelin erken durdurma tur sayısını kullanır. Kullanmadıkları
ilk denemede 600 turun tamamını koşup kapsamayı %84,7'ye taşımışlardı.

## Sonuçlar

Tam pencerede kapsama %73,6 → **%80,5** (nominal %80), MAPE 2,441, pinball
330,2. Bant daha doğru yerde de duruyor: p50'nin altında kalan gözlem oranı
%39,5 → %46,4.

Bedeli: fold başına üç ek uyum. Gölge payı koruması bunu ikiye düşürüyor ve
aynı anda doğruluğu iyileştiriyor, yani net bedel düşünülenden küçük.

**Kapatılmayan açık:** yıllar arası kapsama %74,9 ile %84,3 arasında
yayılıyor. Ortalama nominalde, rejimler değil. Sıradaki kaldıraç sabit
uzunlukta kayan eğitim penceresi; ölçülmediği için iddia edilmiyor.
