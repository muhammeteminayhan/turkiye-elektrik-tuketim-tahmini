# Kararlar Günlüğü

Bu dosya, proje boyunca alınan ve ayrı bir ADR'ı hak etmeyecek kadar küçük
olan ama yine de gerekçelendirilmesi gereken kararları tutar. Büyük mimari
kararlar `docs/adr/` altındadır.

Her kayıt şu soruya cevap verir: *neden böyle, alternatifi neydi?*

---

## Faz 0 — Başlangıç kararları

| Karar | Seçim | Gerekçe |
|---|---|---|
| GitHub reposu | `muhammeteminayhan/turkiye-elektrik-tuketim-tahmini`, **public** | `gh auth status` çıktısında tek hesap vardı, organizasyon yok. Public olması canlı skor tablosunun ve CI rozetlerinin dışarıdan doğrulanabilmesi için gerekli; ayrıca public repolarda Actions dakikası sınırsız. |
| Veri başlangıcı | `2016-01-01` | Mart 2016'daki yaz saati geçişini (23 saatlik gün) ve Eylül 2016'daki kalıcı UTC+3'e geçişi kapsıyor, böylece saat dilimi mantığı sentetik veriyle değil gerçek veriyle test edilebiliyor. 2020 pandemi ve 2023 deprem kırılmalarının ikisi de pencerede. 2015 bir 25 saatlik gün daha eklerdi ama çekme süresini uzatıyordu. |
| Canlı çalıştırma | GitHub Actions (zamanlanmış) | Ücretsiz, dışarıdan görünür ve sonuçları repoya commit'leyerek denetlenebilir bir iz bırakıyor. |
| Derin öğrenme | N-HiTS dahil (`neuralforecast`) | "Klasik gradient boosting vs. derin öğrenme" karşılaştırması projenin metodoloji değerini artırıyor ve CPU'da çalışabiliyor. |
| Lisans | MIT | En kısa ve en yaygın izin verici lisans. |
| README dili | Türkçe + en üstte İngilizce özet | Ana hedef kitle Türkçe; İngilizce özet projeyi Türkçe bilmeyen okuyucuya da açıyor. |

Lisanstaki telif sahibi adı olarak GitHub kullanıcı adı (`muhammeteminayhan`)
yazıldı. Yasal ad varsayımında bulunulmadı; `LICENSE` dosyasından elle
değiştirilebilir.

---

## Faz 1 — Araç ve iskelet kararları

### Python 3.12, sistemde 3.13 kurulu olmasına rağmen

Sistemde Python 3.13.12 var ama proje `requires-python = ">=3.12,<3.13"`.
Sebep: `torch` ve `neuralforecast` tekerleklerinin 3.12 için olgunluğu daha
yüksek. `uv` 3.12'yi kendi indirip yönettiği için sistem Python'una hiç
dokunulmuyor. Alternatif (3.13'te ilerlemek) derin öğrenme adımında kurulum
riski taşıyordu.

### pandas 3.x

Çözümleme `pandas 3.1.2` getirdi. Bu büyük sürüm; varsayılan string dtype'ı
ve copy-on-write davranışı 2.x'ten farklı. Kod bilinçli olarak 3.x uyumlu
yazılıyor: `inplace` kullanılmıyor, zincirli atama yapılmıyor. Sürümü 2.x'e
sabitlemek yerine ileriye uyumlu kod yazmak tercih edildi.

### Grafik kütüphanesi: matplotlib (plotly değil)

GitHub README'si yalnızca statik görsel gösterebiliyor; plotly'nin interaktif
HTML çıktısı README içinde render edilmiyor. Grafikler README'nin ana kanıtı
olduğu için statik PNG üreten matplotlib seçildi.

### `torch` CPU-only indeksten

`[tool.uv.sources]` ile `torch`, PyTorch'un CPU indeksine yönlendirildi.
Varsayılan Linux tekerleği ~2.5 GB CUDA yükü getiriyor; bu proje GPU
kullanmıyor ve o yük CI süresine hâkim olurdu.

### `neuralforecast` opsiyonel `dl` ekstrası olarak

CI ve günlük tahmin işi torch'a ihtiyaç duymuyor (üretim tahmini LightGBM
ile de üretilebilir). Ekstra olarak ayrılması CI'ı hızlı, Docker imajını
küçük tutuyor. Yerelde `uv sync --extra dl` ile kurulur.

### `Makefile` içinde `clean` hedefi platformdan bağımsız

Birincil geliştirme ortamı Windows olduğu için POSIX'e özgü silme
komutları yerine gömülü bir Python tek satırı kullanıldı. `make clean` hem
Git Bash'te hem WSL'de hem Linux CI'da aynı davranıyor.

### `src/loadforecast/calendar/` alt paketi stdlib `calendar`'ı gölgelemiyor

Python 3'te importlar mutlak olduğundan bu dizin yalnızca
`loadforecast.calendar` olarak erişilebilir; üçüncü parti kodun `import
calendar` çağrısı stdlib'e gider. Dizin adı istendiği gibi korundu.

### `.gitignore`: `data/` yerine `/data/*`

Git bir dizini tamamen hariç tuttuğunda içine hiç inmez, bu yüzden
`data/` + `!data/reference/` kombinasyonu çalışmazdı. `/data/*` +
`!/data/reference/` ile ham veri hariç tutulurken referans tabloları
(tatil takvimi, il ağırlıkları) commit'lenebiliyor.

---

## Faz 2 — Veri kaynağı kararları

### EPİAŞ erişimi `eptr2` üzerinden

`eptr2` 1.4.1 TGT'yi önbelleğe alıp yeniden kullanıyor (`recycle_tgt=True`),
böylece 2 saatlik TGT ömrü içinde gereksiz kimlik doğrulama çağrısı
yapılmıyor — EPİAŞ'ın kısıtlama riski azalıyor. Uç nokta yolları ve DTO
alan adları ayrıca `swagger.json` (v1.20.1) üzerinden bağımsız olarak
doğrulandı; hiçbiri hafızadan yazılmadı.

Doğrulanan çağrılar (`eptr2` anahtarı → EPİAŞ yolu):

| Anahtar | Yol | Zorunlu parametre | Dönen alanlar |
|---|---|---|---|
| `rt-cons` | `/v1/consumption/data/realtime-consumption` | `start_date`, `end_date` | `date`, `time`, `consumption` (MWh) |
| `load-plan` | `/v1/consumption/data/load-estimation-plan` | `start_date`, `end_date` | `date`, `time`, `lep` (MWh) |
| `mcp` | `/v1/markets/dam/data/mcp` | `start_date`, `end_date` | `date`, `hour`, `price`, `priceUsd`, `priceEur` |
| `smp` | `/v1/markets/bpm/data/system-marginal-price` | `start_date`, `end_date` | `date`, `hour`, `systemMarginalPrice` |
| `percentage-consumption-info` | `/v1/consumption/data/percentage-consumption-info` | `period`, `province_id` | il bazlı `generalTotal`, `consumptionRatioBasedOnProvince` |
| `province-list` | `/v1/main/province-list` | — | il listesi |

### Resmi benchmark `load-plan`, `long-term-demand-forecast` değil

Swagger'da iki aday vardı. `demand-forecast` uç noktası **yıllık** uzun
vadeli talep tahmini döndürüyor (`year`, `low`, `base`, `high`) — gün öncesi
kıyaslaması için kullanılamaz. `eptr2` de bu uç noktayı
`long-term-demand-forecast` olarak adlandırarak bunu teyit ediyor. Gün öncesi
benchmark'ı `load-plan` ("Bir sonraki gün için yapılan saatlik talep
miktarıdır").

### İstek başına tarih aralığı: 365 günlük parçalar

EPİAŞ dokümanında ve `swagger.json` içinde **istek başına tarih aralığı
limiti veya rate limit belgelenmiş değil** (arandı, bulunamadı; yanıt
tablolarında HTTP 429 da yok). Belgelenmemiş bir üst sınıra yakalanmamak için
istekler 365 günlük parçalara bölünüyor ve çağrılar arasına asgari gecikme
konuyor (`epias_chunk_days`, `epias_min_interval_s`). Bu, kanıtlanmış bir
limit değil savunmacı bir varsayımdır.

### Tekrarlayan saat satırları beklenen bir hata modu

`eptr2`'nin kendi docstring'i EPİAŞ'ın bazı serilerde (örnek olarak
`mcp-smp-imb`) aynı saati iki kez döndürdüğünü belgeliyor. Bu yüzden
tekrarlayan zaman damgası, veri kalitesi kontrollerinde opsiyonel bir uyarı
değil, her seri için ölçülen ve raporlanan bir metrik.

### Sıcaklık ağırlıkları EPİAŞ'tan, TÜİK nüfusundan değil

`percentage-consumption-info` gerçek il bazlı tüketim verisi veriyor. Nüfus
yerine gerçek tüketim payı kullanmak, sanayi yoğun illerin (Kocaeli gibi)
ağırlığını doğru yansıtıyor. EPİAŞ il listesinde İstanbul `İSTANBUL-ASYA` ve
`İSTANBUL-AVRUPA` olarak ikiye bölünmüş; tek bir hava durumu noktası
kullanıldığı için bu iki satırın payları toplanıyor (birlikte ülkenin en
büyük bloğu, ~%21).

Servis `province_id` olmadan çağrıldığında tüm illeri tek yanıtta döndürüyor;
`province_id` göndermek gereksiz (kimlikler 10, 20, 30… şeklinde, `1` boş
dönüyor).

### İl seçimi ölçüme dayalı: 11 nokta, ulusal tüketimin %59,13'ü

İl listesi tahminle değil ölçülen tüketim paylarıyla belirlendi. Ölçüm
**TEKİRDAĞ**'ı (%2,36) ulusal ilk ona soktu — brief'in örnek listesindeki
Mersin ve Gaziantep'in üstünde. Tekirdağ eklendi; Mersin ve Gaziantep yine
korundu, çünkü güneydoğu ve doğu Akdeniz iklimsel olarak Marmara kümesinden
belirgin biçimde farklı ve örneklemenin amacı tam olarak bu çeşitlilik.
Sonuç: 11 hava durumu noktası, ulusal tüketimin **%59,13'ü**.

### `percentage-consumption-info` olduğu gibi kullanılamaz (kritik)

2016-01 ile 2026-10 arasındaki **her aylık dönem tek tek ölçüldü** ve servis
dört ayrı rejim gösterdi:

| Dönem | Durum |
|---|---|
| 2016-01 → 2018-09 | Boş; servis hiç satır döndürmüyor |
| 2018-10 → 2018-12 | Yalnızca 10–11 il, biri (VAN) ~%50 |
| 2019 | 34–51 il, İstanbul-Avrupa %29–40 — kapsama eksik |
| **2020-03 → 2021-02** | **Bozuk**: altı güneydoğu ili yüz kat fazla değer bildiriyor; ŞANLIURFA tek başına ülkenin %32–50'si olarak görünüyor |
| 2021-03 → 2026-10 | Sağlam: ~80 il, İstanbul-Avrupa %12–18, aylık toplam 12–21 TWh |

`consumptionRatioBasedOnProvince` kolonu kurtarıcı değil: her dönemde tam
%100'e topluyor çünkü `generalTotal` ne derse onu normalize ediyor — bozuk
aylarda Şanlıurfa'yı sadakatle "ülkenin yarısı" olarak raporluyor. İki
kolondan birine güvenmek, tek bir güneydoğu ilinin hâkim olduğu bir "Türkiye
sıcaklığı" serisi üretir ve bütün hava feature'larını sessizce zehirlerdi.

Bu yüzden her dönem üç makullük kapısından geçiriliyor (hepsi `config.py`'de
ayarlanabilir): en az 60 il bildirilmiş olmalı, ulusal aylık toplam 5–40 TWh
bandında olmalı, ve hiçbir il ulusal toplamın %25'ini aşmamalı. Reddedilen
dönemler sessizce ortalamaya katılmıyor, `WeightsResult.rejected_periods`
içinde gerekçesiyle raporlanıyor.

Ağırlık penceresi bu yüzden **2021-03 … 2022-12** (22 sağlam dönem): hem
bozuk bloğun dışında, hem de backtest başlangıcından (2023-01-01) tamamen
önce. Her dönem kendi içinde paya normalize edilip sonra ortalanıyor, böylece
toplamı şişmiş bir ay ağırlıklara hâkim olamıyor.

Not: 2024'ten sonra bildirilen il sayısı düşüyor (82 → 2026-10'da 51).
Göreli paylar kararlı kalıyor, ama bu düşüş `weights_min_provinces` eşiğinin
ileride gevşetilmesini gerektirebilir.

### `eptr2` ortam değişkeni adları projeyle uyuşmuyor

`eptr2` kendi dotenv okumasında `EPTR_USERNAME` / `EPTR_PASSWORD` arıyor;
proje ise `EPIAS_USERNAME` / `EPIAS_PASSWORD` kullanıyor (brief'te,
`.env.example`'da ve GitHub secret'larında bu adlar geçiyor). Kütüphanenin
dotenv okuması `use_dotenv=False` ile kapatıldı ve kimlik bilgileri
`config.py`'deki tek kaynaktan açıkça geçiriliyor.

### TGT önbelleği repo kökünden çıkarıldı (güvenlik)

`eptr2` TGT oturum biletini `tgt_path` dizinine `.eptr2-tgt` olarak yazıyor
ve bu parametrenin varsayılanı `"."` — yani proje kökü. İlk çalıştırmada
dosya gerçekten oraya düştü ve `git add -A` ile stage'e girdi; commit'i
yalnızca pre-commit kancası durdurdu. `detect-private-key` bunu yakalamıyor,
çünkü TGT bir anahtar formatı değil. Kalıcı çözüm: `tgt_path` git tarafından
yok sayılan `.cache/` dizinine yönlendirildi ve `.eptr2-tgt` ile `.cache/`
`.gitignore`'a eklendi. Bilet kısa ömürlü (2 saat) olsa da bir kimlik
artefaktıdır ve repoya hiç yaklaşmamalı.

### Hava durumu: üç ürün, ikisi sızıntılı

Brief "arşivlenmiş tahmin hava verisi" için Historical Forecast API'yi
öneriyordu. Dokümanı okunduğunda bu API'nin gün öncesi tahmini **olmadığı**
ortaya çıktı: her model koşusunun ilk saatleri birbirine eklenerek üretiliyor,
"gerçek ölçümlerle başlatıldığı için fiili koşulları yakından izliyor" ve
doküman açıkça "ufka özgü sorular için uygun değildir" diyor. Yani bu ürünle
kurulan bir feature seti, sızıntıyı önlediğimizi sanırken önlemiyor olurdu.

Doğru araç **Previous Runs API**: `_previous_dayN` ekiyle, dokümanın kendi
tanımıyla "geçerlilik anından N×24 saat önce tahmin edilen değer".

**Neden gün 2, gün 1 değil?** Tahmin anı D günü 10:00, hedef D+1'in 24 saati.
`_previous_day1` her geçerlilik anından 24 saat öncesi: D+1 00:00 için D
00:00 (sorun yok), ama D+1 23:00 için D 23:00 — kesme noktasından **13 saat
sonra**, yani akşam saatlerinde sızıntı. `_previous_day2` her geçerlilik
anından 48 saat öncesi, yani en geç D-1 23:00: 24 hedef saatin tamamı için
kesme noktasından güvenli biçimde önce.

Single Runs API (`run=` ile tam koşu seçimi) metodolojik olarak en kusursuzu
olurdu ama kapsamı çok kısa (ECMWF IFS HRES Mart 2024'ten, diğerleri Nisan
2026'dan), bu yüzden kullanılmadı.

**Ölçülen kapsam** (günlük istekle, İstanbul):

| Ürün / değişken | Başlangıç | Not |
|---|---|---|
| `archive` (ERA5), dört değişken | 2016-01-01 ve öncesi | 5 gün yayım gecikmesi |
| `analysis` (stitched), dört değişken | ≥ 2021-01-01 | Dokümanın "~2022" iddiasından erken |
| `forecast` sıcaklık (`_previous_day2`) | **2021-03-25** | Doküman 2021-03-23 diyordu; gerçek 25'i |
| `forecast` nem/bulut/radyasyon | **2024-01-21** | 2024-01-20 yarım (12/24) |
| `forecast` **boşluk** | **2023-12-30 → 2024-01-19** | 21 gün, sıcaklık dahil tamamen boş |

Bu asimetri Kontrol Noktası 1'in temel kararı: sızıntısız dört değişkenli
hava seti yalnızca 2024-01-21'den itibaren mümkün.

### Open-Meteo istekleri bir gün taşmalı

`timezone=UTC` ile Open-Meteo **UTC gününün** 24 saatini döndürüyor; Türkiye
yerel günü ise iki UTC gününe yayılıyor (DST döneminde 23 veya 25 saate).
İlk uygulama bu yüzden kenar saatleri kaybediyordu. İstek her iki yandan bir
gün genişletiliyor, sonra yerel gün penceresine filtreleniyor.

## Faz 3 — Takvim ve yapısal kırılma kararları

### `holidays` kütüphanesi arife yarım günlerini zaten kapsıyor

Brief "arife yarım günlerini kapsayıp kapsamadığını kontrol et, eksikleri
tamamla" diyordu. Kontrol edildi: `holidays` 0.110'un Türkiye varlığı
`supported_categories = ('half_day', 'public')` sunuyor ve `half_day`
kategorisi arifeleri `"Ramazan Bayramı (saat 13.00'ten)"` biçiminde
veriyor — Ramazan, Kurban ve Cumhuriyet Bayramı arifeleri dâhil. Dini bayram
tarihleri 2016–2027 boyunca doğru kayıyor. Dolayısıyla arifeler elle
tamamlanmadı; `CATEGORIES` sabiti iki kategoriyi birlikte istiyor.

Bu önemli bir tuzak: `half_day` istenmezse arifeler takvimde hiç görünmez ve
Türkiye yük modellerinin sık yaptığı hata tam budur.

### İdari izinlerin gerçek kaynağı Resmî Gazete değil

Brief bu günlerin "Resmî Gazete'de yayımlanan Cumhurbaşkanlığı genelgeleri"
ile doğrulanmasını istiyordu. Araştırma farklı bir gerçek gösterdi: idari
izinler çoğunlukla **Cumhurbaşkanlığı İdari İşler Başkanlığı'nın kamu
kurumlarına gönderdiği yazı** ya da Kabine sonrası açıklama ile veriliyor
(2024 Ramazan izni Metin Kıratlı imzalı yazıyla duyurulmuştu). Resmî
Gazete'de genelge olarak çıkanlar da var (2021/13), ama bunlar gruba özel
izinler. Bu yüzden `source_url` alanına, tarihi açıkça yazan en güvenilir
sayfa kaydedildi ve kaynak türü bu notla belgelendi.

### Aday günler veriden çıkarıldı, takvime kaynaktan girdi

On bir yıl boyunca Resmî Gazete arşivini kör taramak ölçeklenmiyordu. Bunun
yerine elimizdeki saatlik tüketim adayları önerdi: iki sinyal hesaplandı —
**seviye** (günlük toplam / yakındaki aynı hafta günü medyanı) ve **rampa**
(09–17 ortalaması / 02–05 ortalaması). Rampa şart: yalnız seviye kullanılırsa
ılık hava günleri de tatil gibi görünüyor.

Dedektör kendini doğruladı; en güçlü 16 adayın 14'ü kütüphanenin zaten
bildiği arife yarım günleriydi.

**Ölçülmüş kör nokta:** rampa sinyali bayram *öncesi* izinleri iyi yakalıyor,
bayram *sonrası* izinleri sistematik olarak kaçırıyor. İlan edilmiş 2–4 Nisan
2025 izinlerinde seviye düşüyor (0,87 / 0,95 / 0,95) ama rampa 1'in üstüne
çıkıyor (1,19 / 1,06 / 1,04): bayram sonrası günlerde sanayi gece yükü hâlâ
kapalı, gündüz kısmen canlanıyor, yani gündüz/gece oranı artıyor. Bu yüzden
dedektör bir araştırma aracı sayıldı, kaynak değil; takvim resmi duyurulardan
yıl yıl kuruldu.

### İki kanıt sınıfı ayrı tutuldu

`administrative.py` iki sınıf tanımlıyor ve ayrımı `name` alanına yazıyor:

- **EXPLICIT** — kaynak takvim tarihini kendisi yazıyor
  (2019-06-07, 2021-05-10/11, 2022-07-13/14, 2023-06-26, 2024-04-08,
  2026-05-25).
- **DERIVED** — kaynak kuralı ve bayram tarihlerini veriyor, izin tarihlerini
  yazmıyor ("bayramı takip eden 3 günlük süreyi de idari izin kapsamına
  aldık", bayram 30 Mart–1 Nisan). Tarih aritmetikle çıkıyor, varsayımla
  değil (2024-06-20/21 ve 2025-04-02/03/04). Beşinin hepsi ayrıca ölçülen
  tüketimle sınandı; her biri ülke çapında tatilin ürettiği hafta içi
  düşüşünü gösteriyor.

Toplam 13 doğrulanmış idari izin günü takvime girdi.

### Gruba özel idari izinler takvime girmedi

2020 ve 2021 genelgelerinin çoğu hamile, kronik hastalığı olan ve 60 yaş üstü
personeli kapsıyor. Bunlar kişileri mazur görüyor ama iş yerlerini
kapatmıyor; genel tatilin yaptığı gibi ulusal yükü hareket ettirmiyorlar.
Takvime koymak, olmayan bir tatil etkisi tanımlamak olurdu. Pandemi
kısıtlamaları yapısal kırılma olarak ele alındı (bkz. ADR 0001).

### Doğrulanamayan günler eklenmedi

Brief'in kuralı uygulandı: kaynağı bulunamayan aday takvime girmiyor.
Dışarıda bırakılanlar:

- **2016, 2017, 2018 köprü günleri.** 2017 için "10 günlük idari izin"
  iddiasına rastlandı ama tarihleri yazan bir sayfa doğrulanamadı.
  2018-08-20 zaten kütüphanenin arife yarım günü.
- **2019 Kurban.** Kaynaklar 9 güne çıkarılmadığını söylüyor.
- **2022 Ramazan.** Doğrulama bulunamadı.
- **2021-07-19.** Kaynaklar yarım gün mü tam gün mü konusunda çelişiyor;
  çelişkili kanıtla kütüphanenin yarım gün değeri ezilmedi.
- **Yılbaşı akşamları** (2018-12-31, 2021-12-31, 2023-12-29). Veride tutarlı
  düşüş var ama resmi izin bulunamadı; fiilî yavaşlama resmi tatil değil.
- **2023-04-17/18/19.** Muhtemelen Ramazan ayı etkisi; duyuru bulunamadı.

### Ramazan ayı özelliği — ölçümle bulundu

Bayramdan uzak anomali kümelerinin 2022–2025'te hepsi Ramazan ayı
dönemlerine düştü (2025: 1–30 Mart, 2024: 11 Mart–9 Nisan, 2023: 23 Mart–20
Nisan, 2022: 2 Nisan–1 Mayıs). Yani bayram tatilinden bağımsız olarak orucun
kendisi iş günü rampasını bastırıyor. Bu yüzden `is_ramadan` tek bir sütun
olarak eklendi.

Pencere yeni bağımlılık eklemeden türetiliyor: Ramazan Bayramı'nın ilk günü
1 Şevval olduğundan ondan önceki ay Ramazan'dır. `hijridate` kurmak yerine
kütüphanenin bayram tarihinden 30 gün geriye sayılıyor. Maliyet başlangıçta
±1 günlük hata (kameri ay 29 veya 30 gün); bu yüzden özellik bir **ay
işareti**, gün indeksi değil. Türetilen 2024 penceresi (11 Mart–9 Nisan)
gerçeğiyle birebir örtüşüyor.

### Yapısal kırılmalarda sınırın kanıt sınıfı alan olarak tutuldu

`breaks.py` her sınırı `sourced` ya da `modelling_choice` olarak işaretliyor.
Pandemi rejiminin bitişi belgelenmiş bir olay değil; kısıtlamalar aylar
boyunca parça parça kaldırıldı. Kaynaklı tarihle modelleme tercihini aynı
alanda göstermek, bir yargıyı atıf gibi gösterirdi. Eğitimdeki ele alınış
(bayrak / ağırlık / dışlama) ADR 0001'de gerekçelendirildi.

Deprem kırılması bilerek **açık uçlu**: etkilenen illerdeki talep kaybı kısmen
kalıcı, yani bu bir seviye kayması, sonu olan bir epizot değil. Akut ilk 14
gün ayrı bayrakla ayrıldı, çünkü o günlerdeki düşüş davranış değil arz
kesintisi.

### Open-Meteo istek sınırları ölçüldü (Faz 2 düzeltmeleri)

Tarihsel çekim sırasında üç kusur çıktı ve API'nin kendi hata gövdesinden
ölçülerek düzeltildi (`{"error": true, "reason": "..."}` tam pencereyi
veriyor):

- **Arşiv gelecek tarih kabul etmiyor.** `start_date`/`end_date` izinli
  aralığı `1940-01-01 .. bugün`; yerel-gün dolgusunun eklediği +1 gün 400
  veriyordu. `accepts_future_end_date` alanı ve UTC'de kelepçe eklendi —
  İstanbul tarihi UTC'den her gece üç saat ileride olabildiği için kelepçe
  kasten UTC'de.
- **İki tahmin ürününün alt sınırı tam olarak 2016-01-01**, yani projenin
  veri başlangıcı; −1 günlük dolgu 2015-12-31 istiyordu. `earliest_date`
  alanı eklendi. Bedeli: ilk yerel günün öndeki UTC saatleri eksik kalıyor,
  bu kalite raporunda ölçülüyor.
- **429 kalıcı hata sanılmıştı.** 4xx'i topluca "yeniden denemeye değmez"
  saymak 429'u da kapsıyordu; oysa API açıkça "bir dakika sonra deneyin"
  diyor. `RETRYABLE_STATUS = {408, 429}` ayrıldı ve bekleme bir dakikalık
  bütçeyi aşacak kadar uzatıldı (5s→120s).

Ayrıca Open-Meteo çağrıları **ağırlıklı** sayıyor (yaklaşık gün × değişken /
24): 366 günlük 4 değişkenli bir istek ≈ 61 birim, 11 ilin bir yıllık parçası
≈ 670 birim, yani dakikalık 600 birim bütçesini tek parçada aşıyor.
`openmeteo_min_interval_s` 0,25'ten **6,0** saniyeye çıkarıldı; günlük
üretim koşusu üç gün istediği için sınırın yanından geçmiyor.

### Hava verisi parça başına yazılıyor

`ingest_weather` tüm parçaları toplayıp sonunda bir kez yazıyordu. Son parça
reddedilince 121 isteğin tamamı çöpe gitti. Artık her parça indiği gibi
yazılıyor; `(ts_utc, province)` üzerinde birleştiği için yarım kalan çekim
tekrarlanmıyor, kaldığı yerden sürüyor. Arşiv ürünü bu düzeltmeden sonra
571.560 satır olarak tamamlandı (2016-01-01…2026-12-03, 66 istek, tek 429
yok).

## Faz 3 sonu — veri doğrulama bulguları

Bu bölümdeki sayıların tamamı `reports/data_quality.json` ve depodaki veriden
ölçüldü.

### EPİAŞ verisi beklenenden temiz çıktı

Dört seri de 2016-01-01'den bugüne kesintisiz; eksiklik oranları %0,03'ün
altında. Tüketimde 95.749 satırda **tek** boş değer var ve o da anlamlı:
2016-03-27 00:00 UTC, yani DST geçiş gününde EPİAŞ'ın 0,00 MWh olarak
döndürdüğü saat. `zero_is_missing` kuralı onu sessizce gerçek sıfır saymak
yerine NaN'a çevirmiş — kuralın varlık sebebi tam buydu.

Pencere boyunca **tek düzensiz yerel gün** 2016-03-27 (23 saat) ve depodaki
satır sayısı da 23. Türkiye Eylül 2016'dan itibaren kalıcı UTC+3'e geçtiği
için sonbahar geri dönüşü hiç yaşanmadı; bu yüzden 11 yılda tek geçiş günü
var ve doğru işlenmiş durumda.

Fiyatlardaki sıfırlar gerçek: MCP'de 656 saat (%0,685), SMP'de 2.590 saat
(%2,705). Yıllara dağılımı (2026'da MCP için 413 saat) yenilenebilir payının
artışıyla tutarlı. Bunlar eksik veri değil, bu yüzden fiyat serilerinde
`zero_is_missing` kapalı.

### EPİAŞ'ta 2026-05-12 için resmi tahmin yok

`load_plan`'daki tek boşluk 24 saatin tamamını kapsıyor: 2026-05-12. Bunun
çekim hatası olup olmadığı doğrulandı — 2026-05-10..14 için taze bir istek
96 satır döndürüyor ve 10, 11, 13, 14 Mayıs'ı veriyor, 12 Mayıs'ı hiç
vermiyor. Yani **EPİAŞ yayın boşluğu**, bizim tarafta kayıp değil.

Sonucu: o gün için resmi tahmin kıyası (skill score vs official) yapılamaz.
Bu günün karşılaştırmadan açıkça çıkarılması gerekiyor; sessiz bir `join`
onu ya düşürür ya da daha kötüsü hizalamayı kaydırır. Modelin kendi
metrikleri için gün kullanılabilir durumda.

### Hava–yük bütünleşmesi doğrulandı

11 ilin ağırlıklı ulusal sıcaklığı (ağırlıklar toplamı 1,000001) tüketimle
birleştirildiğinde beklenen **U biçimli** ilişki çıkıyor:

| Ortalama günlük sıcaklık | Ortalama günlük yük (MWh) | Gün |
|---|---|---|
| −10…0 °C | 855.326 | 25 |
| 0…5 °C | 886.029 | 222 |
| 5…10 °C | 867.926 | 786 |
| 10…15 °C | 820.644 | 836 |
| **15…20 °C** | **798.239** | 728 |
| 20…25 °C | 848.160 | 707 |
| 25…30 °C | 978.659 | 680 |
| 30…40 °C | 1.213.395 | 6 |

Minimum 15–20 °C bandında; iki yöne de tırmanıyor. Ağırlıklar ve birleştirme
uçtan uca çalışıyor.

### Ölçülmüş bulgu: soğutma yükü sürüyor, ısınma sürmüyor

Derece-saat korelasyonları simetrik değil ve bu özellik tasarımını doğrudan
etkiliyor:

- **CDD–yük:** tüm veride +0,465; yalnız yaz aylarında (Haz-Tem-Ağu) **+0,579**.
  Yıl içi değerler 2023'ten itibaren +0,63…+0,70'e çıkıyor.
- **HDD–yük:** tüm veride **−0,061**. Bu bir eğilim karıştırması değil: her
  yıl ayrı hesaplandığında da −0,22…+0,11 arasında geziniyor ve yalnız kış
  aylarına (Ara-Oca-Şub) indirgendiğinde bile sadece **+0,072**.

Yani kış seviyesi yüksek olmasına rağmen (886k vs 798k MWh) kış *içindeki*
sıcaklık değişimi elektrik yükünü pek oynatmıyor. Kış/ilkbahar seviye farkı
sıcaklıktan çok mevsimsellikten ve gün uzunluğundan geliyor gibi görünüyor.

**Yorum (hipotez, ölçüm değil):** Türkiye'de ısınma ağırlıklı olarak doğal
gaz ile yapıldığı için soğuk hava elektrik değil gaz talebini sürüyor;
soğutma ise elektrikli. Bu açıklama doğrulanmadı, yalnızca ölçümle uyumlu.

**Faz 4 için sonuçları:**

1. HDD, CDD'nin simetriği olarak ele alınmayacak. Doğrusal bir ısınma
   katsayısı neredeyse hiçbir şey açıklamıyor.
2. Sıcaklık yanıtı doğrusal olmayan biçimde modellenecek; LightGBM'in kendi
   bölmeleri bunu bulabilir, ama HDD/CDD'yi "doğrulanmış güçlü sürücü" diye
   sunmak yanlış olur. HDD korunacak (ağaç modeli doğrusal olmayan yapı
   bulabilir) ama katkısı Faz 5'te ölçülecek.
3. Gün uzunluğu / mevsimsellik özellikleri gerekli: kış seviyesini sıcaklık
   açıklamıyor, o hâlde başka bir şey açıklıyor.

### Örnek veri seti commit'lenmeyecek (yeniden dağıtım koşulu doğrulanamadı)

Brief bu kararı koşullu bağlamıştı: "EPİAŞ verisinin yeniden dağıtım
koşullarını kontrol et; küçük bir örnek veri setini demo için commit'lemek
**mümkün görünüyorsa** [SOR]."

Kontrol edildi, altı adres denendi:

| Adres | Sonuç |
|---|---|
| `seffaflik.epias.com.tr/` | HTTP 200 ama gövde JavaScript ile çiziliyor; yalnızca sayfa başlığı alınabildi |
| `seffaflik.epias.com.tr/.../real-time-consumption` | aynı; metin yok |
| `epias.com.tr/` | 200, okundu; lisans, telif, kullanım koşulu veya yeniden dağıtım ifadesi yok |
| `epias.com.tr/kullanim-kosullari/` | 404 |
| `epias.com.tr/en/terms-of-use/` | 404 |
| `seffaflik.epias.com.tr/transparency/` | iki denemede de zaman aşımı |

Kurumsal sitedeki hukuki bağlantılar yalnızca KVKK aydınlatma metinleri ve
mevzuat dizini; veri lisansı niteliğinde bir sayfa yok. Yani yeniden
dağıtıma izin verildiğini gösteren bir kaynak bulunamadı.

**Karar:** örnek veri seti commit'lenmiyor, brief'in varsayılanı korunuyor
(`/data/*` gitignore'da, yalnızca `/data/reference/` izleniyor). Koşul
oluşmadığı için [SOR] olarak da sorulmadı.

Bunun bedeli küçük: depoyu klonlayan biri demo için `loadforecast ingest`
çalıştırmak üzere kendi EPİAŞ hesabını kullanacak. Karşılığında izni
belgelenmemiş veriyi herkese açık bir depoya koymamış oluyoruz. İzin
gerekirse doğru yol EPİAŞ'tan yazılı onay almak; o zaman karar yeniden
değerlendirilebilir.

Not: `data/reference/province_weights.csv` ve `holidays_tr.csv` bu kapsamda
değil — ikisi de ham veri değil, bizim ürettiğimiz türetilmiş referans
tablolar (ağırlıklar ölçülmüş paylardan hesaplandı, takvim kaynaklı
tarihlerden derlendi).

## Kontrol noktası 1 — eğitim ve test pencereleri (onaylandı)

Tüm sayılar `reports/data_quality.json`'dan (commit `23f5c06`).

### Ölçülen kısıt

Üç hava ürününün hepsi 2016–2026 aralığını kabul ediyor ve satır döndürüyor,
ama **kabul edilen aralık ile dolu aralık aynı şey değil**. Sızıntısız olan
tek ürün `forecast` (previous-runs, `_previous_day2`) ve doluluk şöyle:

| yıl | archive | analysis | forecast: sıcaklık | forecast: diğer 3 |
|---|---|---|---|---|
| 2016 | %100 | %0 | %0 | %0 |
| 2017–2020 | %100 | %100 | %0 | %0 |
| 2021 | %100 | %100 | **%77,2** | %0 |
| 2022 | %100 | %100 | %100 | %0 |
| 2023 | %100 | %100 | %99,5 | %0 |
| 2024 | %100 | %100 | %94,6 | **%94,6** |
| 2025–2026 | %100 | %100 | %100 | %100 |

- sıcaklık: 2021-03-25'ten itibaren
- nem / bulut / radyasyon: 2024-01-20'den itibaren
- tek iç boşluk: **2023-12-31 … 2024-01-19 (20 gün)**, sıcaklık tamamen yok

### Pencereyi uzatan ayrım

Sızıntı kısıtı yalnızca **hedef günün** havasına bağlı. D günü 10:00'da D+1
tahmin edilirken D ve öncesinin gerçekleşen havası zaten gözlenmiş durumda;
dolayısıyla gecikmeli hava özellikleri `archive`'dan tüm kayıt boyunca
çekilebilir ve bu sızıntı değildir. Bağlayıcı sınır sadece hedef gün
özelliğinde.

Bu yüzden yük gecikmeleri, takvim ve gecikmeli hava 2016'dan kullanılabilir.

### Karar

| Ayar | Değer | Gerekçe |
|---|---|---|
| `forecast_weather_variables` | `("temperature_2m",)` | Dört değişken alınsa dürüst geçmiş 22,5 aya düşer ve ilk eğitim penceresi bir yılın altında kalır. Sıcaklık 5,7 yıl veriyor ve zaten baskın sürücü (CDD yazın +0,58; HDD kışta bile +0,07). |
| `model_start_date` | 2021-04-01 | Hedef gün sıcaklık kapsamının başlangıcı (2021-03-25), ay sınırına yuvarlandı. |
| `backtest_start_date` | 2023-01-01 | 3,9 yıl / ~1.433 yayın günü test, 21 aylık ilk eğitim penceresi. |
| `WEATHER_HOURLY_VARIABLES` | dört değişken | Gecikmeli hava için, `archive`'dan, 2016'dan itibaren. |

Melez seçenek (sıcaklık 2021'den, diğerleri 2024'ten NaN'lı) reddedildi:
LightGBM NaN'ı işleyebilir ama 2024-01-20'de özellik kümesinin değişmesi
backtest katmanlarını birbiriyle kıyaslanamaz hale getirir.

### Soru olarak getirilmeyen, karara bağlanan noktalar

- **20 günlük sıcaklık boşluğu (2023-12-31…2024-01-19).** O yayın günleri
  sızıntısız model için atlanacak ve raporda sayılacak (1.433 test gününün
  %1,4'ü). `archive`'a düşmek sızıntı olurdu, yani seçenek değil.
- **2026-05-12 `load_plan` boşluğu.** EPİAŞ'ta resmi tahmin yok, doğrulandı.
  O gün **yalnızca resmi tahmin kıyasından** (skill score vs official)
  çıkarılacak; modelin kendi metrikleri için kullanılabilir. Sessiz bir
  `join` ya düşürür ya hizalamayı kaydırır, bu yüzden açıkça ele alınacak.
- **Pandemi test verisine girmiyor**, deprem kırılması ise test içinde
  kalıyor. İkincisi kasıtlı: kalıcı seviye kaymasına uyum backtest'in
  göstermesi gereken bir şey (bkz. ADR 0001).

### Faz 4'te ölçülecek, şimdi varsayılan bırakılan

`weather_lead_days = 2` şu an güvenli tarafta: "geçerlilik anından 48 saat
önce tahmin edildi" demek, D+1'in her saati için 10:00 kesiminden önce
demektir. Lead 1'in D günü 10:00'dan sonra çalışan koşuları içerip
içermediği ölçülecek; içermiyorsa lead 1'e geçilir, pencere bir gün uzar ve
tahmin doğruluğu artar. Ölçülmeden değiştirilmeyecek.

## Faz 4 — sızıntı kapısı kararları

### Gün öncesi piyasası takvimi kaynaklandı, 10:00 yayın saati doğrulandı

EPİAŞ'ın GÖP süreç sayfaları (TR ve EN, dördü birbiriyle tutarlı):

| aşama | saat |
|---|---|
| son teklif verme | **12:30** |
| teminat kontrolü ve doğrulama | 12:30–13:00 |
| optimizasyon / eşleştirme | 13:00–13:30 |
| onaylanmış miktarların bildirimi | 13:30 |
| itiraz penceresi | 13:30–13:50 |
| itirazların değerlendirilmesi | 13:50–14:00 |
| **nihai fiyat ve eşleşmelerin ilanı** | **14:00** |

Yayın saatimiz 10:00, teklif kesiminden **2,5 saat önce** — yani tahmin,
katılımcının teklifini hazırlarken gerçekten kullanabileceği bir zamanda
üretiliyor. Brief'in istediği gerekçe bu.

Dürüst uyarı: bu sayfaların hepsi **11.03.2016 tarihli**. Dört sayfanın
birbirini doğrulaması bir miktar güven veriyor ama güncel mevzuatla
doğrulanmadı. Saatler değişmişse yayın saati yeniden değerlendirilmeli.

### Ölçülen yayın gecikmeleri

2026-12-03 15:41 yerel saatte canlı API'ye karşı ölçüldü:

| seri | ölçülen gecikme | config değeri | not |
|---|---|---|---|
| `consumption` | +1,70 saat | **2,0** | EPİAŞ dokümanı "2 saat" diyor; ihtiyatlı taraf seçildi |
| `smp` | +6,70 saat | **7,0** | yukarı yuvarlandı |
| `mcp` | D+1 mevcut | 14:00 partisi | ölçüm 14:00'ten sonra yapıldı, bu yüzden kaynaklı takvim esas alındı |
| `load_plan` | D+1 mevcut | 14:00 partisi | yayın saati **ölçülmedi**, ihtiyatlı olarak mcp gibi varsayıldı |

`mcp` için karar ölçümden değil kaynaktan geliyor: EPİAŞ ertesi günün 24
saatini **14:00'te** ilan ediyor, dolayısıyla D+1 fiyatı 10:00'da yoktur ve
model girdisi olamaz — talep ile korelasyonu ne kadar cazip olursa olsun.

`load_plan`'ın yayın saati ölçülmeyi bekliyor. Üretim koşusu 10:47
yerel saatte çalışacak; ilk canlı koşu D+1 planının o saatte var olup
olmadığını kendiliğinden gösterecek ve kayda geçecek.

### Ölçülen tehlike: "arşiv" API'si gelecek saatleri döndürüyor

2026-12-03 12:43 UTC'de ölçüldü: Open-Meteo'nun **archive** API'si aynı günün
23:00 UTC saati için dolu sıcaklık döndürdü — on saat ileriyi. Aynısı
`analysis` için de geçerli. Yani bu ürünler son günler için yeniden-analiz
değil model çıktısı veriyor.

Bu, kapının neden gerekli olduğunun kanıtı: **bir API'nin aralığı neyi
yanıtlayacağını söyler, neyin bilinebilir olduğunu söylemez.** Kapı her iki
hava "gerçekleşme" kaynağını yayın anına kelepçeliyor (`RollingFeed(0.0)`),
API ne döndürürse döndürsün.

Not edilmesi gereken bir yan etki: backtest'te gecikmeli `archive` değerleri
yerleşmiş yeniden-analiz, üretimde ise taze model çıktısı olacak. Bu bir
eğitim/servis sapması. Sıcaklık için küçük olması beklenir ama ölçülmedi.
Materyal çıkarsa tutarlılığı koruyan seçenek gecikmeli hava için de
`analysis` kullanmak (o da model ürünü, iki tarafta da aynı).

### `weather_lead_days = 2` ihtiyat değil, zorunluluk

Faz 4'te ölçülecek diye bıraktığım soru kapının kendisi tarafından yanıtlandı.
`_previous_dayN`, bir `t` anı için ancak `t − N gün`'den itibaren vardır.
Hedef günün son saati D+1 20:00 UTC; onun bir-gün-önce tahmini D günü 20:00
UTC'de doğuyor, yani 07:00 UTC yayın anından **on üç saat sonra**.

Ölçüm:

| lead | hedef günün kaç saati mevcut |
|---|---|
| 1 | **11 / 24** |
| 2 | 24 / 24 |
| 3 | 24 / 24 |

Yani lead 1 ile hedef günün yarısı yoktur; eksiği doldurmak sızıntı olurdu.
Lead 2'ye geçmek pencereyi kısaltmıyor, doğru olanı yapıyor. Test ile
sabitlendi (`tests/test_cutoff.py`).

### Kapının tasarımı: üç yayın biçimi

Her özellik tek bir modülden geçiyor. Gerekçe: gün-öncesi yük modelini
kazara mükemmel göstermek kolaydır ve bunun hemen her yolu henüz var olmayan
bir sayıyı kullanmanın bir türevidir. Kontrolü özellik koduna dağıtmak, her
yeni özelliği yeni bir hata şansına çevirir.

- `RollingFeed(lag_hours)` — sürekli yayın, ölçülmüş gecikmeyle: tüketim,
  SMF, hava gerçekleşmeleri.
- `DailyBatch(publication_time_local)` — D+1'in tamamı D gününde tek bir
  yerel saatte iniyor: PTF, yük planı.
- `FixedLeadForecast(lead_days)` — bilinen önceden üretilmiş tahmin. **Hedef
  gün özelliği yalnızca bu biçimden gelebilir.**

Yayın davranışını bildirmeyen bir seri eklenirse kapı `ValueError` ile
patlıyor; sessizce izin veren bir varsayılana düşmüyor.

Zorunlu test: 100 rastgele yayın gününde (2016–2026, DST günü dâhil) hiçbir
gerçekleşme kaynağının hedef günün tek bir saatini bile göremediği
doğrulanıyor; aynı şekilde `weather_forecast`'ın her saati gördüğü de — kapı
fazla sıkı olup tek meşru kaynağı kullanılamaz hale getirmesin diye.

## Faz 4 — özellik matrisi kararları

Bu bölümdeki her sayı `reports/feature_matrix.json` dosyasından, yani gerçekten
çalıştırılmış koddan geliyor. Rapor `loadforecast.reporting.features` tarafından
üretiliyor.

### Tek fonksiyon hem eğitimi hem canlıyı besliyor

`build_features(issue_date, inputs)` geriye dönük testteki bir yayın günü için
de, bu sabahki koşu için de aynı çağrıdır. Gerekçe: eğitim özelliklerini bir
yolla, canlı özellikleri başka bir yolla kuran bir gün-öncesi model geriye dönük
testte iyi puan alır ve sabah hayal kırıklığı yaratır; aradaki fark neredeyse
her zaman yalnızca geçmişe bakarken var olan bir gecikmedir. İki kod yolu
olmayınca bu sapmanın saklanacak yeri de kalmıyor.

### Kapı girdi çerçevesine değil, okunacak zaman damgalarına uygulanıyor

Özellik üreticileri girdiyi kesip "kesildi" demekle yetinmiyor; **okumak
üzere oldukları anları** `assert_known`'a veriyor. Bir girdiyi dilimlemek
yalnızca dilimlemenin yapıldığını kanıtlar; `hours - lag` üzerinde iddia
etmek gecikme aritmetiğinin kendisini sınar — hatanın gerçekten yaşadığı yer
orası.

Bu testle sabitlendi: `LOAD_LAG_DAYS` geçici olarak `(1,)` yapıldığında
`load_lag_block` `LeakageError` fırlatıyor. Kapı var olmakla kalmıyor, yük
taşıyor.

### En kısa yük gecikmesi 48 saat, çünkü 24 saat tuzak

Yayın D günü 10:00, tüketim 2 saat geriden yayımlanıyor; bilinen en yeni saat
D 08:00. Hedef saatler D+1 00:00–23:00, yani bu kesimden 16 ile 39 saat sonra.

24 saatlik gecikme hedef günün **erken saatleri için mevcut, geç saatleri için
yayımlanmamış** olur. Bu, problemin en davetkâr tuzağı: gecikme gibi görünür,
sızıntı gibi davranır. Kullanılan gecikmeler hedefe göre 2, 3, 4, 7, 14 ve 21
gün; en kötü durum olan 39 saati rahatça aşıyorlar.

Pencere toplamları (24/72/168 saat) ters mantıkla çalışıyor: hedefe sabit bir
mesafeden değil, **kesimde biten** pencereden özetleniyorlar. Değer hedef gün
boyunca sabit, ve bu doğru: karar anındaki sistem durumunu tarif ediyorlar.

### Hava ulusal, tüketimle ağırlıklı; eksik il doldurulmuyor

On bir il `loadforecast.ingest.weights`'teki ölçülmüş paylarla ortalanıyor.
Herhangi bir ili eksik olan bir saat, kalanlar üzerinden yeniden
normalize **edilmiyor**, NaN yapılıyor. Gerekçe sayısal: İstanbul tek başına
ağırlığın ~%35'ini taşıyor, yokluğunu diğer illerle doldurmak ulusal
ortalamanın yerine sessizce Anadolu havasını koymak olurdu.

Bu karar hemen işe yaradı. `previous-runs` kesintisinin iki kenarında kısmi
günler var — 2023-12-30'da 264 il-saatinin 33'ü, 2024-01-20'de 99'u. Kısmen
dolu bir gün, sessizce ortalanırsa boş bir günden daha tehlikelidir: boş gün
görünür, kısmi gün görünmez.

### Sunulamayan gün atlanıyor ve sayılıyor, arşive düşülmüyor

`FeatureGapError`, `LeakageError`'dan ayrı bir istisna: ikincisi sahte bir
girdinin sızdığını, birincisi dürüst girdinin **yok** olduğunu söylüyor.
`build_matrix` bu günleri yakalayıp atlıyor ve gerekçesiyle geri döndürüyor —
loglamıyor, döndürüyor, çünkü sayı geriye dönük test raporuna girmek zorunda.
Sessizce kısalan bir değerlendirme penceresi, dürüst bir kurgunun kendini
pohpohlamaya başlama biçimidir.

Ölçülen sonuç (`reports/feature_matrix.json`):

| | |
|---|---|
| istenen yayın günü | 2072 |
| sunulan | 2050 (%98,94) |
| atlanan | 22 |
| atlanan aralık | 2023-12-29 … 2024-01-19 (kesintisiz) |
| satır | 49 200 |
| özellik | 42 |
| eksik özellik değeri | 0 |

Atlanan 22 gün, belgelenen 20 günlük `previous-runs` kesintisi **artı** iki
kısmi sınır günü. Bu sayı öngörüldü, sonra ölçüldü ve örtüştü.

### Hedefteki 10 boş değer veri kusuru değil

`target_mwh`'de 10 null var, hepsi 2026-12-03 11:00–20:00 UTC. Tüketim serisi
2026-12-03 10:00 UTC'de bitiyor: bunlar veri çekildiği anda **henüz
gerçekleşmemiş** saatler. Rapor bunu `null_note` alanında söylüyor, ki ileride
bir veri kusuruyla karıştırılmasın.

### `day_hour_count` onaylanan pencerede sıfır varyanslı

Rapor bu kolonu kendi başına sıfır varyanslı olarak işaretliyor. Nedeni:
Türkiye Eylül 2016'dan beri kalıcı UTC+3'te, dolayısıyla model penceresindeki
(2021-04 →) her yerel gün 24 saat. ADR 0001'in deprem seviye kayması için
kurduğu argümanın aynısı geçerli — sabit bir özellik bilgi taşımaz.

Hesabın kendisi doğru olduğu ve pencere 2016'nın öncesine uzatılırsa anlam
kazanacağı için kod duruyor; ama kolon elle değil **ölçülerek** işaretleniyor,
ve modeller sıfır varyanslı kolonları düşürecek. Varyans eşiği
(`VARIANCE_FLOOR`) raporda adlandırıldı, sessiz bir filtre değil.

### Hedef kolonu kapıdan geçmeyen bir fonksiyonla ekleniyor

`attach_target`, gerçekleşen tüketimi ayrı bir fonksiyon olarak ekliyor.
Bilinçli: hedef, yayın anından **sonrasından** meşru biçimde gelen tek
kolondur, bu yüzden kapılı olmak gibi bir iddiası olmayan bir fonksiyon
tarafından ekleniyor. Aynı modülde kapılı ve kapısız okumayı karıştırmak,
ikisinin arasındaki ayrımı zamanla silerdi.

### Testler sentetik veriyle çalışıyor

`tests/test_features_build.py`'deki her test sentetik girdi kuruyor. Gerekçe:
bu testler CI'da, kimlik bilgisi ve `data/` dizini olmadan geçmek zorunda.
Parquet dosyaları yoksa sessizce atlanan bir test, hiç testten kötüdür.

Sentetik veri sınır durumunu da buldu: veri başlangıcına yakın bir yayın
gününde dört haftalık aynı-gün geçmişi yoktur, ve `np.nanmean` o noktada
`RuntimeWarning` veriyordu. Toplam elle hesaplanarak düzeltildi; NaN orada
dürüst yanıt, uyarı değil.

## Faz 5 — model ve geriye dönük test kararları

Bu bölümdeki her sayı `reports/backtest_summary.json` dosyasından geliyor.
Pencere: 2023-01-01 … 2026-12-02, 1410 yayın günü, model başına 33.830 puanlanmış
saat, 47 fold, 30 günlük yeniden eğitim.

### Hedef tarafı sızıntısı: `issue_date < B` yanlış filtre

Özellik tarafını `cutoff.py` koruyor. Hedef tarafını hiçbir şey korumuyordu ve
oradaki tuzak daha sinsi: D günü yayınlanan bir eğitim satırının **etiketi**
D+1 günündedir. B sabahı eğitilen bir model B−1'de yayınlanan satırı
kullanamaz, çünkü o satırın etiketi B gününün kendisidir ve yalnızca ilk
saatleri yayımlanmıştır.

`issue_date < B` — akla gelen ve doğru okunan ifade — modeli tahmin etmek
üzere olduğu öğleden sonrayla eğitir. `trainable_rows` bunun yerine
özelliklerin geçtiği **aynı tüketim kesimini** yeniden kullanıyor.

Gerçek matriste 2024-05-20 yayınında ölçüldü: akla gelen filtre, o günün
yerel 09:00–23:00 saatleriyle etiketlenmiş **15 satırı** kabul edecekti. Kapı
onları dışarıda bıraktı. Test bunu sentetik veride de sabitliyor, hem de
fold-başına: sonraki bir fold'un önceki fold'un test dönemiyle eğitilmesi
**doğrudur** (Ağustos sonunda Ağustos gerçekten gözlenmiştir); yasak olan, bir
fold'un puanlanacağı saatlerle eğitilmesi.

### Ham kantil boosterleri dürüst değildi: %80 iddia, %30,6 kapsama

İlk ölçüm: P10–P90 bandı sonuçların **%30,6'sını** kapsıyordu, nominal %80.
Neden yapısal — kantil booster'ı kendi eğitim artıklarının koşullu kantilini
öğrenir, örneklem dışı yayılım ise model hatasını da içerir.

Ölçülerek iki adımda düzeltildi:

| adım | kapsama | pinball | aralık genişliği |
|---|---|---|---|
| ham | %30,6 | 346,3 | 917 MWh |
| + erken durdurma (zaman sıralı kuyruk) | %50,0 | 312,4 | 1687 MWh |
| + kantil yeniden kalibrasyonu | %56,6 | 313,2 | 1960 MWh |
| + 30 günlük yeniden eğitim (walk-forward) | **%72,7** | — | 3322 MWh |

Kalibrasyon aygıtı yeni değil: mevsimsel naive kıyası aralığını zaten artık
kantillerinden kuruyor. Aynısı booster çıktısına uygulandı.

### Kuyruk boyları ölçüldü ve ilk tahminim yanlış çıktı

İlk olarak 120/120 gün seçmiştim. Ölçüm bunu çürüttü:

| doğrulama/kalibrasyon | fit penceresi biter | MAPE | kapsama | pinball |
|---|---|---|---|---|
| 0/0 | 2022-12-31 | %2,40 | %30,6 | 346,3 |
| **30/30** | **2022-11-01** | **%2,40** | **%60,5** | **295,2** |
| 60/60 | 2022-09-02 | %2,44 | %57,2 | 301,1 |
| 120/120 | 2022-05-05 | %2,59 | %56,6 | 313,2 |

En taze veriyi elde tutmak fit'i aç bırakıyor: 120/120 ile fit penceresi
testten sekiz ay önce bitiyor, MAPE %2,40'tan %2,59'a çıkıyor ve kapsama
**iyileşmiyor**. 30/30 her üç ölçütte en iyi. Kararı ölçüm verdi, sezgi değil.

Ayrıca ölçülen ve kaydedilmesi gereken bulgu: **artık yayılımı bayatlıkla
büyüyor.** Fit içinde artık std 370, hemen sonraki 120 günde 742, test
penceresinde 1240. Kapsamayı bozan şey yöntem değil bayatlıktı; doğru kadans
onu büyük ölçüde düzeltti.

### Sonuç: resmi EPİAŞ tahmini %16,5 geçildi

| model | MAPE | MAE | RMSE | kapsama | pinball | çapraz geçiş |
|---|---|---|---|---|---|---|
| LightGBM kantil | **%2,511** | 970 MWh | 1349 MWh | %73,6 | 335,6 | %0,00 |
| resmi EPİAŞ planı | %3,007 | — | — | — | — | — |
| mevsimsel naive | %5,171 | 1952 MWh | 3147 MWh | %76,4 | 693,8 | %0,00 |

Skill: MAPE +%16,5, MAE +%17,0, RMSE +%19,2.

### Karşılaştırma simetrik değil ve bu bizim lehimize

Kapı resmi planın hedef gün yayınını D günü yerel 14:00'e koyuyor; bizim
yayınımız 10:00. Yani bu proje, ölçüldüğü kıyastan **dört saat önce** tahmin
üretiyor. Handikap bizim lehimize olduğu için raporda açıkça yazılı, gömülü
değil.

Ve 14:00 varsayımı kaynaklı ama **ölçülmemiş** (gün öncesi piyasası
takviminden türetildi). Gerçek saat 10:00'dan önce çıkarsa resmi plan meşru
bir özellik hâline gelir ve bu çerçeve değişir. Faz 6'nın canlı koşusu
bunu çözecek.

### Yıl kırılımı: 2023 kaybedilen tek yıl

| yıl | gün | MAPE | resmi | skill | kapsama |
|---|---|---|---|---|---|
| 2023 | 362 | %2,88 | %2,84 | **−%1,5** | %72,8 |
| 2024 | 346 | %2,43 | %3,47 | +%30,2 | %73,8 |
| 2025 | 365 | %2,40 | %3,07 | +%21,9 | %75,2 |
| 2026 | 337 | %2,32 | %2,64 | +%11,9 | %72,5 |

2023, eğitim penceresinin en kısa olduğu yıl (640 gün) ve 6 Şubat depremini
içeriyor. Model veri biriktikçe düzeliyor. Altı aylık ilk deneme koşusunun
resmi tahminin gerisinde kalması bu yüzdendi — pencere seçimiydi, kusur değil.

### Dürüst sınırlar

**Kapsama %73,6, nominal %80.** Ham %30,6'dan çok iyi ama hâlâ 6,4 puan
eksik. Ölçülmüş neden: artık yayılımı 30 günlük fold içinde bile büyüyor
(0–6 günde %74,8 kapsama → 21–29 günde %72,6). Daha sık yeniden eğitim ya da
bayatlığa duyarlı bir kalibrasyon bunu kapatabilir; şimdilik ölçülmüş ve
raporlanmış bir eksiklik olarak duruyor.

**Tatillerde hata üç kat.** İş günü %2,27, hafta sonu %2,39, **tatil %6,18**,
**yarım gün %7,29**. Faz 3'ün takvim işi bu günleri modele tanıtıyor ama
çözmüyor. Örneklem küçük (61 tatil, 12 yarım gün), yine de üç kat fark
gerçek. Projenin en net açık cephesi burası.

### Dengesizlik maliyeti: hata azlığından geliyor, ucuz saatten değil

1410 günde, ortak saatlerde (basitleştirilmiş esasla):

| tahmin | toplam | hata MWh'i başına | en iyiye fark |
|---|---|---|---|
| LightGBM | 16,28 milyar TL | 496,8 TL | — |
| resmi plan | 19,42 milyar TL | 491,9 TL | +%19,3 |
| mevsimsel naive | 33,98 milyar TL | 514,9 TL | +%108,8 |

Kaydedilmeye değer ayrıntı: **hata MWh'i başına maliyet üç tahminde de
neredeyse aynı** (492–515 TL). Yani maliyet avantajı pahalı saatlerden
kaçmaktan değil, basitçe daha az MWh hata yapmaktan geliyor. Fiyat farkıyla
hata birbirinden bağımsız çıktı; MAPE'yi iyileştirmek bu veride maliyeti
doğrudan iyileştiriyor.

### Kapı "ne zaman"ı denetliyor, "ne"yi değil

Hava sızıntısı deneyini yazarken ortaya çıkan ve kaydedilmesi gereken sınır:
`cutoff.py` bir değerin **yayımlanabilir olduğu anı** denetliyor, onu neyin
ürettiğini değil. Arşiv (ERA5) değerlerini tahmin ürününe ayrılmış yuvaya
koymak her kontrolü geçer.

Gerçek savunma, `FeatureInputs.load`'un her seriyi kendi deposundan
okumasıdır; `backtest/leakage_experiment.py` telleri bilinçli olarak çaprazlayan
tek yer ve bunu etiketleyerek yapıyor. Bu tür bir sızıntı teste görünmez,
rapora görünür — rapor bu yüzden var.

Deneyin üç varyantı da **dürüst varyantın sunabildiği saatlerde** puanlanıyor.
Tahmin ürününün 22 günlük kesintisini sızdıran varyantlara bırakmak, onlara
22 fazladan kış günü vermek olurdu; karşılaştırmayı bilgi değil örneklem
belirlerdi.

## Kontrol noktası 2 sonrası — kalibrasyon soruşturması

Kullanıcı önceliği "kalibrasyonu düzelt" olarak belirledi (kapsama %73,6,
nominal %80). Soruşturma üç adımda yürüdü ve ilk **iki hipotez de çürüdü**.
Negatif sonuçları da kaydediyorum, çünkü hangi açıklamanın yanlış olduğunu
bilmek bir sonraki kişi için en az doğru açıklama kadar değerli.

### Teşhis: aralık fazla dar değil, yanlış konumlanmış

Saatlik ölçüm bunu gösterdi. Gereken artık yayılımının mevcut genişliğe oranı:

| yerel saat | kapsama | genişlik | gereken/mevcut |
|---|---|---|---|
| 02–05 | %75,6–77,6 | ~3000 MWh | 0,66–0,73 |
| 11–17 | **%65,7–69,7** | ~3800 MWh | 0,93–1,01 |

Yani gece aralık fazla geniş, öğleden sonra genişlik doğru ama kapsama 15
puan düşük. Genişlik sorunu değil, konum sorunu.

Test kümesinde hesaplanan bir "oracle" kaydırma %80 kapsamayı **daha dar** bir
aralıkla tutuyordu: 3045 MWh (global) ve 2941 MWh (saat-bazlı), mevcut 3393
MWh'e karşı. Buna karşılık mevcut aralığı ölçeklemek pahalıydı: ×1,2 ile %80,1
kapsama ama 4072 MWh.

### Çürüyen 1. hipotez: aralığı p50 + artık kantillerinden kur

Oracle bunu açıkça işaret ediyordu, uyguladım. Aynı 18 fold'da ölçüm:

| kurgu | MAPE | skill | kapsama | genişlik | pinball |
|---|---|---|---|---|---|
| **booster_shift (mevcut)** | 2,837 | +%11,7 | **%73,0** | 3480 | **351,8** |
| median_residual (havuz) | 2,839 | +%11,6 | %70,7 | 2642 | 355,7 |
| median_residual (saatlik) | 2,823 | +%12,1 | %65,9 | 2412 | 354,1 |

Mevcut yöntem hem kapsamada hem pinball'da kazandı. **Dersin kendisi oracle
hakkında:** oracle test kümesinin kendisinde hesaplanır, yayın anında yoktur.
30 günlük kalibrasyon kuyruğu aynı bilgiyi taşımıyor, dolayısıyla ondan
türetilen aralık fazla dar çıkıyor. Saat-bazlı olması daha da kötü, çünkü saat
başına ~30 gözlemden %10 kantili hem gürültülü hem içe doğru yanlı.

Sonuç: boosterların koşullu **şekli** yerini hak ediyor. Her iki kurgu da
`lgbm_interval_method` arkasında duruyor ki karşılaştırma yeniden koşulabilsin.

### Çürüyen 2. hipotez: daha sık yeniden eğit

Ölçülmüş neden "yayılım bayatlıkla büyüyor" olduğu için kadansı düşürmek
doğrudan nedeni hedefliyordu. 2024 yılı, aynı veri:

| kadans | fold | MAPE | skill | kapsama | ort. bayatlık |
|---|---|---|---|---|---|
| 30 | 12 | 2,447 | +%29,5 | %75,9 | 14,2 g |
| 14 | 25 | 2,404 | +%30,8 | %75,4 | 6,5 g |
| 7 | 50 | 2,407 | +%30,7 | **%75,0** | 3,0 g |

Bayatlık 14,2 günden 3,0 güne indi ve **kapsama kılını kıpırdatmadı** (hatta
bir tutam geriledi). MAPE ve pinball hafifçe iyileşti. Yani fold-içi bayatlık
genel açığın nedeni değildi.

### Gerçek mekanizma: kalibrasyon kuyruğu seçim sürecinin yanında

Takvim mesafesi sorun değilse, sorun kuyruğun **nereye komşu** olduğu olmalı.
Kalibrasyon kuyruğu, boosterların erken durdurmayla seçildiği doğrulama
kuyruğunun hemen bitişiğinde. Oradaki artıklar, takvimde ne kadar uzak olursa
olsun, modelin seçim sürecine yakın oldukları için iyimser biçimde küçük.

Ölçüm bunu doğruladı. Aynı eğitim penceresinde türetilen kaydırmalar:

| kalibrasyon kaynağı | p10 kaydırma | p90 kaydırma | toplam genişletme |
|---|---|---|---|
| komşu kuyruk (30 gün) | −388 MWh | +476 MWh | 864 MWh |
| fold-dışı (3 blok) | −1040 MWh | +818 MWh | **1858 MWh** |

Gerçek örneklem-dışı artıklar iki kattan fazla geniş aralık istiyor. Çözüm bu
yüzden takvim mesafesi değil, **fold-dışı çapraz kalibrasyon**: eğitim
penceresi zaman sıralı bloklara bölünüyor, her blok kendisinden öncekilerle
eğitilmiş bir gölge modelle tahmin ediliyor, artıklar oradan toplanıyor.
Gölge modeller `_train_boosters`'ı ve donmuş kategori düzeylerini paylaşıyor;
farklı kurulsalardı artıkları kalibre edilen modeli değil başka bir modeli
tarif ederdi.

Blok kalınlığı için koruma var (`lgbm_calibration_min_block_days`): üç günlük
bloklar gölge modeli bir iki haftayla eğitir, onun artıkları da çok daha zayıf
bir modeli tarif eder. Çok inceyse komşu kuyruğa düşülüyor ve uyarı veriliyor.

### Gölge modelin tur sayısı eşlenmeli

İlk fold-dışı denemesi kapsamayı nominal %80'in **üstüne**, %84,7'ye taşıdı.
Nedeni aşırı düzeltme değil, eşlenmemiş kurgu: gerçek model doğrulama kuyruğu
üzerinde erken durdurmayla ~170–334 tura inerken, gölge modellerin doğrulama
kümesi olmadığı için 600 turun tamamını koşuyorlardı. Daha uzun eğitilmiş bir
model eğitim verisine daha sıkı oturur, artıkları da kalibre edilen modelin
artıklarından sistematik olarak farklı çıkar.

Düzeltme: `_train_boosters` bir `rounds` parametresi aldı, gölge modeller
gerçek modelin `_best_rounds` değerini kullanıyor. Kapsama %84,7'den %79,1'e
indi — yani sapma, yöntemin değil kurulumun hatasıydı.

### Blok sayısı: ölçülmüş seçim

2024 penceresi, nominal kapsama %80, aynı foldlar:

| kalibrasyon | MAPE | skill | kapsama | genişlik | pinball | süre |
|---|---|---|---|---|---|---|
| komşu kuyruk | %2,447 | +%29,5 | %75,9 | 3344 | 326,3 | 38 s |
| fold-dışı, 2 blok | %2,566 | +%26,1 | %79,1 | 3501 | 357,1 | 84 s |
| **fold-dışı, 3 blok** | **%2,437** | **+%29,8** | **%80,1** | 3485 | 342,1 | 167 s |
| fold-dışı, 4 blok | %2,530 | +%27,1 | %79,3 | 3493 | 353,9 | 109 s |

Varsayılan **3 blok** (`lgbm_calibration_folds = 3`): kapsamayı nominalin
üstüne taşıyan tek ayar ve nokta doğruluğundan hiçbir şey almıyor — MAPE
2,437, komşu kuyruğun 2,447'sinden bir tutam daha iyi.

2 blok neden daha kötü: tek gölge model pencerenin yarısıyla eğitiliyor, yani
belirgin biçimde zayıf bir model, ve `booster_shift` kurgusunda kaydırma p50'ye
de uygulandığı için bu zayıflık nokta tahminine sızıyor.

Bu aşamada pinball bir bedel gibi görünüyordu: 342,1'e karşı komşu kuyruğun
326,3'ü. Bunu "kapsama düzeldi, gerisi teferruat" diye geçiştirmedim, çünkü
pinball düzgün (proper) bir skor. Takibi bir sonraki başlıkta; takas gerçek
değilmiş, kurgudaki bir tutarsızlıkmış.

Her iki kurgu da ayarın arkasında duruyor (`lgbm_calibration_folds = 0` komşu
kuyruğa döner), karşılaştırma yeniden koşulabilsin.

### İki kalibrasyon ayarı birbirini iptal ediyordu

Fold-dışı yol artık çerçevesini kendisi kuruyor ve `hour_local` sütununu
taşımıyordu; `_calibrate` ise gruplamayı o çerçevenin bir sütunu üzerinden
yapıyor. Sonuç: çapraz kalibrasyon açıkken `lgbm_calibration_group` **hiçbir
uyarı vermeden** devre dışı kalıyordu — çağıran ayarı veriyor, hata almıyor,
havuzlanmış kaymaları alıyordu. Sütun artık taşınıyor ve bunu sabitleyen bir
test var (`test_grouping_survives_cross_fitting`). Bu, testi gevşetmek yerine
kovalanmaya değer bir sessiz hataydı.

### Sızıntı deneyinde kalibrasyon sabit tutuluyor

`run_experiment(hold_calibration_constant=True)` üç varyantta da
`lgbm_calibration_folds = 0` kullanıyor. Deneyin sorusu *hava kaynağının* ne
kadar değer taşıdığı; kalibrasyon yöntemini onunla birlikte değiştirmek farkı
atfedilemez hâle getirirdi. Yan fayda: fold başına dört yerine bir uyum, yani
yarım sabah yerine yarım saat.

### Yıl kırılımı: kapsama nominalin üstüne çıkıyor

Tam pencere kapsaması %82,3 iyi görünüyordu, ama yıla göre ayırınca
ortalamanın iki farklı rejimi gizlediği çıktı:

| yıl | MAPE | kapsama | genişlik | pinball |
|---|---|---|---|---|
| 2023 | %2,881 | %79,2 | 3812 | 351,5 |
| 2024 | %2,418 | %79,6 | 3523 | 342,6 |
| 2025 | %2,328 | **%85,1** | 4128 | 328,9 |
| 2026 | %2,254 | **%85,5** | 4048 | 320,9 |

Dikkat çeken şey: MAPE düşerken **aralık genişliyor** (3523 → 4128 MWh).
Model daha doğru hâle geliyor ama bandı daha da açıyor. Bu, kalibrasyonun
modelden kopuk bir şeyi ölçtüğünün işareti.

Bu kırılım artık `reports/backtest_summary.json` içinde `issue_year` olarak
duruyor; bir düzeltme tek bir pencerede ölçülüp başkalarına uygulandığında,
yıllar arası nasıl taşındığı raporun ortalamaya gömmemesi gereken bir özellik.

### Mekanizma: en eski gölge model kalibre edileni temsil etmiyor

Genişleyen eğitim penceresinde 3 blokla iki gölge model kuruluyor: biri
pencerenin %33'üyle, diğeri %67'siyle eğitiliyor. Gerçek modelse %100'üyle.
İki tahmin tarihinde doğrudan ölçtüm:

| tahmin günü | gölge %33 bandı | gölge %67 bandı |
|---|---|---|
| 2024-06-01 | 1474 MWh | 1096 MWh |
| 2026-06-01 | 1369 MWh | 1165 MWh |

En eski gölge model her iki tarihte de daha geniş bant istiyor. İki nedeni
birden var: az veriyle eğitildiği için zayıf, ve genişleyen pencerede en eski
rejimi (2021–22 toparlanması, 2022 enerji krizi) görüyor. Pencere uzadıkça bu
blok daha da eskiye uzanıyor — yıl kırılımındaki kayma tam olarak bu.

Bu, kodda zaten yazılı olan ilkenin ta kendisi: `lgbm_calibration_min_block_days`
"gölge model kalibre edilene benzemeli" diyor, ama yalnızca blok inceliği
ucunda. Aynı ilkeyi öbür uçta da uygulamak gerekiyordu:
`lgbm_calibration_min_shadow_fraction = 0.5` — pencerenin yarısından azını
görmüş gölge modelin artıkları toplanmıyor.

| pencere | varyant | MAPE | skill | kapsama | genişlik | pinball | süre |
|---|---|---|---|---|---|---|---|
| geliştirme 2024 | her blok havuzda | %2,437 | +%29,8 | %80,1 | 3485 | 342,1 | 86 s |
| geliştirme 2024 | **gölge ≥ %50** | **%2,359** | **+%32,1** | **%80,4** | 3394 | **324,5** | 63 s |
| aşım 2025–26 | her blok havuzda | %2,282 | +%20,3 | %85,7 | 3974 | 320,6 | 313 s |
| aşım 2025–26 | **gölge ≥ %50** | %2,285 | +%20,2 | **%83,9** | 3930 | **318,4** | 175 s |

Seçim geliştirme penceresinde yapıldı ve orada her eksende iyileşme var —
pinball 324,5'e indi, yani **komşu kuyruğun 326,3'ünün de altında**. Bir
önceki başlıkta "dürüst bedel" diye yazdığım takas gerçek bir takas değilmiş;
eşlenmemiş gölge modellerden gelen bir kusurmuş. Düzeltilince hem kapsama
nominalde kalıyor hem keskinlik geri geliyor. Yan fayda: %40 daha hızlı,
çünkü bir gölge model daha az kuruluyor.

**Kalan açık, kapatılmadan bildiriliyor.** 2025–26'da kapsama %85,7'den
%83,9'a indi ama hâlâ nominal %80'in üstünde. Kalan mekanizma muhtemelen aynı
kökten: genişleyen pencere eski rejimi taşımaya devam ediyor. Sıradaki kaldıraç
sabit uzunlukta kayan eğitim penceresi; ölçülmediği için iddia değil, not.
Yönü de kayda değer: nominalin **üstünde** kapsama, olduğundan emin görünmek
değil, fazla ihtiyatlı görünmektir — altında kalmaktan daha az tehlikeli.

### Tek sayının gizlediği: bant doğru genişlikte ama yanlış yerde

`docs/img/kalibrasyon.png` P10–P90 kapsamasının söylemediğini gösterdi.
Kantil bazında gözlenen aşılmama oranları:

| nominal | gözlenen |
|---|---|
| %10 | %5,5 |
| %50 | **%39,5** |
| %90 | %87,9 |

Kapsama %87,9 − %5,5 = %82,4, yani bildirilen rakamla tutarlı. Ama medyanın
altında kalan gözlem oranı %39,5: gerçekleşen, p50'yi vakaların %60,5'inde
**aşıyor**. Bant yeterince geniş, yanlış yerde duruyor — model sistematik
olarak düşük tahmin ediyor. Tek bir kapsama sayısına bakarak bu görünmezdi;
güvenilirlik eğrisi tam da bunun için çiziliyor.

Gölge payı koruması konduktan sonra aynı ölçüm:

| nominal | önce | sonra |
|---|---|---|
| %10 | %5,5 | %8,1 |
| %50 | %39,5 | **%46,4** |
| %90 | %87,9 | %88,6 |

Medyan yanlılığının büyük kısmı aynı düzeltmeyle gitti, ve bu hipotezi
doğruluyor: zayıf gölge model büyüyen bir seriyi sistematik olarak düşük
tahmin ediyor, artık dağılımı da bu yüzden kayıyordu. Kalan sapma (%46,4,
nominal %50) kayda geçiyor; kapatılmadı.

### Faz 5 kapanış ölçümleri

`reports/backtest_summary.json`, 2023-01-01 → 2026-12-02, 1410 tahmin günü:

| ölçüt | LightGBM | mevsimsel naive | resmi EPİAŞ |
|---|---|---|---|
| MAPE | **%2,441** | %5,171 | %3,007 |
| kapsama (nominal %80) | %80,5 | %76,4 | — |
| pinball | 330,2 | 693,8 | — |
| kesişme | %0,00 | %0,00 | — |
| resmiye karşı skill | **+%18,8** | −%72,0 | — |

Dengesizlik maliyeti (ortak saatler, basitleştirilmiş): LightGBM 15,54 milyar
TRY, resmi plan 19,42 milyar TRY (+%24,9), mevsimsel naive 33,98 milyar TRY.
Hata MWh'i başına maliyet 484,6'ya karşı 491,9 — yani üstünlük neredeyse
tamamen **daha az hatalı MWh**'den geliyor, hataların daha ucuz saatlere
denk gelmesinden değil.

Yıla göre kapsama, kapatılmayan açık olarak:

| yıl | MAPE | kapsama | genişlik |
|---|---|---|---|
| 2023 | %2,854 | %74,9 | 3523 |
| 2024 | %2,326 | %79,9 | 3416 |
| 2025 | %2,307 | %84,3 | 4110 |
| 2026 | %2,260 | %83,1 | 3974 |

Tam pencerede %80,5 nominalin tam üstünde, ama yıllar ±5 puan aralığa
yayılıyor. Ortalama doğru, rejimler değil. 2023 koruma konduktan sonra
geriledi (%79,2 → %74,9): o yıl eğitim penceresi en kısa olduğu için
koruma tek bir küçük bloğu bırakıyor ve bant daralıyor. Bunu, sonraki
yıllardaki kazanç karşılığında kabul edilmiş bir takas olarak bildiriyorum.

> **Sonradan not.** Bu tablo, Faz 5 kapanışında ölçülenin kaydıdır. Yayın
> gecikmesi koruması konup veri yeniden alındıktan sonra `reports/backtest_summary.json`
> yeniden üretildi ve artık 2023-01-01 → 2026-12-04, 1412 günü
> kapsıyor: MAPE %2,438, kapsama %80,5, pinball 330,1. Yani
> düzeltmenin etkisi önceden tahmin edildiği gibi son hanede kaldı. Bu girdiyi
> güncellemek yerine notu ekliyorum: kayıt o anda ölçülenin kaydı, dosya ise
> şimdinin.

## Faz 6 — CLI ve otomasyon kararları

### Kapatılan boşluk: matrisi üreten kod pakette değildi

`data/processed/features.parquet` dosyasını iki modül okuyordu
(`live/forecast.py` ve `retrain`), ama `src/` içinde hiçbir şey yazmıyordu.
Matrisi geliştirme sırasında scratchpad'deki bir betikle kurmuştum. Yani
depoyu klonlayan biri boru hattını çalıştıramazdı; bu, yalnızca geliştirildiği
makineden başka bir makinede ortaya çıkan türden bir boşluk.

`features/store.py` bunu kapatıyor (`loadforecast build-features`). Doğrulama:
gönderilen kodun ürettiği matris, saklanan matrisle **birebir aynı** — 49200
satır, 48 sütun, sıfır sayısal fark.

İlk yazdığım hâlinde bir sütun eksikti: `official_mwh`. Yani kod, resmi
EPİAŞ planıyla karşılaştırma yapamayan bir matris üretiyordu — sessiz bir
yetenek kaybı. Karşılaştırma bu projenin ana iddiası olduğu için bu, fark
edilmesi en kritik eksiklerden biriydi. Artık `rebuild` planı ekliyor, ve
`official_hours` sayısı özetle birlikte yazılıyor.

Aynı sırada bir tekrar da giderildi: `"official_mwh"` dizesi beş modülde ayrı
ayrı yazılıydı. Bir yeniden adlandırma bunların yalnızca bir kısmına
ulaşırdı. Artık tek yerde: `models/benchmarks.OFFICIAL_COLUMN`.

### CLI ince bir sarmalayıcı

Her komut çağırdığı modüle devrediyor; mantık komutun içinde yaşamıyor.
Gerekçe: davranış biriktiren bir CLI, dürüst tutulması gereken ikinci bir
uygulama olur. Workflow'lar da bu yüzden shell satırları içeriyor, gömülü
Python değil.

**Kimlik bilgileri hiçbir komutun argümanı değil.** Settings bunları
ortamdan okuyor. Komut satırına verilen bir parola kabuk geçmişine, CI
log'una ve süreç listesine düşer. Bunu bir test koruyor
(`test_no_command_accepts_a_credential`): ileride bir komut "kolaylık olsun"
diye bayrak eklemek isterse test düşer.

### Yayımlanan tahmin ile geriye dönük test ayrı raporlanıyor

Geriye dönük test "ne olurdu" der; `forecasts/` altındaki her dosya ise
tahmin ettiği günden önce tarihlidir ve depoyu klonlayan herkes
doğrulayabilir. Geriye dönük test, hoşa gidene kadar sessizce yeniden
koşulabilir; yayımlanmış bir tahmin koşulamaz. Bu yüzden canlı skor
(`reports/live_metrics.json`) ayrı duruyor, geriye dönük test sayılarına
katılmıyor.

Canlı skorda yalnızca sonucu gelmiş saatler puanlanıyor, ve **bekleyen
saatler sayılıyor** (`awaiting_outcome_hours`). Bunları sessizce düşüren bir
skor, boru hattı her yayımlayamadığında iyileşirdi. İki durum da ayrı
raporlanıyor: "hiç yayımlanmadı" bir arıza, "yayımlandı, sonuç bekleniyor"
her sabahki normal hâl; ikisini birleştirmek ilkini ikincinin arkasına
gizlerdi.

### Bozulma alarmı: yargılamadan önce yeterli gün

`loadforecast check-drift`, canlı MAPE'yi geriye dönük test MAPE'siyle
kıyaslıyor. İki açık ret var: `drift_min_scored_days = 14` dolmadan hüküm
vermiyor (dört günle ateşlenen bir alarm, bakımcıya alarmları yok saymayı
öğretir), ve okuyamadığı bir rapor için "geçti" demiyor — `missing_input`
diyor. Eşik `drift_mape_tolerance_pct = 25` ayarlanmış bir değer değil,
başlangıç değeri; olağan dalgalanmanın ne olduğunu bilecek kadar canlı gün
biriktiğinde gözden geçirilecek.

Varsayılan olarak sıfır çıkış koduyla biter: bozulan bir model, workflow
log'unda bozuk bir boru hattı gibi görünmemeli.

### Workflow'lar

- `ci.yml`: ruff + pytest, `--cov-fail-under=70`. Kimlik bilgisi ve ağ yok;
  her test kendi sentetik girdisini kuruyor, böylece bir fork da koşabiliyor
  ve bakımcı gerçek bir hatayı eksik bir secret'tan ayırt edebiliyor. Derin
  öğrenme ekstrası kurulmuyor (torch ~2,5 GB); N-HiTS'in uçtan uca testi
  kendini atlıyor, ama karşılaştırmayı bozabilecek seri ve ufuk testleri yine
  koşuyor.
- `daily-forecast.yml`: `47 7 * * *` UTC = 10:47 İstanbul, 10:00 tahmin anından
  **sonra**. Yön önemli; aşağıdaki nota bakın. Dakika kasıtlı: GitHub tam
  saatlerde cron'ları geciktiriyor. Secret yoksa **temiz atlama** — her fork'un Actions
  sekmesindeki kırmızı çarpı, insanlara kırmızı çarpıları yok saymayı
  öğretir.
- Veri deposu `actions/cache` ile yuvarlanıyor (`key: data-${run_id}`,
  `restore-keys: data-`). Ingest artımlı olduğu için sıcak bir önbellek
  birkaç yeni gün demek, on yıllık tarih değil. Toplam 30 MB, sınırın çok
  altında.
- Bozulma issue'su açılırken önce açık bir `drift` etiketli issue var mı diye
  bakılıyor; yoksa günlük iş aynı şikâyeti her sabah yeniden dosyalardı.
- `weekly-retrain.yml`: günlük iş zaten her sabah yeniden uyum sağlıyor, yani
  bu modeli sıcak tutmuyor. Ürettiği şey model kartı — hangi özellikler uyumu
  taşıyor, erken durdurma kaç tur seçti, kalibrasyon bandı ne kadar açtı.
  Haftalık kayıt, yavaş bir değişimi hata büyümeden görünür kılar.

## Hava sızıntısı deneyi — sonuç

`reports/leakage_experiment.json`, 2050 ortak tahmin günü, üç varyantta
aynı boru hattı, aynı saatler, aynı kalibrasyon (`lgbm_calibration_folds = 0`):

| varyant | hava kaynağı | sızıntılı | MAPE | kapsama | avantaj |
|---|---|---|---|---|---|
| archive | ERA5 gerçekleşen | evet | %2,461 | %74,0 | +0,050 pp (+%2,0) |
| analysis | geçmiş tahmin arşivi | evet | %2,481 | %73,9 | +0,029 pp (+%1,2) |
| **forecast** | **o günkü tahmin koşusu** | **hayır** | **%2,511** | **%73,6** | — |

**Sızıntı yalnızca %2,0 kazandırıyor.** Hedef günün sıcaklığını mükemmel
bilmek, bu boru hattında görünür doğruluğa neredeyse hiçbir şey katmıyor.

Bunu abartmamak gerekiyor, iki yönde birden:

Küçümsememek gerek, çünkü bu rakam *bu değişken için, bu ufukta* küçük.
Genel bir "sızıntı önemsizmiş" sonucu çıkmaz. Nitekim bu projedeki asıl
sızıntı hava değildi: hedef tarafındaki sızıntıydı — D gününde üretilen bir
satırın D+1 ile etiketlenmesi yüzünden `issue_date < B` filtresinin B gününün
öğleden sonrasıyla eğitmesi. O, aynı kapıyla kapatıldı ve gerçek 15 satırın
sızdığı testle kanıtlandı.

Büyütmemek de gerek: %2 bir ölçüm, bir tez değil. Günlük yükte hava, saatlik
şeklin yanında ikincil bir sürücü; takvim ve yük gecikmeleri işin çoğunu
yapıyor. Deneyin değeri sayının büyüklüğünde değil, **ölçülmüş olmasında**:
boru hattının dürüst olduğunu iddia etmek yerine, dürüst olmayan hâliyle
arasındaki farkı tabloya koyuyor.

Deneyin kendi sınırı da kayıtta: kapı, bir değerin *ne zaman* yayımlandığını
dayatıyor, *neyin* ürettiğini değil. ERA5 değerlerini tahmin yuvasına koymak
bu yüzden bütün kontrollerden geçiyor. Deney tam da bu yüzden bir test değil,
bir rapor — test geçerdi.

### Canlı yolu gerçek veriyle denerken çıkan hata: yarım saatler depolanıyordu

Canlı tahmin yolunu 2026-12-02 tahminiyle denediğimde MAPE %13,5 çıktı —
geriye dönük testin %2,44'üne karşı. Önce canlı yolda bir hata aradım;
yoktu: taze kurulan özellikler saklanan matrisin aynı satırlarıyla **birebir
aynı** (46 ortak sütun, sıfır fark), ve geriye dönük test de aynı gün için
%12,04 veriyordu.

Sorun tahminde değil, **gerçekleşen değerdeydi**. Serinin son saati
(2026-12-03 10:00 UTC) 19.287 MWh okuyordu; bir hafta önce aynı saat 43.372
MWh. Ülke çapında %56'lık bir düşüş olmadığına göre bu, **hâlâ dolmakta olan
bir saat**. Depo 14:38 yerel saatte çekilmişti ve o saat 13:00 yereldi —
rt-cons için ölçülmüş 1,70 saatlik yayın gecikmesinin tam içinde.

Bu, depolandığı hâliyle iki yerden birden zarar verirdi: canlı skoru her gün
zehirlerdi, ve ertesi sabahın özelliklerine sahte bir gecikme değeri
beslerdi.

Düzeltme `ingest/epias.drop_provisional`: yayın gecikmesinin içindeki satırlar
depolanmıyor. Kural, sızıntı kapısının kullandığı **aynı sabiti** okuyor
(`publication_lag_hours`), ikinci bir eşik uydurmuyor — gecikme yeniden
ölçülürse ikisi birlikte hareket etsin. Atılan satırlar kaybolmuyor: revizyon
penceresi onları bir sonraki koşuda, oturmuş hâlleriyle yeniden getiriyor.
Kaç satırın atıldığı `IngestResult.provisional_dropped` ile raporlanıyor.

`zero_is_missing` bunu yakalayamazdı: değer sıfır değil, normalin %44'ü.

**Mevcut rapordaki etkisi:** o bir saat, puanlanan 33.830 saatin içinde;
MAPE'ye katkısı yaklaşık 0,0016 puan. Bildirilen %2,441'in son hanesini
oynatabilir, daha fazlasını değil. Her şeyi bunun için yeniden koşmadım;
veri yeniden alındığında matris ve geriye dönük test birlikte tazelenecek.

---

## Faz 7 — N-HiTS karşılaştırması: tablosal model kazandı

**Soru:** Gün öncesi saatlik yük tahmininde, derin bir dizi modeli
(N-HiTS) tablosal gradyan artırmayı (LightGBM) yenebilir mi?

**Kurulum:** Aynı sızıntı kapısı, aynı yuvarlanan köken walk-forward, aynı
yeniden uyum sıklığı, aynı kantiller (P10/P50/P90). Pencere 2025-01-01 –
2026-12-02, 701 gün. Yalnızca **iki modelin de tahmin verdiği** saatler
puanlandı: N-HiTS, yeterli kesintisiz geçmiş bulamadığı 701 saatlik dilimi
reddetti ve o saatler düşülmeseydi kolay bir altkümede yarışıyor olurdu.
Üretilen dosya: `reports/headtohead_summary.json`, komut
`loadforecast backtest --compare-nhits`.

**Sonuç:** LightGBM her eksende kazandı — MAPE %2,285'e karşı %3,015, MAE
917'ye karşı 1184 MWh, pinball 318,4'e karşı 463,8. Resmî EPİAŞ planına
karşı beceri LightGBM'de +%20,2 iken N-HiTS'te **-%5,2**: yani N-HiTS,
karşılaştırma tabanının da gerisinde kaldı.

**Daha önemli bulgu aralıkta:** N-HiTS'in MQLoss ile eğitilmiş P10–P90
bandı nominal %80'e karşı yalnızca **%43,6** kapsıyor, bant genişliği 1426
MWh (LightGBM'de 3930). Yani nokta tahmini kötü olmakla kalmıyor, o kötü
tahmine olduğundan çok daha fazla güveniyor. Bu, kalibrasyon açığının
tablosal modele özgü bir kusur olmadığını da gösteriyor; LightGBM'de fold
dışı kalibrasyonla kapatılan şey, burada hiç kapatılmamış hâliyle duruyor.

**İş metriğinde:** basitleştirilmiş dengesizlik maliyetinde en iyi kaynak
LightGBM; N-HiTS ondan %31,8, resmî EPİAŞ planı %22,9 pahalı. Yani N-HiTS
burada da hem modelin hem tabanın gerisinde.

**Neyi iddia etmiyorum:** Bu, "N-HiTS bu problem için kötüdür" değildir.
N-HiTS mütevazı bir bütçeyle (500 adım, 336 saatlik girdi penceresi, erken
durdurma) ve hava değişkenleri ağa verilmeden eğitildi; LightGBM ise tam
özellik matrisini gördü. Dürüst karşılaştırma şudur: **benzer mühendislik
emeğiyle**, tablosal model bu problemde kazanıyor. Günlük işin hangi modeli
taşıyacağı sorusu da buydu.

**Karar:** N-HiTS yalnızca karşılaştırmada kalır
([ADR 0005](adr/0005-nhits-yalniz-karsilastirmada.md)). Günlük iş akışı
torch indirmez.

---

## Faz 7 — geriye dönük testin kendisi de bir komut oldu

**Bulunan açık:** `reports/backtest_summary.json` ve
`data/processed/backtest_predictions.parquet` depoda duruyordu, ama onları
üreten bir şey `src/` içinde **yoktu** — ikisi de commit edilmemiş
betiklerden gelmişti. Okuyucu sayıları yalnızca bana güvenerek
doğrulayabilirdi. `features.parquet` için kapatılan açığın aynısı.

**Yapılan:** `backtest/runner.py` ve `loadforecast backtest`. Model listesi
bilinçli olarak açık bir sözlük: yayımlanan bir karşılaştırmaya hangi
modelin girdiği editoryal bir karardır, eklenti taramasıyla verilecek bir
karar değil. `--compare-nhits` aynı ölçümü ayrı bir rapor dosyasına yazar;
dört yıllık pencereyi iki yıllık olanla değiştirmesin diye `write_report`
artık dosya adını parametre alıyor.

**Yan bulgu:** Fiyat serileri `data/raw/epias/` altındadır, `data/raw/`
altında değil. İlk yazımda yanlış kökten okudum ve fiyatlar boş döndü; bu
sessizce iş metriğini düşürürdü. Şimdi boş seri açıkça uyarı veriyor,
rapor da maliyet bölümü olmadan yazılıyor — eksikliği saklamadan.

## Faz 9 — günlük iş, kendi bilgi kesiminden sonra koşmalı

İlk yayımlanan takvim `17 6 * * *` idi: 09:17 İstanbul, yani 10:00 tahmin
anının **öncesi**. Yorumda bu kasıtlı yazılmıştı ("kesimden önce, piyasa
teklif saatinden çok önce") ama yön tersti.

Kapı, 10:00'a kadar yayımlanabilir her değeri kabul eder. İş 09:17'de
başladığında kapının kabul ettiği ama henüz yayımlanmamış saatleri ister;
eksik gelir. 2026-12-04 için ölçülen: kabul edilen ama varmamış **tek bir**
tüketim saati (05:00 UTC, 44.721 MWh). Etkisi:

| özellik | tam sınır | 09:17 başlangıcı | fark |
|---|---|---|---|
| `load_mean_24h` | 45.064,6 | 45.079,5 | +14,9 MWh |
| `load_mean_72h` | 45.118,3 | 45.123,9 | +5,6 MWh |
| `load_mean_168h` | 42.503,6 | 42.490,3 | −13,3 MWh |
| `obs_temp_mean_24h` | 6,765 | 6,764 | −0,002 °C |

`load_max_*` ve `load_min_*` hiç değişmedi: eksik saat ne uçu taşıyordu.

**Neden düzelttim, büyüklüğü önemsizken.** %0,03'lük bir kayma %2,4'lük bir
MAPE'yi oynatmaz; sorun sayı değil. Bu bir **yeniden üretilemezlik**: aynı
`issue_date` 10:00'dan sonra yeniden koşturulduğunda farklı bir tahmin
üretiyordu, yani yayımlanan dosya kendi komutundan üretilemiyordu. Projenin
tüm iddiası "her sayının arkasında koşmuş bir komut var" olduğu için bu,
büyüklüğünden bağımsız olarak bir kusur. Ayrıca eğitim/servis uyumsuzluğu:
geriye dönük test depolanmış veriden tam sınırı görüyor, canlı koşu
görmüyordu.

Yeni saat `47 7 * * *` = 10:47 İstanbul. Üç kısıtı birlikte karşılıyor:
kapıdan sonra; tüketimin ölçülmüş iki saatlik yayın gecikmesinin biraz
gecikmesine 47 dakika pay; ve 12:30 teklif kesiminden önce (sıcak bir koşu
dakikalar sürüyor). Erken başlamanın hiçbir kazancı yoktu.

Geç başlamak tahminin **iddia ettiği** karar anını değiştirmez: dosya hâlâ
"10:00'da bilinebilecekler" ile üretiliyor. Yalnızca hesap daha sonra
yapılıyor, ki bu da onu yeniden üretilebilir kılıyor.

Değişmezlik `tests/test_schedule.py` ile sabitlendi: cron'u iş akışından
okuyup İstanbul saatine çeviriyor ve kapıdan sonra, teklif kesiminden önce
olduğunu doğruluyor. Bozulan 09:17 değeri de ayrıca reddediliyor, böylece
test kendi varlığını gerekçelendiren vakayı koruyor.

Aynı kısıt `weekly-retrain` için de geçerli: o da `build-features`
çağırıyor ve matris, depolanmış en yeni tüketim gününe — yani bugüne —
kadar kuruluyor. Pazartesi 08:40'ta koşan bir iş o son satırı aynı eksik
sınırla yazıyordu. Yeni saat `13 9 * * 1` = 12:13 İstanbul: kapıdan sonra,
ve günlük iş bittikten sonra — böylece aynı ingest için yarışmak yerine
onun kaydettiği önbelleği okuyor. Haftalık işin teklif kesimi gibi bir
sınırı yok, dolayısıyla geç başlamanın maliyeti sıfır.
