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
