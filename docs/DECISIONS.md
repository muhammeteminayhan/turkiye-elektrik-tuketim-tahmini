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

`percentage-consumption-info` gerçek il bazlı tüketim payı
(`consumptionRatioBasedOnProvince`) ve MWh cinsinden `generalTotal` veriyor.
Nüfus yerine gerçek tüketim payı kullanmak, sanayi yoğun illerin (Kocaeli
gibi) ağırlığını doğru yansıtıyor. EPİAŞ il listesinde İstanbul
"Istanbul-Asia" ve "Istanbul-Europe" olarak ikiye bölünmüş; tek bir hava
durumu noktası kullanıldığı için bu iki satırın payları toplanıyor.
