# Türkiye Elektrik Tüketim Tahmini — gün öncesi, olasılıksal

> **In English, briefly.** This project forecasts Türkiye's hourly electricity
> consumption a day ahead and probabilistically: every morning at 10:00 local
> time it publishes P10/P50/P90 for each of the next day's 24 hours. It is
> evaluated with a leakage-free walk-forward backtest against the official
> EPİAŞ load plan, it runs daily in GitHub Actions, and its live score is
> published in this repository rather than claimed in prose. The point is
> engineering discipline — the leakage gate, the Turkish calendar and
> timezone traps, a business metric, and a score anyone can audit — not model
> complexity.

---

## 1. Ne yapar

Her sabah yerel saat 10:00'da, **ertesi günün 24 saati için** Türkiye'nin
saatlik elektrik tüketimini tahmin eder. Tek bir sayı değil, **üç kantil**
üretir: P10, P50, P90. Yani "yarın saat 19:00'da tüketim şu kadar olacak"
demez; "şu kadar olacak, ve %80 olasılıkla şu aralıkta kalacak" der.

"10:00" bir **bilgi kesimidir**, bir takvim randevusu değil: kapı, kodun
hangi saatte koştuğuna bakmaz, yalnızca o günün 10:00'ına kadar yayımlanmış
değerleri geçirir. Bu yüzden iş akışı 10:47'de koşsa da, elle 15:30'da
koşsa da model aynı veriyi görür. Dosyalar koşunun gerçek saatini
(`issued_at_utc`) ayrıca kaydeder.

Tek istisna, kapıdan **önce** koşmaktır: kapının geçirdiği bir değer
henüz yayımlanmamışsa gelmez. Bu yön sadece eksik veri üretir, sızdırma
değil — ama aynı günün tahminini yeniden üretilemez kılar. Günlük iş bu
yüzden 10:00'dan sonra koşuyor; ölçümü `docs/DECISIONS.md` içinde.

Tahminler `forecasts/` altına yazılır ve commit edilir. Her dosya, tahmin
ettiği günden **önce** tarihlidir — yani iddia, sonucu bilinmeden önce
kayda geçer ve git geçmişinden doğrulanabilir.

## 2. Neden böyle kuruldu

Bir yük tahmin modeli yazmak kolaydır. Zor olan, o modelin **tahmin anında
gerçekten elde edilebilir** bilgiyle çalıştığını kanıtlamaktır. Bu projenin
ağırlığı orada:

- **Sızıntı kapısı.** Her özellik, okumak üzere olduğu zaman damgalarını tek
  bir merkezden geçirir. Üç yayın biçimi (yuvarlanan besleme, günlük parti,
  sabit önden tahmin) ayrı ayrı modellenmiştir ve yalnızca sonuncusu hedef
  gününe ait değer verebilir.
- **Hedef tarafı da kapalı.** Satırlar D gününde üretilip D+1 ile
  etiketlendiği için `issue_date < B` filtresi yetmez; eğitim satırları da
  aynı kapıdan geçer. Bariz filtrenin gerçekten sızdırdığı testle gösterilmiştir.
- **Türkiye'ye özgü tuzaklar.** Dinî bayramların kayan tarihleri, arife
  yarım günleri, köprü günleri, Ramazan, pandemi dönemi, 6 Şubat 2023
  depremlerinin kalıcı talep etkisi — ve Türkiye'nin Eylül 2016'dan beri
  kalıcı UTC+03:00 oluşu.
- **İş metriği.** MAPE bir mühendislik ölçüsü; dengesizlik maliyeti ise
  hatanın parasal karşılığı. İkisi de raporlanır.
- **Yayımlanmış skor.** Geriye dönük test, hoşa gidene kadar sessizce yeniden
  koşulabilir. Yayımlanmış bir tahmin koşulamaz.

## 3. Mimari

```mermaid
flowchart TD
    subgraph kaynaklar["Kaynaklar"]
        E["EPİAŞ Şeffaflık<br/>tüketim, yük planı, PTF, SMF"]
        O["Open-Meteo<br/>forecast / analysis / archive"]
    end

    E --> I["ingest<br/>artımlı, idempotent<br/>yayın gecikmesindeki<br/>saatler atılır"]
    O --> I
    I --> S[("data/raw<br/>commit edilmez")]

    S --> G{{"cutoff kapısı<br/>ne zaman yayımlandı?"}}
    G -->|geçen| F["features<br/>takvim + yük gecikmeleri<br/>+ hava"]
    G -->|geçmeyen| X["LeakageError"]

    F --> M[("features.parquet")]
    M --> T["trainable_rows<br/>hedef tarafı kapısı"]
    T --> L["LightGBM kantil<br/>fold-dışı kalibrasyon"]

    L --> W["walk-forward<br/>geriye dönük test"]
    L --> P["günlük tahmin"]

    W --> R1[("reports/<br/>backtest_summary.json")]
    P --> R2[("forecasts/<br/>YYYY-MM-DD.csv")]
    R2 --> V["evaluate-live<br/>yalnızca sonucu gelmiş saatler"]
    V --> R3[("reports/<br/>live_metrics.json")]
    R3 --> D["check-drift"]

    R1 --> RM["README blokları<br/>+ docs/img"]
    R3 --> RM

    N["N-HiTS<br/>yalnız karşılaştırmada"] -.-> W
```

## 4. Veri kaynakları

| Kaynak | Seri | Yayın biçimi |
|---|---|---|
| EPİAŞ Şeffaflık | Gerçekleşen tüketim | Yuvarlanan besleme, ölçülen yayın gecikmesiyle |
| EPİAŞ Şeffaflık | Yük planı (resmî tahmin) | Günlük parti, D gününde D+1 için |
| EPİAŞ Şeffaflık | PTF (piyasa takas fiyatı) | Günlük parti, 14:00'te D+1 için |
| EPİAŞ Şeffaflık | SMF (sistem marjinal fiyatı) | Yuvarlanan besleme, ölçülen gecikmeyle |
| Open-Meteo | `forecast` (önceki koşular) | Sabit önden tahmin — **tek dürüst hava kaynağı** |
| Open-Meteo | `analysis`, `archive` | Yalnızca sızıntı deneyinde |

Ham veri depoya konmaz (`data/` gitignore'da). Depoya yalnızca bu projenin
kendi ürettiği tahminler, metrikler ve grafikler girer. Tek istisna
`data/reference/`: tatil takvimi ve il ağırlıkları — ikisi de bu projenin
türettiği küçük tablolar, kaynak URL'leri dosyanın içinde.

Her serinin yayın gecikmesi `ingest/epias.py` içinde, nasıl ölçüldüğü
yorumuyla birlikte durur; çekim sırasında o pencereye düşen saatler geçici
kabul edilip atılır. Yarım dolu bir son saat, modelin hatası gibi okunur —
bu bir kez gerçekten oldu, sonra kapatıldı.

Hava, il bazında çekilip **tüketim ağırlıklı** ulusal ortalamaya indirgenir.
İller tam ağırlığı taşımıyorsa sonuç NaN olur, yeniden normalize edilmez:
İstanbul tek başına ağırlığın üçte birine yakındır ve onsuz hesaplanan bir
"ulusal ortalama" ulusal değildir.

## 5. Sızıntı kontrolü ve ölçümü

Kapı, bir değerin **ne zaman** yayımlandığını dayatır — **neyin** ürettiğini
değil. Bu bilinçli bir sınırdır: ERA5 gerçekleşen sıcaklıklarını tahmin
yuvasına koymak bütün kontrollerden geçer. Tam da bu yüzden sızıntının
değeri bir testle değil, bir **deneyle** ölçülür:

<!-- LEAKAGE_START -->
**Pencere:** 2021-04-01 – 2026-12-02, 2050 ortak tahmin günü. Aynı boru hattı, aynı saatler; yalnızca hedef günün sıcaklık kaynağı değişiyor.

| Varyant | Hava kaynağı | Dürüst mü | MAPE | Avantaj |
|---|---|---|---|---|
| `archive` | archive | hayır | %2,461 | +%2,0 |
| `analysis` | analysis | hayır | %2,481 | +%1,2 |
| `forecast` | forecast | **evet** | %2,511 | %0,0 |
<!-- LEAKAGE_END -->

## 6. Model

- **LightGBM kantil regresyonu**, kantil başına bir booster
  (`objective="quantile"`), kesişmeye karşı tahmin sonrası sıralama.
- Erken durdurma, zaman sıralı bir doğrulama kuyruğunda.
- **Fold-dışı (çapraz) kalibrasyon**: eğitim penceresi bloklara bölünür, her
  blok kendisinden öncekilerle eğitilmiş bir gölge modelle tahmin edilir,
  aralık düzeltmesi o artıklardan ölçülür. Komşu kuyruk, boosterların
  seçildiği satırlara bitişik olduğu için iyimser biçimde dar bant verir.
- **N-HiTS**, yalnızca geriye dönük karşılaştırmada. Günlük iş tablosal
  kalır, böylece her sabah torch indirilmez.

Karşılaştırma tabanları: mevsimsel naive (geçen haftanın aynı saati) ve
**resmî EPİAŞ yük planı**.

> Karşılaştırma simetrik değildir ve bu bizim lehimizedir: resmî plan hedef
> gün için 14:00'te yayımlanır, bu proje 10:00'da tahmin eder. Yani dört saat
> daha erken tahmin ediyoruz. Gizlenmiyor, yazılıyor.

### LightGBM'e karşı N-HiTS

Benzer emekle eğitilmiş iki model, aynı sızıntı kapısının arkasında:

<!-- COMPARISON_START -->
**Pencere:** 2025-01-01 – 2026-12-02 (701 gün). Yalnızca iki modelin de tahmin verdiği saatler puanlanır.

| Model | MAPE | MAE (MWh) | Kapsama | Bant (MWh) | Pinball | Resmî plana karşı |
|---|---|---|---|---|---|---|
| LightGBM kantil | %2,285 | 917 | %83,9 | 3930 | 318,4 | +%20,2 |
| N-HiTS | %3,015 | 1184 | %43,6 | 1426 | 463,8 | -%5,2 |
<!-- COMPARISON_END -->

Bu tablonun penceresi 7. bölümdeki ile aynı değil (N-HiTS daha kısa bir
pencerede koştu), o yüzden LightGBM'in buradaki kapsaması da oradakinden
farklı çıkıyor — nedeni 14. bölümdeki ilk maddedir. Karşılaştırmanın kendisi
yine de adil: iki model aynı saatlerde puanlanıyor.

Sonuç tabloda görünenden daha nettir: N-HiTS yalnızca noktada değil, **aralıkta
da** kaybeder. MQLoss ile eğitilen bantları nominalin çok altında kapsar, yani
kendine olduğundan fazla güvenir. Daha büyük bir bütçeyle, daha uzun girdi
penceresiyle veya hava değişkenlerini de ağa vererek bunun iyileşmesi
beklenebilir — ama bu projenin sorusu "N-HiTS ne kadar iyi olabilir" değil,
"günlük işi hangi model taşımalı" idi. Cevap tablosal modeldir
([ADR 0005](docs/adr/0005-nhits-yalniz-karsilastirmada.md)).

## 7. Geriye dönük test sonuçları

Yuvarlanan köken (rolling-origin) walk-forward; her fold yalnızca kendi
tahmin anında yayımlanmış veriyle eğitilir.

<!-- BACKTEST_START -->
**Pencere:** 2023-01-01 – 2026-12-04 (1412 tahmin günü, nominal kapsama %80)

| Model | MAPE | MAE (MWh) | Kapsama | Pinball | Resmî plana karşı |
|---|---|---|---|---|---|
| LightGBM kantil | %2,438 | 949 | %80,5 | 330,1 | +%18,8 |
| Mevsimsel naive | %5,167 | 1952 | %76,4 | 693,6 | -%72,1 |

**Basitleştirilmiş dengesizlik maliyeti** (ortak saatler):

| Kaynak | Toplam (TRY) | Hata MWh'i başına | En iyiye fark |
|---|---|---|---|
| LightGBM kantil | 15.550.897.082 | 484,3 | %0,0 |
| Mevsimsel naive | 33.987.135.994 | 514,7 | +%118,6 |
| Resmî EPİAŞ planı | 19.422.278.083 | 491,7 | +%24,9 |

_Hesap temeli: Σ |hata MWh| × |PTF − SMF|. **Basitleştirilmiş**: yön, yasal 0,97/1,03 katsayıları, KÜPST ve portföy netleştirmesi hesaba katılmaz. Raporun kendi ifadesi `reports/backtest_summary.json` içindedir._
<!-- BACKTEST_END -->

## 8. Canlı skor

`forecasts/` altındaki yayımlanmış tahminlerin, sonucu gelmiş saatlerdeki
puanı. Sonucu beklenen saatler ayrıca sayılır; onları sessizce düşüren bir
skor, boru hattı her yayımlayamadığında iyileşirdi.

<!-- LIVE_METRICS_START -->
**Pencere:** 2026-12-04 – 2026-12-22 (11 puanlanmış gün, 257 saat; 31 saat sonucunu bekliyor)

| Ölçüt | Değer |
|---|---|
| MAPE | %3,136 |
| MAE | 1376 MWh |
| P10–P90 kapsama | %59,5 |
| Pinball | 471,7 |
| Resmî plana karşı | -%29,3 |
<!-- LIVE_METRICS_END -->

## 9. Grafikler

| | |
|---|---|
| ![Örnek hafta](docs/img/ornek_hafta.png) | ![Kalibrasyon](docs/img/kalibrasyon.png) |
| Gün öncesi tahmin, aralık ve gerçekleşen. Hafta, puanlanan dönemin **orta noktası** — mekanik seçim, kiraz toplama değil. | İddia edilen kantil ile gözlenen oran. Tek bir kapsama sayısının gizlediğini gösterir. |
| ![Saate göre hata](docs/img/saate_gore_hata.png) | ![Gün tipine göre hata](docs/img/gun_tipine_gore_hata.png) |
| Saat bazında MAPE, resmî planla yan yana. Başlık tablodan türetilir. | Gün tipine göre. Modelin **kaybettiği** yer de burada görünür. |

![Aylık hata](docs/img/aylik_hata.png)

Kısmi aylar çizilmez: iki günlük bir ay, otuz günlük ayların yanında modelin
dağıldığı gibi okunur.

## 10. Kurulum

```bash
git clone https://github.com/muhammeteminayhan/turkiye-elektrik-tuketim-tahmini
cd turkiye-elektrik-tuketim-tahmini
uv sync                 # N-HiTS için: uv sync --extra dl
cp .env.example .env    # EPİAŞ kullanıcı adı ve şifrenizi doldurun
```

`.env` gitignore içindedir ve asla commit edilmez.

## 11. Kullanım

```bash
uv run loadforecast ingest epias          # kaynak veriyi çek (artımlı)
uv run loadforecast ingest weather
uv run loadforecast build-features        # matrisi kur
uv run loadforecast forecast              # bugünün tahminini yayımla
uv run loadforecast evaluate-live         # sonucu gelmiş saatleri puanla
uv run loadforecast check-drift           # canlı skoru geriye dönük testle kıyasla
uv run loadforecast report readme         # README bloklarını tazele
uv run loadforecast backtest              # geriye dönük testi koş (yavaş)
uv run loadforecast backtest --compare-nhits   # N-HiTS karşılaştırması
```

Tam liste: `uv run loadforecast --help`.

## 12. Otomasyon

| İş akışı | Ne zaman | Ne yapar |
|---|---|---|
| `daily-forecast` | 07:47 UTC (10:47 TR) | Çek → matris → tahmin → puanla → commit |
| `weekly-retrain` | Pazartesi 09:13 UTC (12:13 TR) | Yeniden uyum, model kartı, veri raporları |
| `ci` | Her push ve PR | ruff + pytest, kapsam eşiği |

Secret yoksa canlı işler **temiz atlar**; bir fork'un Actions sekmesinde
kırmızı çarpı bırakmaz. Canlı MAPE geriye dönük testten belirgin saparsa
otomatik issue açılır — ama yeterli puanlanmış gün birikmeden hüküm verilmez.

## 13. Metriklerin kaynağı

Bu dosyadaki **hiçbir sayı elle yazılmamıştır.** İşaretli blokların
(`<!-- ..._START -->`) arası `reports/*.json` dosyalarından üretilir;
`loadforecast report readme` yeniler, günlük iş akışı her sabah koşar.
Doğru olmaktan çıkan bir iddia, sessizce eskimek yerine görünmez olur.

## 14. Bilinen sınırlar

Kapatılmamış açıklar, gizlenmeden:

- **Kapsama yıllar arasında dalgalanıyor.** Tam pencerede nominale oturuyor,
  ama yıl bazında yayılım var. Ortalama doğru, rejimler değil. Sıradaki
  kaldıraç sabit uzunlukta kayan eğitim penceresi — ölçülmediği için iddia
  edilmiyor.
- **Medyan hafif yanlı.** P50'nin altında kalan gözlem oranı nominal %50'nin
  biraz altında; model sistematik olarak az da olsa düşük tahmin ediyor.
- **Tatil ve yarım günlerde hata belirgin yüksek.** Yarım günlerde resmî plan
  bu modeli yeniyor. Gözlem sayısı az, ama fark gerçek.
- **Resmî planın yayın saati ölçülmüş değil**, gün öncesi piyasa takviminden
  türetilmiş bir kabul. 10:00'dan önceyse plan meşru bir özellik hâline gelir
  ve karşılaştırmanın çerçevesi değişir. Canlı koşu bunu yerleşik kılacak.
- **Matriste 22 günlük bir boşluk var** (2023-12-29 … 2024-01-19). Nedeni
  model değil kaynak: Open-Meteo'nun `previous-runs` ucu geçmiş koşuları
  sınırlı süre tutuyor, o aralık için dürüst bir gün öncesi hava tahmini
  elde edilemiyor. Uydurulmuş hava yerine o günler atlandı; bu yüzden
  2024 Ocak aylık grafikte yok ve N-HiTS karşılaştırma penceresi kısa.
- **Dengesizlik maliyeti basitleştirilmiştir**: yön, yasal 0,97/1,03
  katsayıları, KÜPST ve portföy netleştirmesi hesaba katılmaz. Her maliyet
  rakamı bu cümleyle birlikte yayımlanır.
- **N-HiTS mütevazı bir bütçeyle eğitilir.** Benzer emekle eğitilmiş iki
  modelin adil karşılaştırmasıdır; ulaşılabilir en iyi N-HiTS araştırması
  değil.

## 15. Kararlar

Her önemli karar, gerekçesi ve **çürütülmüş alternatifleriyle** birlikte
kayıtlıdır:

- [`docs/DECISIONS.md`](docs/DECISIONS.md) — faz faz, ölçümleriyle
- [`docs/adr/`](docs/adr/) — mimari karar kayıtları

Okumaya değer olanlar: sızıntı kapısının neden tek merkezden geçtiği
([ADR 0002](docs/adr/0002-sizinti-kapisi-tek-merkezden.md)), görünmeyen hedef
tarafı sızıntısı ([ADR 0003](docs/adr/0003-hedef-tarafi-sizintisi.md)), ve
kapsama açığını kapatmadan önce **çürütülen iki hipotez**
([ADR 0004](docs/adr/0004-aralik-kalibrasyonu.md)).

## Lisans

MIT. Bkz. [LICENSE](LICENSE).

EPİAŞ Şeffaflık Platformu verisi kendi kullanım koşullarına tabidir ve bu
depoda yeniden dağıtılmaz.
