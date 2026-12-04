# ADR 0006: Yayımlanan tahminler depoda durur, canlı skor ayrı raporlanır

- **Durum:** Kabul edildi
- **Tarih:** 2026-12-04
- **Bağlam fazı:** Faz 6 (CLI ve otomasyon)

## Bağlam

Geriye dönük test "ne olurdu" der. Hoşa gidene kadar sessizce yeniden
koşulabilir, ve kimse farkı anlamaz. Bu projenin ayırt edici iddiası ise
canlı çalışıp gerçek skorunu yayımlaması; o iddianın ispatlanabilir olması
gerekiyor.

Ham EPİAŞ ve Open-Meteo verisi depoya konmuyor (`data/` gitignore'da): hem
yeniden dağıtım koşulları hem depo boyutu.

## Karar

`forecasts/` altına **her tahmin için bir dosya** yazılır ve commit edilir;
yanında neyin ürettiğini söyleyen bir `.json`. Dosya tahmin günüyle
adlandırılır, yani tahmin ettiği sonuçtan **önce** tarihlidir ve depoyu
klonlayan herkes git geçmişinden doğrulayabilir.

Dosya yalnızca iddiayı taşır: zaman damgası, kantiller, model adı, yayın anı.
Özellikler girmez — hem gerçekleşen tüketimin bütün gecikmelerini commit'lemek
olurdu, hem gürültü.

Canlı skor (`reports/live_metrics.json`) geriye dönük test sayılarından
**ayrı** durur, onlara karıştırılmaz.

Üç durum ayrı ayrı raporlanır:

- `no forecasts published yet` — boru hattı arızası,
- `published, but no outcome has arrived yet` — her sabahki normal hâl,
- `scored` — puanlanmış.

Yalnızca sonucu gelmiş saatler puanlanır ve **bekleyen saatler sayılır**
(`awaiting_outcome_hours`). Onları sessizce düşüren bir skor, boru hattı her
yayımlayamadığında iyileşirdi.

## Sonuçlar

Olumlu: iddia denetlenebilir. Bozulma alarmı (`check-drift`) canlı MAPE'yi
geriye dönük test MAPE'siyle kıyaslıyor, ama 14 puanlanmış gün dolmadan hüküm
vermiyor — dört günle ateşlenen bir alarm, bakımcıya alarmları yok saymayı
öğretir — ve okuyamadığı bir rapor için "geçti" demiyor.

Olumsuz: depo her gün bir commit büyüyor. Yılda ~365 küçük CSV; kabul
edilebilir.

**Geçmişe dönük doldurma yapılmaz.** Bugün dün için bir "tahmin" üretip
`forecasts/` altına koymak, sonucu bilinirken tarihi geriye atmak olurdu —
dosyaların sonucundan önce tarihli olması bu dizinin tek anlamı. Canlı kayıt,
iş akışı koşmaya başladığı günden itibaren birikir.
