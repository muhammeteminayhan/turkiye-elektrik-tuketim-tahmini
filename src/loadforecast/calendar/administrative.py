"""Administrative-leave and bridge days, each tied to a source.

These days are the hardest part of the Turkish calendar and the part no
library carries. They are granted by the Presidency -- sometimes as a
circular in the Resmi Gazete, more often as a letter from the Idari Isler
Baskanligi to every public institution -- so there is no single machine
readable register to pull. Each entry below was read off a page that names
the date, and the page is recorded with it.

Two evidence classes, kept apart on purpose:

``EXPLICIT``
    The source names the calendar date itself ("7 Haziran 2019 Cuma gunu tam
    gun idari izinli sayilacak").

``DERIVED``
    The source states the rule and the holiday dates but not the leave dates
    ("bayrami takip eden 3 gunluk sureyi de idari izin kapsamina aldik",
    with the bayram given as 30 Mart - 1 Nisan). The dates then follow by
    arithmetic, not by assumption. These are marked in ``name`` so a reader
    of the CSV can tell the two apart, and each was additionally checked
    against measured consumption: every one shows the weekday load drop a
    nationwide day off produces.

What is deliberately absent matters as much as what is here. Group-specific
leave -- the 2020 and 2021 circulars covering pregnant, chronically ill and
over-60 staff -- is not in this table: it excuses individuals without closing
workplaces, so it does not move national load the way a general day off does.
Pandemic restrictions are handled as a structural break, not as holidays.
Anomalous weekdays found in the load data but matched to no source are left
out entirely, however suggestive the dip: an invented day off would corrupt
exactly the days this model is measured on.
"""

from __future__ import annotations

from datetime import date

from loadforecast.calendar.holidays import TYPE_ADMIN_LEAVE, Holiday

EXPLICIT = "Idari izin"
DERIVED = "Idari izin (tarih kaynaktaki kurala gore turetildi)"

_NTV_2019 = "https://www.ntv.com.tr/turkiye/ramazan-bayrami-tatili-kac-gun,tba37igaYkm1fKYbxwdNZA"
_NTV_2021 = (
    "https://www.ntv.com.tr/turkiye/"
    "son-dakika-haberi-kamu-calisanlari-icin-idari-izin-karari,dmhOkjztlkuN5OhmkYqzyQ"
)
_TRT_2022 = (
    "https://www.trthaber.com/haber/guncel/"
    "bayram-tatili-kac-gun-bayram-tatili-ne-zaman-basliyor-ne-zaman-bitiyor-691305.html"
)
_NTV_2023 = "https://www.ntv.com.tr/turkiye/yeni-kabine-ilk-kez-toplaniyor,qkWXsTW-50GZtsVZktNJfw"
_CAPITAL_2024 = (
    "https://www.capital.com.tr/haberler/tum-haberler/"
    "idari-yazisi-gonderildi-kamuda-bayram-tatili-9-gun"
)
_TURKIYE_2024 = (
    "https://www.turkiyegazetesi.com.tr/haberler/"
    "2024-kurban-bayrami-tatili-persembe-ve-cuma-gununun-birlesmesiyle-9-gune-cikti-1044785"
)
_NTV_2025 = (
    "https://www.ntv.com.tr/turkiye/galeri-idari-izin-karari-"
    "ramazan-bayrami-tatili-9-gun-mu-uzatildi-mi-bayram-tatili-kac-gun-surecek,"
    "JpWD_FOrMEmBJssMwDXJww"
)
_MEMURLAR_2026 = (
    "https://www.memurlar.net/haber/1167174/kurban-bayrami-idari-izin-genelgesi-yayimlandi.html"
)


def _leave(day: str, source: str, *, name: str = EXPLICIT) -> Holiday:
    return Holiday(
        date=date.fromisoformat(day),
        name=name,
        type=TYPE_ADMIN_LEAVE,
        is_half_day=False,
        source_url=source,
    )


#: Verified general administrative-leave days, earliest first.
ADMINISTRATIVE_LEAVE: tuple[Holiday, ...] = (
    # Ramazan Bayrami 2019. The eve, 3 June, is a half day the library
    # already carries; only the full day after the block is new here.
    _leave("2019-06-07", _NTV_2019),
    # Ramazan Bayrami 2021, the two full days before the block.
    _leave("2021-05-10", _NTV_2021),
    _leave("2021-05-11", _NTV_2021),
    # Kurban Bayrami 2022, the two days between the block and 15 July.
    _leave("2022-07-13", _TRT_2022),
    _leave("2022-07-14", _TRT_2022),
    # Kurban Bayrami 2023. The source names 26 and 27 June; 27 June is the
    # library's half-day eve, so only 26 June is added.
    _leave("2023-06-26", _NTV_2023),
    # Ramazan Bayrami 2024, full day before the half-day eve of 9 April.
    _leave("2024-04-08", _CAPITAL_2024),
    # Kurban Bayrami 2024: source gives "2 gunluk sure" after a block that
    # runs 16-19 June, so 20-21 June.
    _leave("2024-06-20", _TURKIYE_2024, name=DERIVED),
    _leave("2024-06-21", _TURKIYE_2024, name=DERIVED),
    # Ramazan Bayrami 2025: source gives "3 gunluk sure" after a block that
    # runs 30 March - 1 April, so 2-4 April.
    _leave("2025-04-02", _NTV_2025, name=DERIVED),
    _leave("2025-04-03", _NTV_2025, name=DERIVED),
    _leave("2025-04-04", _NTV_2025, name=DERIVED),
    # Kurban Bayrami 2026, full day before the half-day eve of 26 May.
    _leave("2026-05-25", _MEMURLAR_2026),
)
