"""Türkçe metin normalleştirme: miskal'ın çıktı biçimine (küçük harf, sayılar yazıyla, noktalama yok) getirir.

    python -m training.tr_text "Ankara'da 1.250 kişi, %40'ı İzmir'den."
    -> ankarada bin iki yüz elli kişi yüzde kırkı izmirden

Eğitim manifestindeki `text` alanları ve tokenizer eğitimi için aynı işlev kullanılır, böylece model ile
dil modeli aynı yazımı görür.
"""

import re
import sys
import unicodedata

ONES = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
TENS = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]
SCALES = ["", "bin", "milyon", "milyar", "trilyon", "katrilyon"]

# Şapkalı harfler günlük yazımda çoğu zaman düz yazılır; tutarlılık için düzleştirilir.
CIRCUMFLEX = str.maketrans({"â": "a", "î": "i", "û": "u", "Â": "A", "Î": "İ", "Û": "U"})
APOSTROPHES = "'’ʼ‘`´"
SYMBOLS = {"&": " ve ", "+": " artı ", "=": " eşittir ", "€": " avro ", "$": " dolar ", "₺": " lira ", "°": " derece "}


def _below_thousand(n):
    hundreds, rest = divmod(n, 100)
    words = []
    if hundreds:
        words += ([] if hundreds == 1 else [ONES[hundreds]]) + ["yüz"]
    tens, ones = divmod(rest, 10)
    words += [w for w in (TENS[tens], ONES[ones]) if w]
    return words


def number_words(n):
    """Tamsayıyı Türkçe sözcüklere çevirir: 1999 -> 'bin dokuz yüz doksan dokuz'."""
    if n == 0:
        return "sıfır"
    if n < 0:
        return "eksi " + number_words(-n)
    groups = []
    while n:
        n, g = divmod(n, 1000)
        groups.append(g)
    if len(groups) > len(SCALES):
        raise ValueError("sayı çok büyük")
    words = []
    for i in reversed(range(len(groups))):
        g = groups[i]
        if not g:
            continue
        if i == 1 and g == 1:
            words.append("bin")  # "bir bin" denmez
        else:
            words += _below_thousand(g) + ([SCALES[i]] if i else [])
    return " ".join(words)


def digits_words(s):
    """Baştaki sıfırlar okunur: '05' -> 'sıfır beş'."""
    lead = len(s) - len(s.lstrip("0"))
    head = ["sıfır"] * (lead if s.strip("0") else len(s) - 1)
    return " ".join(head + [number_words(int(s))]) if s else ""


def tr_lower(text):
    """Türkçe küçük harf: I -> ı, İ -> i (str.lower bunları yanlış çevirir)."""
    text = text.replace("I", "ı").replace("İ", "i")
    return unicodedata.normalize("NFC", text.lower()).replace("i̇", "i")


_NUMBER = re.compile(r"(?<![\w])(-?)(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d+))?")
_TIME = re.compile(r"\b(\d{1,2})[:.](\d{2})\b(?!\.\d)")
_PERCENT = re.compile(r"%\s*(\d[\d.,]*)")


def _tail(match):
    """Sayıdan sonra kesme işaretli ek geliyorsa boşluk bırakma (40'ı -> kırkı)."""
    rest = match.string[match.end():match.end() + 1]
    return "" if rest and rest in APOSTROPHES else " "


def _number(match):
    sign, whole, frac = match.groups()
    words = digits_words(whole.replace(".", "")) if len(whole) > 1 and whole.startswith("0") else number_words(
        int(whole.replace(".", "")))
    if frac:
        words += " virgül " + digits_words(frac)
    return f" {'eksi ' if sign else ''}{words}{_tail(match)}"


def normalize(text, flatten_circumflex=True):
    """Ham Türkçe metni miskal hedef biçimine getirir."""
    text = unicodedata.normalize("NFC", text)
    if flatten_circumflex:
        text = text.translate(CIRCUMFLEX)
    text = _PERCENT.sub(lambda m: f" yüzde {m.group(1)}{_tail(m)}", text)
    text = _TIME.sub(lambda m: f" {int(m.group(1))} {m.group(2)}{_tail(m)}" if int(m.group(1)) < 24 and int(m.group(2)) < 60
                     else m.group(0), text)
    for sym, word in SYMBOLS.items():
        text = text.replace(sym, word)
    text = _NUMBER.sub(_number, text)
    text = tr_lower(text)
    # Kesme işareti eki köke bağlar: ankara'da -> ankarada
    text = re.sub(f"(\\w)[{APOSTROPHES}](\\w)", r"\1\2", text)
    # Harf ve boşluk dışındaki her şey (noktalama, tire, tırnak) boşluk olur
    text = "".join(ch if ch.isalpha() or ch.isspace() else " " for ch in text)
    return " ".join(text.split())


if __name__ == "__main__":
    lines = sys.argv[1:] or sys.stdin
    for line in lines:
        print(normalize(line))
