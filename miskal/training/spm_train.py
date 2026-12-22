"""Bir manifestin `text` alanlarından miskal için SentencePiece tokenizer eğitir.

    python -m training.spm_train train.jsonl tr.model --lang tr            # 2048 parça (miskal-tr)
    python -m training.spm_train metin.txt tr.model --lang tr --plain      # düz metin, satır başına bir cümle

Metin önce training.tr_text.normalize ile normalleştirilir (`--lang tr`). Parça sayısı model yapılandırmasındaki
vocab_size ile aynı olmalıdır (miskal-tr.json ve lm-tr.json: 2048).
"""

import argparse
import json
import tempfile
from pathlib import Path

import sentencepiece as spm

from .tr_text import normalize


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="JSONL manifest (text alanı) veya --plain ile düz metin")
    parser.add_argument("output", type=Path, help="yazılacak .model dosyası")
    parser.add_argument("--lang", choices=("tr", "en"), default="tr")
    parser.add_argument("--vocab-size", type=int, default=None, help="varsayılan: tr 2048, en 1024")
    parser.add_argument("--plain", action="store_true", help="kaynak satır başına bir cümle içeren düz metin")
    parser.add_argument("--no-normalize", action="store_true", help="metin zaten normalleştirilmiş")
    args = parser.parse_args()
    vocab = args.vocab_size or (2048 if args.lang == "tr" else 1024)

    with args.source.open(encoding="utf-8") as f, tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt",
                                                                              delete=False) as out:
        count = 0
        for line in f:
            if not line.strip():
                continue
            text = line if args.plain else json.loads(line)["text"]
            if args.lang == "tr" and not args.no_normalize:
                text = normalize(text)
            text = " ".join(text.split())
            if text:
                print(text, file=out)
                count += 1
    if not count:
        parser.error("kaynakta metin yok")
    prefix = str(args.output.with_suffix(""))
    spm.SentencePieceTrainer.train(
        input=out.name,
        model_prefix=prefix,
        vocab_size=vocab,
        model_type="unigram",
        character_coverage=1.0,  # ç ğ ı ö ş ü dahil her harf kapsanır
        byte_fallback=True,
        normalization_rule_name="identity",  # Türkçe normalleştirme zaten yapıldı; NFKC i/ı'yı bozmasın
        input_sentence_size=5_000_000,
        shuffle_input_sentence=True,
    )
    Path(out.name).unlink()
    produced = Path(prefix + ".model")
    if produced != args.output:
        produced.replace(args.output)
    print(f"{args.output}: {vocab} parça, {count} cümle")


if __name__ == "__main__":
    main()
