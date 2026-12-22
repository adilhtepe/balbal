"""Türkçe eğitim verisini hazırlar: FLEURS (tr_tr) ve Common Voice (tr) -> 16 kHz mono WAV + JSONL manifestler.

    python -m training.prepare_tr veri/ --fleurs --cv cv-corpus-XX-tr.tar.gz
    python -m training.prepare_tr veri/ --fleurs --cv cv-corpus-XX/tr/          # açılmış klasör de olur

Yazılanlar (veri/ altında):
    train.jsonl        FLEURS train + Common Voice (validated, dev/test konuşmacı ve cümleleri hariç)
    dev.jsonl          FLEURS dev + Common Voice dev
    test_fleurs.jsonl  FLEURS test
    test_cv.jsonl      Common Voice test
Her satır: {"id", "audio" (manifeste göre), "audio_path" (mutlak; lct manifest için), "text" (normalleştirilmiş), "duration"}

FLEURS Hugging Face'ten doğrudan indirilir. Common Voice'u Mozilla'nın sitesinden (Mozilla Data Collective) indirip yolunu
verin; indirme için hesap açıp kullanım koşullarını kabul etmeniz gerekir. MP3 -> WAV dönüşümü için ffmpeg gerekir.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

from .tr_text import normalize

FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/tr_tr"
csv.field_size_limit(sys.maxsize)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def fetch(url, target):
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    log(f"indiriliyor: {url}")
    tmp = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "miskal-prepare"}), timeout=120) as r, \
            open(tmp, "wb") as out:
        while block := r.read(1 << 20):
            out.write(block)
    tmp.replace(target)
    return target


TRAIN_FORMAT = "flac"


def ext(split):
    """Eğitim seti FLAC (yarı yer; eğitici soundfile ile okur), dev/test WAV (lct CLI yalnızca WAV okur)."""
    return "." + TRAIN_FORMAT if split == "train" else ".wav"


def to_wav(src, dst):
    """Herhangi bir ses dosyasını 16 kHz mono 16 bit WAV/FLAC'a çevirir; süreyi döndürür."""
    if not dst.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp" + dst.suffix)
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-ar", "16000",
                        "-sample_fmt", "s16", str(tmp)], check=True)
        tmp.replace(dst)
    return sf.info(dst).duration


def row(out, wav, text, duration, ident):
    return {"id": ident, "audio": os.path.relpath(wav, out), "audio_path": str(wav.resolve()), "text": text,
            "duration": round(duration, 3)}


def fleurs(out, jobs):
    """FLEURS tr_tr: {split: [satırlar]}. Ses zaten 16 kHz WAV'dır ama yine de biçim denetimi için dönüştürülür."""
    raw = out / "kaynak" / "fleurs"
    result = {}
    for split in ("train", "dev", "test"):
        tsv = fetch(f"{FLEURS}/{split}.tsv", raw / f"{split}.tsv")
        tar = fetch(f"{FLEURS}/audio/{split}.tar.gz", raw / f"{split}.tar.gz")
        audio_dir = raw / f"{split}-ses"
        if not (audio_dir / ".tamam").is_file():
            log(f"açılıyor: {tar}")
            with tarfile.open(tar) as t:
                t.extractall(audio_dir, filter="data")
            (audio_dir / ".tamam").touch()
        files = {p.name: p for p in audio_dir.rglob("*.wav")}
        items = []
        with open(tsv, encoding="utf-8") as f:
            for cols in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                name, raw_text = cols[1], cols[2]
                if name in files:
                    items.append((files[name], out / "wav" / "fleurs" / split / (Path(name).stem + ext(split)),
                                  normalize(raw_text), f"fleurs-{split}-{name}"))
        result[split] = convert(out, items, jobs)
        log(f"FLEURS {split}: {len(result[split])} kayıt")
    return result


def common_voice(out, source, jobs, use_validated):
    source = Path(source)
    if source.is_file():
        root = out / "kaynak" / "cv"
        if not any(root.rglob("validated.tsv")):
            log(f"açılıyor: {source}")
            with tarfile.open(source) as t:
                t.extractall(root, filter="data")
        source = root
    tsvs = list(source.rglob("validated.tsv")) or list(source.rglob("train.tsv"))
    if not tsvs:
        raise SystemExit(f"{source}: Common Voice tsv dosyaları bulunamadı")
    base = tsvs[0].parent

    def read(name):
        p = base / name
        if not p.is_file():
            return []
        with open(p, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))

    dev, test = read("dev.tsv"), read("test.tsv")
    held = dev + test
    held_speakers = {r["client_id"] for r in held}
    held_sentences = {normalize(r["sentence"]) for r in held}
    if use_validated and (base / "validated.tsv").is_file():
        train = [r for r in read("validated.tsv") if r["client_id"] not in held_speakers
                 and normalize(r["sentence"]) not in held_sentences]
    else:
        train = read("train.tsv")
    result = {}
    for split, rows in (("train", train), ("dev", dev), ("test", test)):
        items = [(base / "clips" / r["path"], out / "wav" / "cv" / split / (Path(r["path"]).stem + ext(split)),
                  normalize(r["sentence"]), f"cv-{split}-{Path(r['path']).stem}") for r in rows]
        result[split] = convert(out, items, jobs)
        log(f"Common Voice {split}: {len(result[split])} kayıt")
    return result


LIMIT = 0


def convert(out, items, jobs, min_s=0.5, max_s=20.0):
    if LIMIT:
        items = items[:LIMIT]
    def one(item):
        src, dst, text, ident = item
        if not text:
            return None
        try:
            duration = to_wav(src, dst)
        except (subprocess.CalledProcessError, RuntimeError) as e:
            log(f"atlandı: {src}: {e}")
            return None
        if not min_s <= duration <= max_s:
            return None
        return row(out, dst, text, duration, ident)

    with ThreadPoolExecutor(jobs) as pool:
        return [r for r in pool.map(one, items, chunksize=32) if r]


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)
    hours = sum(r["duration"] for r in rows) / 3600
    log(f"{path}: {len(rows)} kayıt, {hours:.1f} saat")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fleurs", action="store_true", help="FLEURS tr_tr'yi indir ve ekle")
    parser.add_argument("--cv", help="Common Voice Türkçe arşivi (.tar.gz) veya açılmış klasörü")
    parser.add_argument("--cv-train-only", action="store_true",
                        help="validated.tsv yerine yalnızca train.tsv kullan (daha az veri)")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--train-format", choices=("flac", "wav"), default="flac")
    parser.add_argument("--limit", type=int, default=0, help="kaynak ve bölüm başına en çok bu kadar kayıt (deneme için)")
    args = parser.parse_args()
    global TRAIN_FORMAT, LIMIT
    TRAIN_FORMAT, LIMIT = args.train_format, args.limit
    if not args.fleurs and not args.cv:
        parser.error("en az bir kaynak verin: --fleurs ve/veya --cv")
    args.output.mkdir(parents=True, exist_ok=True)
    sets = []
    if args.fleurs:
        sets.append(("fleurs", fleurs(args.output, args.jobs)))
    if args.cv:
        sets.append(("cv", common_voice(args.output, args.cv, args.jobs, not args.cv_train_only)))
    write(args.output / "train.jsonl", [r for _, s in sets for r in s["train"]])
    write(args.output / "dev.jsonl", [r for _, s in sets for r in s["dev"]])
    for name, s in sets:
        write(args.output / f"test_{name}.jsonl", s["test"])


if __name__ == "__main__":
    main()
