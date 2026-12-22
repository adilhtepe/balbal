# Miskal Türkçe eğitimi

[English](README.md) · **Türkçe**

## Google Colab ile hızlı yol

[![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adilhtepe/balbal/blob/miskal-turkce/miskal/notebooks/miskal_tr_colab.ipynb)

[`notebooks/miskal_tr_colab.ipynb`](../notebooks/miskal_tr_colab.ipynb) aşağıdaki adımların hepsini GPU'da sırayla yapar:
FLEURS + Common Voice indirme ve hazırlama, tokenizer, sıfırdan eğitim (Drive'a checkpoint, oturum kopunca devam),
değerlendirme ve `.lct2` dışa aktarma.

Komutları Miskal `Cargo.toml` dosyasının bulunduğu klasörden çalıştırın (Balbal içinde önce `cd miskal`). Python 3.12 ve
birbiriyle uyumlu PyTorch ile torchaudio kullanın. Eğitici tek cihazda çalışır, varsa CUDA'yı seçer; `--device cpu` ile
değiştirilebilir. Varsayılan dil Türkçedir (`--lang tr`); İngilizce için `--lang en` verin.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r training/requirements.txt
```

## 1. Manifest hazırlayın

Açık veriyle hazır yol: `python -m training.prepare_tr veri/ --fleurs --cv cv-corpus-XX-tr.tar.gz` FLEURS'u indirir, verdiğiniz
Common Voice arşivini açar, sesleri 16 kHz monoya çevirir ve `train.jsonl`, `dev.jsonl`, `test_*.jsonl` yazar. Common Voice'ta
`validated` kümesi kullanılır, dev/test'teki konuşmacılar ve cümleler eğitimden çıkarılır. Kendi verinizi kullanacaksanız:

Satır başına bir kayıt içeren UTF-8 JSON Lines dosyası. Göreli yollar manifestin bulunduğu klasöre göre çözülür.
Mono 16 kHz ses kullanın. Kayıtları kısa tutun ve benzer süreleri bir arada toplayın (dolgu ve RNN-T belleği azalır).

```json
{"audio":"klipler/001.wav","text":"Merhaba, nasılsınız?"}
{"audio":"klipler/002.wav","text":"Toplantı saat 14:30'da başlıyor."}
```

`text` ham yazılabilir: eğitici her metni `training/tr_text.py` ile miskal'ın çıktı biçimine getirir
(Türkçe küçük harf — `I → ı`, `İ → i` —, sayılar yazıyla, kesme işaretli ekler köke bitişik, noktalama yok):

```bash
python -m training.tr_text "Ankara'da 1.250 kişi, %40'ı İzmir'den."
# ankarada bin iki yüz elli kişi yüzde kırkı izmirden
```

Metinleriniz zaten normalleştirilmişse `--no-normalize` verin. Kısaltmalar (`km`, `tl`, `dr`) açılmaz; ses okunuşuyla
eşleşmesi için gerekiyorsa manifestte önceden yazıya dökün.

Açık Türkçe veri kaynakları: Common Voice (tr), FLEURS (tr_tr), MediaSpeech (tr).

## 2. Tokenizer

Türkçe modeller 2048 parçalı bir SentencePiece modeli kullanır (`miskal-tr.json`, `lm-tr.json`: `vocab_size: 2048`).
Yayımlanmış `spm-tren-2048-v1.model` elinizdeyse onu kullanın; yoksa kendi metninizden eğitin:

```bash
python -m training.spm_train train.jsonl tr.model --lang tr
# veya daha fazla metinle (satır başına bir cümle):
python -m training.spm_train metinler.txt tr.model --lang tr --plain
```

Tokenizer'ı akustik modelden önce, mümkün olduğunca çok ve çeşitli metinle eğitin; sonradan değiştirmek iki modelin de
yeniden eğitilmesini gerektirir.

## 3. Duman testi

```bash
python -m training.smoke tr.model --lang tr
```

Her model için iki sentetik kayıtla bir optimizer adımı atar, iki modeli geçici bir klasöre dışa aktarır ve yeniden yükler.
`--lct ./target/release/lct` eklerseniz Rust CLI'nin iki dosyayı da okuyabildiği de denetlenir.

## 4. Eğitim ve dışa aktarma

```bash
python -m training.train train.jsonl tr.model runs/tr --epochs 150 --batch-size 32 --workers 8 --resume
python -m training.eval_wer dev.jsonl --ckpt runs/tr/acoustic.pt --tokenizer tr.model     # ara ölçüm (PyTorch)
python -m training.export_v2 --ckpt runs/tr/acoustic.pt --out runs/tr/model.lct2 --pack3 --check
lct transcribe runs/tr/model.lct2 tr.model konusma.wav --preset tr

# isteğe bağlı harici dil modeli (yalnızca text alanı gerekir)
python -m training.train metin.jsonl tr.model runs/tr --lm --epochs 10
lct transcribe runs/tr/model.lct2 tr.model konusma.wav --preset tr --lm runs/tr/model.tlm
```

`--resume` çıktı klasöründeki checkpoint'ten (model, optimizer, adım) devam eder; `--save-every N` her N adımda
checkpoint yazar. `--epochs` değerini eğitim başladıktan sonra değiştirmeyin: öğrenme hızı çizelgesi toplam adıma göre kurulur.

Akustik eğitici, paylaşımlı Conformer çekirdeğinden iki ile sekiz arası geçiş örnekler. RNN-T kaybını son geçişteki, daha
önceki bir geçişteki ve geri besleme izdüşümündeki CTC kayıplarıyla birleştirir. Karışık bit nicemleme üçlü (ternary) ve
INT3 matrislerle başlar; INT4 eğitimi güncellemelerin son çeyreğinde başlar. Dışa aktarma, çözülen her tensörü nicemlenmiş
referansıyla karşılaştırır.

Dil modeli aynı tokenizer'ı kullanır. Uzun satırları eğitimden önce en fazla 255 parçaya bölün. Eğitici sınır tokenlarını
ekler ve sığ füzyon için bir TLM2 dosyası yazar.

## Notlar

- `miskal-tr.json`, yayımlanmış İngilizce modelin mimarisini 2048'lik sözlükle kullanır. Yayımlanmış miskal-tr'nin
  eğitim yapılandırması bu depoda yoktur; bu dosya bir başlangıç noktasıdır.
- miskal-tr-lm'deki model-içi (çarpanlarına ayrılmış) dil modeli bu tek cihazlı eğiticiyle eğitilmez; burada harici `.tlm`
  dil modeli eğitilir.
- İki komut da rastgele ağırlıklarla başlar ve kendi checkpoint'ini (`acoustic.pt`, `lm.pt`) her epoch sonunda üzerine
  yazar. Her çalıştırma için yeni bir klasör kullanın. Örnek çizelge bir başlangıç noktasıdır; yayımlanmış skorları yeniden
  üretmek özgün veriyi, eğitim çizelgesini ve checkpoint ortalamasını da gerektirir.
