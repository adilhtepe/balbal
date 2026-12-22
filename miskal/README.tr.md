# miskal

[English](README.md) · **Türkçe**

**miskal** için CPU çalışma ortamı: küçük konuşma tanıma modellerinden oluşan bir aile (Türkçe ve İngilizce, 6–8 MB).
Rust ile yazıldı: WAV girer, metin çıkar; çalışırken Python, PyTorch ya da ONNX gerekmez. Tek bir 1,6 MB'lık ikili dosya,
bir `.lct2` model dosyası (miskal-en-lm için ek olarak bir `.tlm` dil modeli) ve SentencePiece `.model` dosyası yeterlidir.

Ad, altın ve inci tartmakta kullanılan eski ağırlık birimi *miskal*'dan gelir: küçüktür ama değerlidir.

Kendi Türkçe modelinizi [eğitin](training/README.tr.md): PyTorch ile eğitip bu çalışma ortamı için akustik model ve dil
modeli dışa aktarın.

[![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adilhtepe/balbal/blob/miskal-turkce/miskal/notebooks/miskal_tr_colab.ipynb) Google Colab'da sıfırdan Türkçe model eğitimi.

## Modeller

| Model | Boyut | Dil modeli | Komut |
|---|---|---|---|
| miskal-tr | 5,9 MB | yok | `lct transcribe miskal-tr.lct2 spm-tren-2048-v1.model a.wav --preset tr` |
| miskal-tr-lm | 7,7 MB | modelin içinde | `lct transcribe miskal-tr-lm.lct2 spm-tren-2048-v1.model a.wav --preset tr` |
| miskal-en | 5,9 MB | yok | `lct transcribe miskal-en.lct2 spm-en-1024-v1.model a.wav` |
| miskal-en-lm | 5,9 MB + 1,9 MB | harici (`.tlm`) | `... --preset en --lm miskal-en-lm.tlm` |

İngilizce modeller Hugging Face'te: [freyavoice/miskal-en](https://huggingface.co/freyavoice/miskal-en), Apache 2.0.
Türkçe model dosyaları bu depoda bir indirme adresiyle yayımlanmamıştır; elinizdeki dosyaları yerelden verin
(aşağıda Python bölümüne bakın) ya da [kendiniz eğitin](training/README.tr.md).

Motor hem `LCT2` kabını hem de onun daha küçük, kayıpsız yeniden paketlenmiş hâli olan `LCT3`'ü okur (aynı ağırlıklar).

## Python paketi

```bash
pip install miskal
miskal run -m miskal-tr --model-dir modeller/ konusma.wav      # Türkçe, yerel dosyalarla
miskal run konusma.wav                                          # İngilizce (model ilk çalıştırmada iner)
```

`modeller/` klasöründe `miskal-tr.lct2` (veya `miskal-tr-lm.lct2`) ile `spm-tren-2048-v1.model` bulunmalıdır.

```python
import miskal
model = miskal.load('miskal-tr', model_dir='modeller/')
print(model.transcribe('konusma.wav')['text'])
```

## Derleme

```bash
cargo build --release          # target/release/lct, x86-64-v3 tabanı (AVX2 + FMA), bkz. .cargo/config.toml
cargo test --release           # codec, fp16, akışlı mel, sıkı paketleme ve dikkat çekirdeği birim testleri
# AVX2'siz işlemciler: RUSTFLAGS="-C target-cpu=x86-64" cargo build --release
```

`./build_release.sh` testleri çalıştırır ve sadeleştirilmiş ikilileri `dist/` altına yazar (`lct-x86_64-v3` ve AVX2'siz
işlemciler için `lct-x86_64`). İkili dosya glibc 2.34 veya üstünü ister (Ubuntu 22.04+). SIMD çekirdekleri çalışma anında
seçilir: x86-64'te AVX-512 VNNI, AVX-VNNI, AVX2 veya skaler; 64-bit ARM'da SMMLA (i8mm), SDOT veya düz NEON.
`LCT_ISA=avx512|avxvnni|avx2|dotprod|neon|scalar` seçimi geçersiz kılar.

## Kullanım

```bash
lct transcribe MODEL.lct2 SPM.model a.wav b.wav            # dosya başına bir satır yazar
lct manifest   MODEL.lct2 SPM.model in.jsonl out.jsonl     # satırlarda audio_path olmalı; {id, hyp, ids} yazar; hız + RSS stderr'e
               [--jobs N]                                  #   aynı anda N kayıt, RAM'de tek model (verim)
lct bench      MODEL.lct2 a.wav --repeat 3                 # en iyi süre, RTFx, RSS
lct info       MODEL.lct2 [--lm FILE.tlm]                  # parametreler, ağırlık RAM'i, yükleme sonrası RSS, dil modelleri
```

Seçenekler: `--loops N` (varsayılan: modelin kendi ayarı), `--decoder rnnt|beam|ctc`, `--beam K`,
`--kernel int8|f32|ref`, `--tight`, `--threads N`, `--jobs N` (manifest).
`--threads N` tek kaydın gecikmesini düşürür (her N için aynı çıktı); `--jobs N` verim içindir.
Girdi: WAV (PCM 8/16/24/32 bit veya float), her örnekleme hızı ve kanal sayısı (monoya karıştırılır, 16 kHz'e çevrilir).
Çıktı: küçük harf, sayılar yazıyla, noktalama yok. Türkçe çıktı Türkçe harfleri (ç ğ ı ö ş ü) içerir.

Hız ve bellek (miskal-en, int8, tek iş parçacığı, AVX-512 VNNI masaüstü işlemci): 5,9 s'lik bir kayıt 14 ms'de çözülür
(gerçek zamanın yaklaşık 400 katı); yükleme sonrası 12,7 MB, en çok 15,8 MB bellek. Model dosyası tensör tensör okunur,
WAV dosyaları ön uca akıtılır; hiçbiri belleğe bütün olarak alınmaz.

| `--kernel` | RAM'deki ağırlıklar | aktivasyonlar | doğruluk |
|---|---|---|---|
| `int8` (varsayılan) | paketli 2 bit üçlü (ternary), 4 bit int3/int4 | token başına int8 (absmax) | FLEURS-TR'de PyTorch referansıyla aynı WER, CER +0,01 |
| `f32` | aynı paketli ağırlıklar | f32 | PyTorch referansıyla token düzeyinde aynı |
| `ref` | ağırlık başına bir int8 kod | f32, düz döngüler | PyTorch referansıyla token düzeyinde aynı (yavaş; eşlik referansı) |

`--tight` üçlü ağırlıkları 1,6 bitte (bayt başına 5 trit), int3'ü 3 bitte saklar: bit düzeyinde aynı, biraz daha yavaş.
Her ISA yolu (AVX-512 VNNI, AVX-VNNI, AVX2, skaler) bit düzeyinde aynı çıktıyı verir.

## Dil modelli çözümleme

`--preset tr|en`, modellerin bildirilen skorlarının arkasındaki çözümlemeyi çalıştırır: -20 dBFS'e RMS normalleştirme,
başa 0 / 427 / 853 örnek dolgu eklenmiş üç kodlayıcı geçişi, 8 döngü, her geçişte dil modeli füzyonlu RNN-T değiştirilmiş
ışın araması (ışın 8, "sum" önek birleştirme), ardından üç N-en-iyi listesinin birleşiminin tam yeniden puanlanması
(çok-emisyonlu RNN-T kafesi + CTC, geçişler üzerinden ortalama, + harici dil modeli + ekleme bonusu).

- `tr`: miskal-tr-lm içindeki dil modeli, öğrenilmiş ağırlığıyla (0,82), CTC ağırlığı 0,2. Dil modelsiz miskal-tr'de aynı
  ön ayar, bildirilen ışın-8, üç geçişli çözümlemesidir.
- `en`: `--lm miskal-en-lm.tlm` gerektirir; dil modeli ağırlığı 0,3, blank sapması -0,5, CTC ağırlığı 0,5, ekleme bonusu 1,0.
- `--beam`, `--blank-bias`, `--loops`, `--offsets A,B,..`, `--ctc-weight`, `--lm-weight`, `--ins-bonus`, `--rms-db` ön ayarı
  geçersiz kılar.

`--kernel f32`, PyTorch çözücüsüyle aynı tokenları verir (FLEURS-TR 743 / 743 kayıt, VoxPopuli 628 / 628); varsayılan int8
çekirdekleri 0,01 WER içindedir. Hız (int8, AVX-512 VNNI masaüstü işlemci): miskal-tr-lm için tek iş parçacığında gerçek
zamanın 62 katı, üçte 126 katı (`--threads N` üç geçişi paralel çalıştırır, bu yüzden 3'ten fazla iş parçacığı fayda
etmez); miskal-en-lm 38 s'lik kayıtlarda 40x / 63x. RAM: yükleme sonrası 15 MB, FLEURS-TR'de en çok 30 MB (tek iş parçacığı).
C API ön ayarları `lct_load_json` üzerinden çalıştırır.

## C API

`cargo build --release` ayrıca `target/release/liblct_engine.so` ve `.a` üretir; başlık dosyası `include/lct.h`.

```c
LctHandle *h = lct_load_json("miskal-tr.lct2", "spm-tren-2048-v1.model", "{\"preset\": \"tr\", \"threads\": 3}");
char *text = lct_transcribe_file(h, "a.wav");          /* veya lct_transcribe_pcm(h, samples, n, sample_rate) */
puts(text); lct_free_string(text); lct_free(h);
```

Bir tanıtıcı aynı anda birden çok iş parçacığına hizmet edebilir (model salt okunurdur). Örnek: `examples/c/transcribe.c`.

`lct_load_json(model, spm, options)` CLI'nin çözümleme ayarlarını bir JSON nesnesi olarak alır, ör.
`{"preset": "tr"}` veya `{"preset": "en", "lm": "miskal-en-lm.tlm", "threads": 3}`; anahtarlar: `lm`, `preset`, `beam`,
`blank_bias`, `ctc_weight`, `lm_weight`, `ins_bonus`, `loops`, `offsets`, `rms_db`, `threads`, `kernel`, `tight`. Hata
durumunda NULL döner ve `lct_last_error()` nedenini söyler; `lct_version()` motor sürümünü verir.

## Tasarım

- `.lct2` yükleyici: zstd başlık, rANS kodlu ağırlık kodları (constriction 0.5.0), fp16 ölçekler ve küçük tensörler (LCT3:
  tüm ölçekler tek bayt-düzlemli zstd akışında, küçük tensörler de öyle, yerleşik dil modeli TLM2 olarak).
  Tensörler tek tek çözülüp paketlenir; yüklemeden sonra yığın kırpılır.
- Ön uç: ön vurgu, merkezli STFT (Hann, f64 gerçek FFT), slaney mel, log. `MelStream` her parça boyutundan aynı çerçeveleri verir.
- Kodlayıcı: 8 adımlı evrişimli gövde, bir giriş bloğu, birkaç kez döngüye giren paylaşımlı çekirdek blok yığını (FiLM döngü
  koşullaması, döngü gömmeleri, geçişler arası CTC geri besleme yolu), bir kapanış bloğu. Bloklar: macaron SwiGLU, QK-norm,
  RoPE ve sigmoid kafa kapılı dikkat, GLU derinlemesine evrişim.
- Çözücü: durumsuz RNN-T (açgözlü veya değiştirilmiş ışın), CTC açgözlü yedek; SentencePiece detokenizer doğrudan protobuf'tan okunur.
- Int8 GEMM: satırlar SIMD şeritlerinde, aktivasyonlar 4 bayt 4 bayt yayınlanır, `vpdpbusd` (AVX-512 VNNI / AVX-VNNI) veya
  `vpmaddubsw` (AVX2). Ağırlık kodları işaretsiz saklanır, kayma grup başına aktivasyon toplamlarıyla tam olarak giderilir.
  64-bit ARM'da bir satır bloğu çağrı başına bir kez işaretli int8'e açılır ve `smmla`, `sdot` veya `smull` ile okunur.
- Dikkat: f32, döşemeli, softmax ve kafa kapısı birleşik, T x T matris yok.
- Dil modeli (`.tlm` veya çarpanlarına ayrılmış transducer `.lct2` içinde): aynı paketli çekirdekler üzerinde üçlü Transformer
  (GQA, RoPE, SubLN, relu² FFN, bağlı int4 gömme).

## Dosyalar

`src/lct2.rs` yükleyici, `src/config.rs`, `src/mel.rs`, `src/model.rs` (kodlayıcı + RNN-T), `src/kernels.rs` (paketli GEMM),
`src/kernels_neon.rs` (ARM çekirdekleri), `src/tlm.rs` (üçlü dil modeli), `src/lmdec.rs` (dil modelli çözümleme), `src/attn.rs`,
`src/ops.rs`, `src/linear.rs`, `src/pool.rs` (iş parçacığı havuzu), `src/spm.rs`, `src/wav.rs`, `src/prof.rs`,
`src/capi.rs` (C API), `src/main.rs` (CLI).

Kod, deponun Apache 2.0 lisansı altındadır.
