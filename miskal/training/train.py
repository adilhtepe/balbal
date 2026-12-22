"""Miskal (Türkçe veya İngilizce) ve isteğe bağlı dil modeli için tek cihazlı eğitim."""

import argparse
import json
import random
import time
from pathlib import Path

import sentencepiece as spm
import soundfile as sf
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from .lm import TernaryTransformerConfig, TernaryTransformerLM
from .model import LoopCTC, LoopCTCConfig, ctc_loss
from .pack3 import tlm1_to_tlm2
from .tr_text import normalize as normalize_tr


def acoustic_loss(model, batch, rng, device):
    cfg = model.cfg
    waves, tokens = zip(*batch)
    lengths = torch.tensor([len(w) for w in waves], device=device)
    wave = pad_sequence(waves, batch_first=True).to(device)
    targets = torch.tensor([t for row in tokens for t in row], device=device)
    sizes = torch.tensor([len(row) for row in tokens], device=device)

    loops = rng.randint(cfg.loops_min, cfg.loops_max)
    earlier = rng.randint(1, loops - 1)
    feedback = []
    outputs, frames, rnnt = model(
        wave,
        lengths,
        loops=loops,
        exits=(earlier, loops),
        rng=rng,
        fb_trace=feedback,
        rnnt_targets=list(tokens),
    )
    losses = {i: ctc_loss(x, frames, targets, sizes, cfg.blank) for i, x in outputs}
    loss = rnnt + cfg.lambda_ctc * (losses[loops] + cfg.deep_sup_weight * losses[earlier])
    if feedback:
        logits = dict(feedback).get(earlier, feedback[-1][1])
        loss = loss + cfg.ctc_fb_aux_weight * ctc_loss(logits, frames, targets, sizes, cfg.blank)
    return loss


def language_loss(model, batch, device):
    boundary = model.cfg.vocab_size
    rows = [torch.tensor([boundary, *ids, boundary]) for _, ids in batch]
    x = pad_sequence([r[:-1] for r in rows], batch_first=True, padding_value=boundary)
    y = pad_sequence([r[1:] for r in rows], batch_first=True, padding_value=-100)
    logits = model(x.to(device))
    return torch.nn.functional.cross_entropy(logits.transpose(1, 2), y.to(device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("tokenizer")
    parser.add_argument("output", type=Path)
    parser.add_argument("--lm", action="store_true", help="akustik model yerine dil modelini eğit")
    parser.add_argument("--lang", choices=("tr", "en"), default="tr", help="dil (varsayılan: tr)")
    parser.add_argument("--no-normalize", action="store_true", help="metinler zaten normalleştirilmiş (tr)")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true", help="çıktı klasöründeki checkpoint'ten devam et")
    parser.add_argument("--save-every", type=int, default=1000, help="bu kadar adımda bir checkpoint (0: yalnızca epoch sonu)")
    parser.add_argument("--workers", type=int, default=0, help="ses okuyan DataLoader işçileri")
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("epochs, batch size ve learning rate pozitif olmalı")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = spm.SentencePieceProcessor(model_file=args.tokenizer)
    config = Path(__file__).with_name(f"lm-{args.lang}.json" if args.lm else f"miskal-{args.lang}.json")
    settings = json.loads(config.read_text(encoding="utf-8"))
    if len(tokenizer) != settings["vocab_size"]:
        parser.error(f"{settings['vocab_size']} parçalı bir SentencePiece modeli bekleniyordu, {len(tokenizer)} geldi")
    if args.lm:
        model = TernaryTransformerLM(TernaryTransformerConfig.from_dict(settings))
        model.set_qat(init_alpha=True)
    else:
        model = LoopCTC(LoopCTCConfig.from_dict(settings))
    model.to(args.device).train()

    def collate(rows):
        batch = []
        for row in rows:
            text = row["text"]
            if args.lang == "tr" and not args.no_normalize:
                text = normalize_tr(text)
            ids = tokenizer.encode(text)
            if not ids:
                raise ValueError(f"boş transkript: {row['text']!r}")
            wave = None
            if args.lm:
                if len(ids) + 1 > model.cfg.max_seq_len:
                    raise ValueError("metni en fazla 255 parçalık bölümlere ayırın")
            else:
                path = args.manifest.parent / row["audio"]
                samples, rate = sf.read(path, dtype="float32")
                if rate != 16000 or samples.ndim != 1 or len(samples) < 512:
                    raise ValueError(f"{path}: en az 512 örnekli mono 16 kHz ses bekleniyordu")
                wave = torch.from_numpy(samples)
            batch.append((wave, ids))
        return batch

    with args.manifest.open(encoding="utf8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        parser.error("manifest boş")
    batches_per_epoch = (len(rows) + args.batch_size - 1) // args.batch_size

    def epoch_batches(epoch):
        """Her epoch için tohumdan belirlenen sıra (devam ederken aynı sıra yeniden kurulur). `duration` alanı varsa
        benzer süreler aynı yığına düşer: dolgu ve RNN-T belleği azalır."""
        order = list(range(len(rows)))
        random.Random(args.seed * 1000 + epoch).shuffle(order)
        if "duration" in rows[0]:
            window = args.batch_size * 50
            order = [i for a in range(0, len(order), window)
                     for i in sorted(order[a:a + window], key=lambda i: rows[i]["duration"])]
        groups = [order[a:a + args.batch_size] for a in range(0, len(order), args.batch_size)]
        random.Random(args.seed * 1000 + epoch + 1).shuffle(groups)
        return groups

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.05)
    total = batches_per_epoch * args.epochs
    warmup = min(3000, total // 10)
    decay = int(total * 0.75)
    args.output.mkdir(parents=True, exist_ok=True)
    name = "lm.pt" if args.lm else "acoustic.pt"
    step = 0
    if args.resume and (args.output / name).is_file():
        ck = torch.load(args.output / name, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        step = ck["step"]
        if "rng" in ck:
            rng.setstate(ck["rng"])
        print(f"devam: {args.output / name}, adım {step}/{total}")
    elif args.resume:
        print(f"devam edilecek checkpoint yok ({args.output / name}), baştan başlanıyor")

    def save():
        state = {"config": settings, "model": model.state_dict(), "step": step, "optimizer": opt.state_dict(),
                 "rng": rng.getstate()}
        tmp = args.output / (name + ".tmp")
        torch.save(state, tmp)
        tmp.replace(args.output / name)  # yarıda kesilen kayıt eski checkpoint'i bozmaz

    started, seen = time.time(), 0
    for epoch in range(step // batches_per_epoch, args.epochs):
        groups = epoch_batches(epoch)[step - epoch * batches_per_epoch:]
        loader = DataLoader(groups, batch_size=None, shuffle=False, num_workers=args.workers,
                            collate_fn=lambda g: collate([rows[i] for i in g]), persistent_workers=False)
        for batch in loader:
            scale = min(1.0, (step + 1) / max(1, warmup), (total - step) / (total - decay))
            opt.param_groups[0]["lr"] = args.lr * scale
            opt.zero_grad(set_to_none=True)
            if args.lm:
                loss = language_loss(model, batch, args.device)
            else:
                model.set_qat(big=True, int4=step >= decay)
                loss = acoustic_loss(model, batch, rng, args.device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            step += 1
            seen += 1
            if step == 1 or step % args.log_every == 0 or step == total:
                rate = seen / (time.time() - started)
                left = (total - step) / rate / 3600 if rate else 0
                print(f"epoch={epoch + 1} step={step}/{total} loss={loss.item():.4f} lr={opt.param_groups[0]['lr']:.2e} "
                      f"{rate:.2f} adım/s, kalan ~{left:.1f} sa", flush=True)
            if args.save_every and step % args.save_every == 0:
                save()
        save()
    if args.lm:
        blob, _ = model.export_tlm_bytes()
        (args.output / "model.tlm").write_bytes(tlm1_to_tlm2(blob))


if __name__ == "__main__":
    main()
