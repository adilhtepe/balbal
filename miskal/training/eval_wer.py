"""WER ve CER ölçer. İki yol:

  1) Checkpoint'i doğrudan PyTorch ile çözer (Rust gerekmez, GPU'da hızlı; açgözlü RNN-T):
     python -m training.eval_wer veri/test_fleurs.jsonl --ckpt runs/tr/acoustic.pt --tokenizer tr.model

  2) `lct manifest` çıktısını karşılaştırır (dışa aktarılmış .lct2 ile, --preset tr ışın araması dahil):
     lct manifest model.lct2 tr.model veri/test_fleurs.jsonl hyp.jsonl --preset tr
     python -m training.eval_wer veri/test_fleurs.jsonl --hyp hyp.jsonl
"""

import argparse
import json
from pathlib import Path

from .tr_text import normalize


def edits(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def decode_ckpt(rows, base, ckpt, tokenizer, device, batch_size, loops):
    import sentencepiece as spm
    import soundfile as sf
    import torch
    from torch.nn.utils.rnn import pad_sequence

    from .model import LoopCTC, LoopCTCConfig

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = LoopCTC(LoopCTCConfig.from_dict(ck["config"]))
    model.load_state_dict({k: v for k, v in ck["model"].items() if not k.startswith("kd_proj.")})
    model.set_qat(big=True, int4=True)  # dışa aktarılacak nicemlenmiş ağırlıklarla çöz
    model.to(device).eval()
    sp = spm.SentencePieceProcessor(model_file=tokenizer)
    print(f"{ckpt}: adım {ck.get('step')}")
    out = {}
    order = sorted(range(len(rows)), key=lambda i: rows[i].get("duration", 0))
    with torch.no_grad():
        for a in range(0, len(order), batch_size):
            group = [rows[i] for i in order[a:a + batch_size]]
            waves = [torch.from_numpy(sf.read(base / r["audio"], dtype="float32")[0]) for r in group]
            lengths = torch.tensor([len(w) for w in waves], device=device)
            _, _, hyps = model(pad_sequence(waves, batch_first=True).to(device), lengths,
                               loops=loops or model.cfg.loops_eval, decode="rnnt_greedy")
            for r, h in zip(group, hyps):
                out[r["id"]] = sp.decode([int(t) for t in h])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--hyp", help="lct manifest çıktısı")
    parser.add_argument("--ckpt", help="acoustic.pt (PyTorch ile çöz)")
    parser.add_argument("--tokenizer")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--loops", type=int, default=0, help="0: modelin loops_eval değeri")
    parser.add_argument("--limit", type=int, default=0, help="yalnızca ilk N kayıt")
    parser.add_argument("--show", type=int, default=5, help="en kötü bu kadar örneği yaz")
    args = parser.parse_args()
    if bool(args.hyp) == bool(args.ckpt):
        parser.error("--hyp veya --ckpt (--tokenizer ile) verin")
    with args.reference.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        rows = rows[:args.limit]
    if args.ckpt:
        if not args.tokenizer:
            parser.error("--ckpt için --tokenizer gerekli")
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        hyps = decode_ckpt(rows, args.reference.parent, args.ckpt, args.tokenizer, device, args.batch_size, args.loops)
    else:
        with open(args.hyp, encoding="utf-8") as f:
            hyps = {h["id"]: h["hyp"] for h in map(json.loads, filter(str.strip, f))}
    we = wn = ce = cn = 0
    scored = []
    for r in rows:
        if r["id"] not in hyps:
            continue
        ref, hyp = normalize(r["text"]), normalize(hyps[r["id"]])
        w = edits(ref.split(), hyp.split())
        we, wn = we + w, wn + len(ref.split())
        ce, cn = ce + edits(ref, hyp), cn + len(ref)
        scored.append((w / max(1, len(ref.split())), ref, hyp))
    print(f"WER {100 * we / max(1, wn):.2f} %  CER {100 * ce / max(1, cn):.2f} %  ({len(scored)} kayıt)")
    for score, ref, hyp in sorted(scored, reverse=True)[:args.show]:
        print(f"  {100 * score:5.1f}%  ref: {ref}\n         hyp: {hyp}")


if __name__ == "__main__":
    main()
