"""İki eğiticiyi sentetik sesle çalıştırır ve dışa aktarımları yeniden yükler."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .export_v2 import load_model_v2
from .lm import TernaryTransformerLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer")
    parser.add_argument("--lct", help="iki dışa aktarımı derlenmiş Rust CLI ile de incele")
    parser.add_argument("--lang", choices=("tr", "en"), default="tr")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        inputs = out / "tiny.jsonl"
        rng = np.random.default_rng(42)
        with inputs.open("w", encoding="utf-8") as f:
            samples = ["merhaba", "günaydın İstanbul"] if args.lang == "tr" else ["hello", "hello world"]
            for i, text in enumerate(samples):
                audio = f"{i}.wav"
                sf.write(out / audio, rng.normal(0, 0.05, 16000 + i * 8000), 16000)
                print(json.dumps({"audio": audio, "text": text}, ensure_ascii=False), file=f)
        run = [sys.executable, "-m", "training.train", inputs, args.tokenizer, out, "--device", "cpu", "--lang", args.lang]
        subprocess.run(run, check=True)
        subprocess.run(run + ["--lm"], check=True)
        path = out / "model.lct2"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "training.export_v2",
                "--ckpt",
                out / "acoustic.pt",
                "--out",
                path,
                "--pack3",
                "--check",
            ],
            check=True,
        )
        if args.lct:
            subprocess.run([args.lct, "info", path, "--lm", out / "model.tlm"], check=True)
        acoustic = load_model_v2(str(path))
        lm = TernaryTransformerLM.load_tlm(str(out / "model.tlm"))
        with torch.no_grad():
            outputs, _ = acoustic.eval()(torch.randn(1, 16000), torch.tensor([16000]))
            assert torch.isfinite(outputs[-1][1]).all()
            assert torch.isfinite(lm.eval()(torch.tensor([[lm.cfg.vocab_size, 1]]))).all()
        print("smoke testi tamam")


if __name__ == "__main__":
    main()
