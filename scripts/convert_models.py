#!/usr/bin/env python3
"""Conversions de modèles pour SatireForge (à lancer sur PC, CPU suffisant).

  python3 convert_models.py sd-turbo          --out models_out/sd
  python3 convert_models.py neucodec-encoder  --out models_out/tts/neutts/neucodec_encoder.onnx
  python3 convert_models.py omnivoice         --out models_out/tts/omnivoice   (expérimental)

Dépendances :
  pip install "optimum[exporters]" onnx onnxruntime diffusers transformers torch
  pip install neucodec            # pour neucodec-encoder
  pip install litert-torch        # (ex ai-edge-torch) pour omnivoice
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def sd_turbo(out: Path, quantize: bool = True) -> None:
    """SD-Turbo (512², 1 étape). ~3,5 Go en fp32 → ~1,5 Go après int8 dynamique.
    Licence : Stability AI Community/Non-commercial — vérifie qu'elle convient à ton usage."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    raw = out.parent / "_sd_turbo_raw"
    if not raw.exists():
        subprocess.check_call([
            "optimum-cli", "export", "onnx", "--model", "stabilityai/sd-turbo",
            "--task", "text-to-image", str(raw),
        ])
    out.mkdir(parents=True, exist_ok=True)

    if quantize:
        # UNet : int8 dynamique (poids). Qualité légèrement dégradée, RAM ÷ 4.
        quantize_dynamic(str(raw / "unet" / "model.onnx"), str(out / "unet.onnx"),
                         weight_type=QuantType.QUInt8, use_external_data_format=False)
        quantize_dynamic(str(raw / "text_encoder" / "model.onnx"), str(out / "text_encoder.onnx"),
                         weight_type=QuantType.QUInt8)
    else:
        shutil.copy(raw / "unet" / "model.onnx", out / "unet.onnx")
        if (raw / "unet" / "model.onnx_data").exists():
            shutil.copy(raw / "unet" / "model.onnx_data", out / "model.onnx_data")
        shutil.copy(raw / "text_encoder" / "model.onnx", out / "text_encoder.onnx")
    # VAE : on garde fp32 (petit, et très sensible à la quantification)
    shutil.copy(raw / "vae_decoder" / "model.onnx", out / "vae_decoder.onnx")
    for f in ("vocab.json", "merges.txt", "special_tokens_map.json"):
        src = raw / "tokenizer" / f
        if src.exists():
            shutil.copy(src, out / f)
    print("SD-Turbo prêt dans", out)


def neucodec_encoder(out: Path) -> None:
    """Exporte l'encodeur NeuCodec (audio 16 kHz → codes 50 Hz) en ONNX.
    Point de vigilance : l'encodeur contient un extracteur sémantique ; si torch.onnx.export
    échoue sur une opération, essaie dynamo=True ou une version plus récente de neucodec."""
    import torch
    from neucodec import NeuCodec

    model = NeuCodec.from_pretrained("neuphonic/neucodec").eval()

    class Enc(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, wav):            # [1, 1, N] float32 16 kHz
            return self.m.encode_code(wav)  # [1, 1, T] int

    # Longueur FIXE (10 s à 16 kHz) : le suréchantillonnage « alias-free » de l'encodeur construit
    # un noyau de convolution dépendant de la forme, que l'export ONNX ne sait pas rendre dynamique.
    # L'app complète/coupe la référence à 10 s et ne garde que les codes de la partie réelle.
    dummy = torch.randn(1, 1, 16000 * 10)
    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            Enc(model), (dummy,), str(out), opset_version=17,
            input_names=["audio"], output_names=["codes"],
        )
    print("Encodeur NeuCodec exporté :", out)


def omnivoice(out: Path) -> None:
    """OmniVoice-LiteRT : le dépôt acul3/OmniVoice-LiteRT fournit des exports torch.export (.pt2, fp32)
    et les scripts export_backbone.py / export_decoder.py. Procédure :
      1. hf download acul3/OmniVoice-LiteRT --local-dir omnivoice_src
      2. dans omnivoice_src : python export_backbone.py && python export_decoder.py
         (en activant la sortie FP16 / LiteRT avec litert-torch)
      3. copier backbone_fp16.tflite et decoder_fp16.tflite dans <out>/
    La boucle d'inférence (diffusion masquée NAR) reste à porter dans OmniVoiceEngine.kt."""
    print(omnivoice.__doc__)
    out.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["sd-turbo", "neucodec-encoder", "omnivoice"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--no-quant", action="store_true")
    a = ap.parse_args()
    if a.what == "sd-turbo":
        sd_turbo(a.out, quantize=not a.no_quant)
    elif a.what == "neucodec-encoder":
        neucodec_encoder(a.out)
    else:
        omnivoice(a.out)
    sys.exit(0)
