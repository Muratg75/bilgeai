#!/usr/bin/env python3
"""
07_convert_bilge_mlx.py

TÜBİTAK BİLGEM Bilge-9B-base (veya benzeri Qwen3 tabanlı base) modeli:
1. MLX formatına uygun config (rope_theta) ve tokenizer (PreTrainedTokenizerFast) yapısına kavuşturur,
2. Mevcut özel token'ları (<|im_start|>, <|im_end|>) kullanan ChatML chat_template ekler,
3. Varsayılan olarak 8-bit (8Q) MLX quantization uygular,
4. Opsiyonel olarak (--train-sft) Data/processed altındaki ChatML verisiyle kısa bir LoRA SFT eğitimi
   yapıp adaptörü birleştirerek (fuse) gerçek bir Türkçe Sigorta Chat MLX modeli üretir.

Örnek Kullanımlar:
  # 1) Hızlı Dönüşüm: 8-bit (8Q) MLX + chat_template (Eğitimsiz, ~1-2 dk)
  python scripts/07_convert_bilge_mlx.py \
      --src models/Bilge-9B-base \
      --dst models/Bilge-9B-Chat-8bit \
      --bits 8

  # 2) Tam Dönüşüm: 8-bit MLX + chat_template + LoRA SFT Eğitimi & 8Q Fuse
  python scripts/07_convert_bilge_mlx.py \
      --src models/Bilge-9B-base \
      --dst models/SigortaAI-Bilge-9B-SigortaModel-8bit \
      --bits 8 \
      --train-sft \
      --data Data/processed \
      --iters 400
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

CHATML_TEMPLATE = (
    "{%- if messages[0]['role'] == 'system' %}"
    "{{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}"
    "{%- else %}"
    "{{- '<|im_start|>system\\nSen Türkçe konuşan uzman bir yapay zeka danışmanısın.<|im_end|>\\n' }}"
    "{%- endif %}"
    "{%- for message in messages %}"
    "{%- if (message.role == 'user') or (message.role == 'system' and not loop.first) or (message.role == 'assistant') %}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- endif %}"
)


def normalize_model_config(raw_config: Dict[str, Any]) -> Dict[str, Any]:
    """transformers>=5 config.json alanlarını mlx_lm qwen3 mimarisiyle uyumlu hale getirir."""
    cfg = dict(raw_config)

    if "rope_theta" not in cfg:
        rope_params = cfg.get("rope_parameters") or {}
        cfg["rope_theta"] = float(rope_params.get("rope_theta", 1000000.0))

    if "torch_dtype" not in cfg and "dtype" in cfg:
        cfg["torch_dtype"] = cfg["dtype"]

    return cfg


def resolve_source_path(src: str) -> Path:
    """Yerel klasör ise doğrudan döndürür; Hugging Face repo ID ise snapshot_download ile indirir."""
    local = Path(src)
    if local.exists():
        return local
    if "/" in src:
        from huggingface_hub import snapshot_download

        print(f"⬇️ Hugging Face deposu indiriliyor: {src}")
        downloaded = snapshot_download(
            repo_id=src,
            allow_patterns=[
                "*.json",
                "*.safetensors",
                "*.jinja",
                "*.txt",
                "*.model",
                "LICENSE*",
                "NOTICE*",
                "TRADEMARK*",
                "README*",
            ],
        )
        print(f"✅ İndirme tamamlandı: {downloaded}")
        return Path(downloaded)
    raise FileNotFoundError(f"Kaynak model dizini veya HF repo bulunamadı: {src}")


def build_chatml_tokenizer(src_path: Path):
    """
    TokenizersBackend (transformers>=5) uyumsuzluğunu aşarak doğrudan tokenizer.json üzerinden
    PreTrainedTokenizerFast yükler. Kaynak modelin kendi chat_template'i varsa korur,
    yoksa ChatML şablonunu enjekte eder.
    """
    from mlx_lm.tokenizer_utils import NaiveStreamingDetokenizer, TokenizerWrapper
    from transformers import PreTrainedTokenizerFast

    tokenizer_json = src_path / "tokenizer.json"
    if not tokenizer_json.exists():
        raise FileNotFoundError(f"tokenizer.json bulunamadı: {tokenizer_json}")

    tok_cfg_path = src_path / "tokenizer_config.json"
    tok_cfg: Dict[str, Any] = {}
    if tok_cfg_path.exists():
        with open(tok_cfg_path, "r", encoding="utf-8") as f:
            tok_cfg = json.load(f)

    bos_token = tok_cfg.get("bos_token", "<|im_start|>")
    eos_token = tok_cfg.get("eos_token", "<|im_end|>")
    pad_token = tok_cfg.get("pad_token", "<|pad|>")

    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_json),
        bos_token=bos_token,
        eos_token=eos_token,
        pad_token=pad_token,
        clean_up_tokenization_spaces=tok_cfg.get("clean_up_tokenization_spaces", False),
        split_special_tokens=tok_cfg.get("split_special_tokens", False),
        padding_side=tok_cfg.get("padding_side", "right"),
    )

    # Kaynak Instruct modelin kendi chat_template'i varsa onu koru; yoksa CHATML_TEMPLATE kullan
    existing_jinja = src_path / "chat_template.jinja"
    if existing_jinja.exists():
        hf_tokenizer.chat_template = existing_jinja.read_text(encoding="utf-8")
        print("[✓] Kaynak modelin kendi chat_template.jinja dosyası korundu.")
    elif tok_cfg.get("chat_template"):
        hf_tokenizer.chat_template = tok_cfg["chat_template"]
        print("[✓] Kaynak modelin tokenizer_config.json içindeki chat_template korundu.")
    else:
        hf_tokenizer.chat_template = CHATML_TEMPLATE
        print("[+] Kaynak modelde chat_template yoktu; ChatML şablonu eklendi.")

    eos_ids = [hf_tokenizer.eos_token_id] if hf_tokenizer.eos_token_id is not None else [1]
    return TokenizerWrapper(
        hf_tokenizer,
        detokenizer_class=NaiveStreamingDetokenizer,
        eos_token_ids=eos_ids,
    )


def copy_license_and_template_files(src_path: Path, dst_path: Path, active_chat_template: str = "") -> None:
    """chat_template.jinja ve lisans/bildirim dosyalarını hedef model dizinine yazar."""
    src_jinja = src_path / "chat_template.jinja"
    if src_jinja.exists():
        shutil.copy2(src_jinja, dst_path / "chat_template.jinja")
    else:
        tpl_text = active_chat_template or CHATML_TEMPLATE
        (dst_path / "chat_template.jinja").write_text(tpl_text.rstrip() + "\n", encoding="utf-8")

    for filename in ("LICENSE", "NOTICE", "TRADEMARK.md"):
        candidate = src_path / filename
        if candidate.exists():
            shutil.copy2(candidate, dst_path / filename)


def convert_to_quantized_mlx(
    src_path: Path,
    dst_path: Path,
    bits: int = 8,
    group_size: int = 64,
    mode: str = "affine",
    overwrite: bool = False,
) -> Path:
    """Kaynak modeli (örn. Bilge-9B-base) ChatML destekli Quantized MLX formatına dönüştürür."""
    if dst_path.exists():
        if overwrite:
            print(f"[!] Mevcut hedef klasör siliniyor (--overwrite): {dst_path}")
            shutil.rmtree(dst_path)
        else:
            raise FileExistsError(
                f"Hedef klasör zaten mevcut: {dst_path}\n"
                "Üzerine yazmak için --overwrite bayrağını ekleyebilirsiniz."
            )

    print("=" * 65)
    print(f"🔧 MLX DÖNÜŞÜMÜ VE {bits}-BIT (Q{bits}) QUANTIZATION BAŞLATILIYOR")
    print("=" * 65)
    print(f" Kaynak Model : {src_path}")
    print(f" Hedef Model  : {dst_path}")
    print(f" Quantization : {bits}-bit (group_size={group_size}, mode={mode})")
    print("=" * 65)

    import mlx.core as mx
    from mlx_lm.utils import load_config, load_model, quantize_model, save

    raw_cfg = load_config(src_path)
    norm_cfg = normalize_model_config(raw_cfg)

    print("[1/4] Model ağırlıkları yükleniyor...")
    model, config = load_model(src_path, lazy=True, model_config=norm_cfg)

    dtype_name = config.get("torch_dtype") or config.get("dtype")
    if dtype_name in ("float16", "bfloat16", "float32"):
        from mlx.utils import tree_map_with_path

        target_dtype = getattr(mx, dtype_name)
        cast_pred = getattr(model, "cast_predicate", lambda _: True)

        def _cast(k, v):
            if cast_pred(k) and mx.issubdtype(v.dtype, mx.floating):
                return v.astype(target_dtype)
            return v

        model.update(tree_map_with_path(_cast, model.parameters()))

    print("[2/4] Tokenizer yapılandırılıyor ve ChatML chat_template ekleniyor...")
    tokenizer = build_chatml_tokenizer(src_path)

    if bits > 0:
        print(f"[3/4] {bits}-bit MLX quantization uygulanıyor...")
        model, config = quantize_model(
            model,
            config,
            group_size=group_size,
            bits=bits,
            mode=mode,
        )
    else:
        print("[3/4] Quantization atlandı (--bits 0).")

    print(f"[4/4] Yeni MLX modeli kaydediliyor: {dst_path}")
    dst_path.mkdir(parents=True, exist_ok=True)
    save(
        dst_path,
        src_path,
        model,
        tokenizer,
        config,
        donate_model=True,
    )
    copy_license_and_template_files(
        src_path, dst_path, active_chat_template=getattr(tokenizer, "chat_template", "") or ""
    )

    # Belleği serbest bırak
    del model
    mx.clear_cache()

    print(f"✅ Dönüşüm tamamlandı: {dst_path}\n")
    return dst_path


def run_subprocess(cmd: list[str], step_title: str) -> None:
    print("=" * 65)
    print(step_title)
    print("=" * 65)
    print("[+] Komut: " + " ".join(cmd) + "\n")

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="")
    process.wait()

    if process.returncode != 0:
        raise RuntimeError(f"Komut başarısız oldu (çıkış kodu {process.returncode}): {' '.join(cmd)}")


def run_sft_and_fuse(
    base_mlx_path: Path,
    src_original_path: Path,
    final_dst_path: Path,
    data_dir: Path,
    adapter_path: Path,
    iters: int,
    batch_size: int,
    num_layers: int,
    learning_rate: float,
    max_seq_length: int,
    grad_accumulation_steps: int,
    overwrite: bool,
) -> None:
    """ChatML verisiyle LoRA SFT eğitimi yapar ve 8-bit MLX modele birleştirir (fuse)."""
    train_jsonl = data_dir / "train.jsonl"
    valid_jsonl = data_dir / "valid.jsonl"
    val_jsonl = data_dir / "val.jsonl"

    if not train_jsonl.exists():
        raise FileNotFoundError(
            f"Eğitim verisi bulunamadı: {train_jsonl}\n"
            "Önce 'python scripts/01_prep_data.py' komutunu çalıştırın."
        )

    if not valid_jsonl.exists() and val_jsonl.exists():
        shutil.copy2(val_jsonl, valid_jsonl)

    if final_dst_path.exists():
        if overwrite:
            print(f"[!] Mevcut hedef SFT model klasörü siliniyor (--overwrite): {final_dst_path}")
            shutil.rmtree(final_dst_path)
        else:
            raise FileExistsError(
                f"Hedef SFT model klasörü zaten mevcut: {final_dst_path}\n"
                "Üzerine yazmak için --overwrite bayrağını ekleyebilirsiniz."
            )

    adapter_path.mkdir(parents=True, exist_ok=True)
    save_every = max(50, min(100, iters))
    steps_per_eval = max(25, min(50, iters // 2 if iters >= 50 else iters))

    lora_cmd = [
        sys.executable, "-m", "mlx_lm", "lora",
        "--model", str(base_mlx_path),
        "--data", str(data_dir),
        "--train",
        "--fine-tune-type", "lora",
        "--iters", str(iters),
        "--batch-size", str(batch_size),
        "--num-layers", str(num_layers),
        "--learning-rate", str(learning_rate),
        "--max-seq-length", str(max_seq_length),
        "--grad-accumulation-steps", str(grad_accumulation_steps),
        "--adapter-path", str(adapter_path),
        "--save-every", str(save_every),
        "--steps-per-eval", str(steps_per_eval),
        "--val-batches", "10",
        "--mask-prompt",
        "--grad-checkpoint",
        "--seed", "42",
    ]
    run_subprocess(lora_cmd, "🚀 AŞAMA 2: CHATML & LORA SFT EĞİTİMİ")

    fuse_cmd = [
        sys.executable, "-m", "mlx_lm", "fuse",
        "--model", str(base_mlx_path),
        "--adapter-path", str(adapter_path),
        "--save-path", str(final_dst_path),
    ]
    run_subprocess(fuse_cmd, "🔗 AŞAMA 3: LORA ADAPTÖR BİRLEŞTİRME (8-BIT MLX FUSE)")
    copy_license_and_template_files(src_original_path, final_dst_path)

    print("=" * 65)
    print(f"🎉 SFT EĞİTİMLİ CHAT MODELİ HAZIR: {final_dst_path}")
    print("=" * 65)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bilge-9B-base modelini ChatML destekli 8-bit (8Q) MLX modeline dönüştürür."
    )
    parser.add_argument(
        "--src",
        type=str,
        default="models/Bilge-9B-base",
        help="Kaynak HuggingFace/safetensors model dizini (varsayılan: models/Bilge-9B-base)",
    )
    parser.add_argument(
        "--dst",
        type=str,
        default=None,
        help=(
            "Çıktı MLX model dizini. Belirtilmezse eğitimsiz modda "
            "'models/Bilge-9B-Chat-{bits}bit', --train-sft modunda "
            "'models/SigortaAI-Bilge-9B-SigortaModel-{bits}bit' kullanılır."
        ),
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=8,
        choices=[0, 4, 8],
        help="Quantization bit değeri: 8 (önerilen 8Q), 4 (4Q) veya 0 (quantization yok). Varsayılan: 8",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=64,
        help="Quantization group size (varsayılan: 64)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Hedef klasör zaten varsa üzerine yazar.",
    )

    # Opsiyonel SFT (ChatML + Sigorta LoRA) argümanları
    parser.add_argument(
        "--train-sft",
        action="store_true",
        help="Dönüşüm sonrası Data/processed verisiyle ChatML LoRA SFT eğitimi yapıp modele fuse eder.",
    )
    parser.add_argument(
        "--base-mlx-dst",
        type=str,
        default=None,
        help="--train-sft modunda ara 8-bit MLX baz modelin kaydedileceği dizin.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="Data/processed",
        help="ChatML formatındaki train.jsonl / valid.jsonl veri klasörü (varsayılan: Data/processed)",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default="adapters/bilge-9b",
        help="LoRA adaptör kayıt dizini (varsayılan: adapters/bilge-9b)",
    )
    parser.add_argument("--iters", type=int, default=400, help="LoRA SFT eğitim iterasyon sayısı (varsayılan: 400)")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size (varsayılan: 1)")
    parser.add_argument("--num-layers", type=int, default=12, help="Eğitilecek üst katman sayısı (varsayılan: 12)")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Learning rate (varsayılan: 1e-4)")
    parser.add_argument("--max-seq-length", type=int, default=768, help="Maksimum token dizisi uzunluğu (varsayılan: 768)")
    parser.add_argument("--grad-accumulation-steps", type=int, default=4, help="Gradient accumulation (varsayılan: 4)")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        src_path = resolve_source_path(args.src)
    except Exception as exc:
        print(f"❌ HATA: {exc}")
        sys.exit(1)

    suffix = f"{args.bits}bit" if args.bits > 0 else "bf16"

    if not args.train_sft:
        dst_path = Path(args.dst) if args.dst else Path(f"models/Bilge-9B-Chat-{suffix}")
        convert_to_quantized_mlx(
            src_path=src_path,
            dst_path=dst_path,
            bits=args.bits,
            group_size=args.group_size,
            overwrite=args.overwrite,
        )
        return

    # --train-sft modu:
    base_mlx_path = (
        Path(args.base_mlx_dst)
        if args.base_mlx_dst
        else Path(f"models/Bilge-9B-Chat-{suffix}")
    )
    final_dst_path = (
        Path(args.dst)
        if args.dst
        else Path(f"models/SigortaAI-Bilge-9B-SigortaModel-{suffix}")
    )

    if base_mlx_path.resolve() == final_dst_path.resolve():
        base_mlx_path = Path(f"models/Bilge-9B-Base-ChatTemplate-{suffix}")

    if not base_mlx_path.exists() or args.overwrite:
        convert_to_quantized_mlx(
            src_path=src_path,
            dst_path=base_mlx_path,
            bits=args.bits,
            group_size=args.group_size,
            overwrite=args.overwrite,
        )
    else:
        print(f"[✓] Ara {suffix} MLX baz model zaten mevcut, yeniden dönüştürme atlanıyor: {base_mlx_path}")

    run_sft_and_fuse(
        base_mlx_path=base_mlx_path,
        src_original_path=src_path,
        final_dst_path=final_dst_path,
        data_dir=Path(args.data),
        adapter_path=Path(args.adapter_path),
        iters=args.iters,
        batch_size=args.batch_size,
        num_layers=args.num_layers,
        learning_rate=args.learning_rate,
        max_seq_length=args.max_seq_length,
        grad_accumulation_steps=args.grad_accumulation_steps,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
