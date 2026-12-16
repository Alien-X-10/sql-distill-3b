"""Merge QLoRA adapter into FP16, convert to GGUF, and quantize via llama.cpp.

Designed for Kaggle's ~20 GB ``/kaggle/working`` disk budget: deletes the
temporary merged Hugging Face directory immediately after ``f16.gguf``
conversion, and deletes ``f16.gguf`` immediately after requested quantizations
(e.g., ``Q4_K_M``, ``Q8_0``) complete.
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
LLAMA_CPP_REPO_URL = "https://github.com/ggml-org/llama.cpp.git"


def find_llama_quantize(llama_cpp_dir: Path) -> Path | None:
    """Locate an existing llama-quantize binary inside llama_cpp_dir or PATH."""
    candidates = (
        llama_cpp_dir / "build" / "bin" / "llama-quantize",
        llama_cpp_dir / "build" / "bin" / "llama-quantize.exe",
        llama_cpp_dir / "build" / "bin" / "Release" / "llama-quantize.exe",
        llama_cpp_dir / "build" / "llama-quantize",
        llama_cpp_dir / "build" / "llama-quantize.exe",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    which_bin = shutil.which("llama-quantize")
    return Path(which_bin) if which_bin else None


def ensure_llama_cpp(llama_cpp_dir: Path) -> tuple[Path, Path]:
    """Ensure llama.cpp is cloned and llama-quantize is built via CMake."""
    if not llama_cpp_dir.exists():
        print(f"Cloning llama.cpp into {llama_cpp_dir}...")
        subprocess.run(
            ["git", "clone", "--depth", "1", LLAMA_CPP_REPO_URL, str(llama_cpp_dir)],
            check=True,
        )

    convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not convert_script.is_file():
        raise FileNotFoundError(f"Missing {convert_script} in {llama_cpp_dir}")

    quantize_bin = find_llama_quantize(llama_cpp_dir)
    if quantize_bin is None:
        build_dir = llama_cpp_dir / "build"
        jobs = str(max(1, min(8, os.cpu_count() or 2)))
        print(f"Building llama-quantize with CMake in {build_dir}...")
        subprocess.run(
            [
                "cmake",
                "-B",
                str(build_dir),
                "-S",
                str(llama_cpp_dir),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DLLAMA_CURL=OFF",
            ],
            check=True,
        )
        subprocess.run(
            [
                "cmake",
                "--build",
                str(build_dir),
                "--config",
                "Release",
                "--target",
                "llama-quantize",
                "-j",
                jobs,
            ],
            check=True,
        )
        quantize_bin = find_llama_quantize(llama_cpp_dir)
        if quantize_bin is None:
            raise FileNotFoundError(f"Failed to locate built llama-quantize under {build_dir}")

    return convert_script, quantize_bin


def merge_adapter_fp16(
    base_model: str,
    adapter_dir: Path,
    merged_out_dir: Path,
) -> None:
    """Merge LoRA adapter weights into FP16 base weights and save HF checkpoint."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")

    print(f"Loading base model {base_model} in FP16 for LoRA merge...")
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    tokenizer_source = str(adapter_dir) if (adapter_dir / "tokenizer_config.json").exists() else base_model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)

    print(f"Merging adapter from {adapter_dir}...")
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_model.merge_and_unload()

    merged_out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_out_dir))

    del merged
    del peft_model
    del base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def export_gguf(
    base_model: str,
    adapter_dir: Path,
    out_dir: Path,
    name_prefix: str,
    quant_types: list[str],
    llama_cpp_dir: Path,
) -> list[Path]:
    """Merge LoRA adapter, convert to F16 GGUF, quantize, and prune temp artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    normalized_quants = [q.strip() for q in quant_types if q.strip()]
    if not normalized_quants:
        raise ValueError("At least one quantization type must be provided in --quant-types")

    keep_f16 = any(q.upper() == "F16" for q in normalized_quants)
    f16_gguf = out_dir / f"{name_prefix}-f16.gguf"
    tmp_merged_dir = Path(
        tempfile.mkdtemp(prefix=f".tmp_merged_{name_prefix}_", dir=out_dir)
    )
    produced_files: list[Path] = []

    try:
        merge_adapter_fp16(
            base_model=base_model,
            adapter_dir=adapter_dir,
            merged_out_dir=tmp_merged_dir,
        )

        convert_script, quantize_bin = ensure_llama_cpp(llama_cpp_dir)

        env = os.environ.copy()
        gguf_py_dir = llama_cpp_dir / "gguf-py"
        if gguf_py_dir.is_dir():
            prev_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                f"{gguf_py_dir}{os.pathsep}{prev_pp}" if prev_pp else str(gguf_py_dir)
            )

        print(f"Converting merged HF model to {f16_gguf}...")
        subprocess.run(
            [
                sys.executable,
                str(convert_script),
                str(tmp_merged_dir),
                "--outfile",
                str(f16_gguf),
                "--outtype",
                "f16",
            ],
            env=env,
            check=True,
        )

        # Free ~6.2 GB immediately before creating quantized GGUF files.
        shutil.rmtree(tmp_merged_dir, ignore_errors=True)

        for qtype in normalized_quants:
            if qtype.upper() == "F16":
                produced_files.append(f16_gguf)
                continue
            quant_path = out_dir / f"{name_prefix}-{qtype}.gguf"
            print(f"Quantizing {f16_gguf.name} -> {quant_path.name} ({qtype})...")
            subprocess.run(
                [str(quantize_bin), str(f16_gguf), str(quant_path), qtype],
                check=True,
            )
            produced_files.append(quant_path)
    finally:
        if tmp_merged_dir.exists():
            shutil.rmtree(tmp_merged_dir, ignore_errors=True)
        if not keep_f16 and f16_gguf.exists():
            f16_gguf.unlink()

    return produced_files


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge a QLoRA adapter into FP16 and export quantized GGUF artifacts."
    )
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/gguf"))
    parser.add_argument("--name-prefix", type=str, default="sql-distill-3b")
    parser.add_argument("--quant-types", nargs="+", default=["Q4_K_M", "Q8_0"])
    parser.add_argument("--llama-cpp-dir", type=Path, default=Path("llama.cpp"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    outputs = export_gguf(
        base_model=args.base_model,
        adapter_dir=args.adapter_dir,
        out_dir=args.out_dir,
        name_prefix=args.name_prefix,
        quant_types=args.quant_types,
        llama_cpp_dir=args.llama_cpp_dir,
    )
    print("Exported GGUF artifacts:")
    for path in outputs:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
