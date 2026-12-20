"""
Run this on your training PC to see if PyTorch sees your NVIDIA GPU:
  python scripts/check_gpu.py

If it says "PyTorch will use CPU" then your current PyTorch has no CUDA.
Follow the steps printed by this script to install PyTorch with CUDA.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    try:
        import torch
    except ImportError:
        print("torch not installed. Run: pip install -r requirements.txt")
        sys.exit(1)
    # Detect CUDA (NVIDIA) first, then DirectML (AMD) via torch-directml. Provide tailored install hints.
    try:
        import torch_directml
        dml_available = True
    except Exception:
        torch_directml = None
        dml_available = False

    cuda = torch.cuda.is_available()
    print("=" * 64)
    if cuda:
        n = torch.cuda.device_count()
        name = torch.cuda.get_device_name(0) if n else "?"
        mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if n else 0
        print(f"  PyTorch sees your GPU: {n} device(s)")
        print(f"  Device 0: {name} ({mem_gb:.1f} GB)")
        print("  run_auto_train.py will use this GPU (hybrid CPU+GPU).")
    elif dml_available:
        # torch-directml exposes a DirectML device wrapper on Windows. Query and display it.
        try:
            dev = torch_directml.device()
            print(f"  torch-directml detects a DirectML device: {dev}")
            print("  run_auto_train.py can use this AMD GPU via torch-directml (DirectML) on Windows.")
            print()
            print("  To ensure best results for AMD GPUs on Windows:")
            print("    1. Install/upgrade: pip install -r requirements.txt")
            print("    2. Install torch-directml (Windows + DirectML):")
            print("         pip install torch-directml")
            print("    3. (Optional) If you have a separate PyTorch install, you can remove it first:")
            print("         pip uninstall torch -y")
            print("    4. Re-run this script to confirm detection:")
            print("         python scripts/check_gpu.py")
        except Exception:
            print("  torch-directml is installed but failed to enumerate a DirectML device.")
            print("  Ensure you are on Windows and have the latest GPU driver / DirectML support.")
    else:
        print("  PyTorch does NOT see an NVIDIA GPU or DirectML device (CPU-only build).")
        print()
        print("  If you have an NVIDIA GPU and want CUDA support, install PyTorch with CUDA:")
        print()
        print("    pip uninstall torch -y")
        print("    pip install torch --index-url https://download.pytorch.org/whl/cu121")
        print()
        print("  If you have an AMD GPU on Windows, install DirectML support for PyTorch:")
        print()
        print("    pip install torch-directml")
        print("    pip install -r requirements.txt")
        print()
        print("  After installation, re-run:")
        print("    python scripts/check_gpu.py")
        print()
        print("  4. Run this script again to confirm:")
        print("       python scripts/check_gpu.py")
        print()
    print("=" * 64)


if __name__ == "__main__":
    main()
