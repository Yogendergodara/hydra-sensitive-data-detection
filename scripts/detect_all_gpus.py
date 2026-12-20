#!/usr/bin/env python3
"""
Cross-check for GPUs on the system (Windows-focused). Detects:
 - CUDA via PyTorch
 - NVML (NVIDIA) via pynvml (if installed)
 - DirectML via torch-directml (AMD on Windows)
 - System video controllers (PowerShell Get-CimInstance on Windows)

Run:
  python scripts/detect_all_gpus.py
"""

import json
import platform
import subprocess
import sys


def run_cmd(cmd: str):
    try:
        out = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, text=True)
        return out.strip()
    except Exception as e:
        return None


def probe_torch_cuda():
    try:
        import torch
    except Exception as e:
        print("torch import failed:", e)
        return
    try:
        cuda = torch.cuda.is_available()
        print("CUDA available:", cuda)
        if cuda:
            n = torch.cuda.device_count()
            print(f"  torch reports {n} CUDA device(s)")
            for i in range(n):
                p = torch.cuda.get_device_properties(i)
                print(f"    CUDA device {i}: {p.name} ({p.total_memory/(1024**3):.1f} GB)")
    except Exception as e:
        print("Error probing CUDA via torch:", e)


def probe_pynvml():
    try:
        import pynvml
        pynvml.nvmlInit()
        cnt = pynvml.nvmlDeviceGetCount()
        print(f"NVML reports {cnt} device(s)")
        for i in range(cnt):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(h)
            if isinstance(name, bytes):
                name = name.decode()
            mem = pynvml.nvmlDeviceGetMemoryInfo(h).total / (1024**3)
            print(f"  NVML device {i}: {name} ({mem:.1f} GB)")
        pynvml.nvmlShutdown()
    except Exception as e:
        print("pynvml not available or failed:", e)


def probe_directml():
    try:
        import torch_directml as dml
        dev = dml.device()
        print("DirectML device:", dev)
    except Exception as e:
        print("torch-directml not available or failed:", e)


def probe_system():
    system = platform.system()
    print("Platform:", system)
    if system == "Windows":
        # Use PowerShell to fetch Win32_VideoController details as JSON
        cmd = 'powershell -Command "Get-CimInstance Win32_VideoController | Select Name, AdapterCompatibility, DriverVersion, PNPDeviceID, AdapterRAM | ConvertTo-Json"'
        out = run_cmd(cmd)
        if not out:
            print("PowerShell query returned no output or failed.")
            return
        try:
            parsed = json.loads(out)
            if isinstance(parsed, dict):
                parsed = [parsed]
            for i, item in enumerate(parsed):
                ram = item.get("AdapterRAM")
                ram_gb = (int(ram) / (1024**3)) if isinstance(ram, int) else None
                print(f"  Controller {i}: {item.get('Name')} - {item.get('AdapterCompatibility')} - Driver {item.get('DriverVersion')} - RAM {ram_gb if ram_gb is None else f'{ram_gb:.1f} GB'}")
        except Exception:
            print("Raw PowerShell output:\n", out)
    else:
        # Linux / macOS fallback: use lspci where available
        out = run_cmd("lspci -nn | grep -i -E 'vga|3d|display' || true")
        print("PCI devices:\n", out or "(no lspci output)")


def main():
    print("=== GPU detection summary ===")
    probe_torch_cuda()
    print()
    probe_directml()
    print()
    probe_pynvml()
    print()
    probe_system()


if __name__ == '__main__':
    main()
