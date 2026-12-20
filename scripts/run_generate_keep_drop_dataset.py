"""
Create keep/drop CSV dataset now (generation time only). At training time we only load these CSVs.

Run from project root:
  python scripts/run_generate_keep_drop_dataset.py

If Hydra is not trained yet, uses --from-gold-only (builds CSV from gold labels + non-overlapping spans).
If Hydra exists at saved_models/latest, uses it to generate from predictions vs gold.

Options: --hydra-dir PATH  --max-samples N  --from-gold-only  --out-dir PATH
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "datasets" / "balanced" / "keep_drop_training"

def main():
    hydra_pt = ROOT / "saved_models" / "latest" / "hydra.pt"
    argv = sys.argv[1:]
    use_gold_only = any(a == "--from-gold-only" for a in argv)
    if not use_gold_only and not hydra_pt.exists():
        use_gold_only = True
        print("Hydra not found. Generating from gold only (--from-gold-only).")
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "generate_keep_drop_dataset.py"),
        "--out-dir", str(DEFAULT_OUT),
        "--balance",
    ]
    if use_gold_only:
        cmd.append("--from-gold-only")
    else:
        cmd.extend(["--hydra-dir", "saved_models/latest"])
    # Overrides from argv
    i = 0
    while i < len(argv):
        if argv[i] == "--hydra-dir" and i + 1 < len(argv):
            if "--hydra-dir" in cmd:
                cmd[cmd.index("saved_models/latest")] = argv[i + 1]
            i += 2
            continue
        if argv[i] == "--max-samples" and i + 1 < len(argv):
            cmd.extend(["--max-samples", argv[i + 1]])
            i += 2
            continue
        if argv[i] == "--out-dir" and i + 1 < len(argv):
            idx = cmd.index(str(DEFAULT_OUT))
            cmd[idx] = argv[i + 1]
            i += 2
            continue
        if argv[i] == "--from-gold-only":
            i += 1
            continue
        i += 1
    return subprocess.run(cmd, cwd=str(ROOT)).returncode

if __name__ == "__main__":
    sys.exit(main())
