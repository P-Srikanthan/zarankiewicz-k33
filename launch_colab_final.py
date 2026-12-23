"""Run Option B rectangular GPU sweep + Lean 4 formal verification on Colab T4."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SESSION = "zarankiewicz-final"


def run_cmd(cmd: list[str], check: bool = True) -> int:
    print(f"[orch] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if check and rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")
    return rc


def main() -> None:
    created = False
    try:
        run_cmd(["colab.exe", "new", "--gpu", "T4", "-s", SESSION])
        created = True

        for local_rel, remote in [
            ("solver_gpu.cu", "/content/solver_gpu.cu"),
            ("verify_zarankiewicz.py", "/content/verify_zarankiewicz.py"),
            ("witnesses/z_17_19_3_3_e150.txt", "/content/w_17_19.txt"),
            ("witnesses/z_16_19_3_3_e142.txt", "/content/w_16_19.txt"),
            ("witnesses/z_16_18_3_3.txt", "/content/w_16_18.txt"),
            ("witnesses/z_19_21_3_3.txt", "/content/w_19_21.txt"),
        ]:
            run_cmd(["colab.exe", "upload", "-s", SESSION, str(ROOT / local_rel), remote])

        run_cmd([
            "colab.exe", "exec", "-s", SESSION,
            "-f", str(ROOT / "run_colab_saurabh_and_lean.py"),
            "--timeout", "0",
        ])

        (ROOT / "lean_verify").mkdir(exist_ok=True)
        for remote, local in [
            ("/content/results/z_13_19_3_3.txt", "witnesses/z_13_19_3_3.txt"),
            ("/content/results/z_14_19_3_3.txt", "witnesses/z_14_19_3_3.txt"),
            ("/content/results/z_14_20_3_3.txt", "witnesses/z_14_20_3_3.txt"),
            ("/content/results/z_16_19_3_3.txt", "witnesses/z_16_19_3_3.txt"),
            ("/content/results/z_16_20_3_3.txt", "witnesses/z_16_20_3_3.txt"),
            ("/content/results/z_17_20_3_3.txt", "witnesses/z_17_20_3_3.txt"),
            ("/content/results/lean_verify/ZarankiewiczWitnesses.lean", "lean_verify/ZarankiewiczWitnesses.lean"),
        ]:
            run_cmd(["colab.exe", "download", "-s", SESSION, remote, str(ROOT / local)], check=False)
    finally:
        if created:
            print(f"[orch] Stopping Colab session {SESSION}...", flush=True)
            subprocess.run(["colab.exe", "stop", "-s", SESSION], check=False)


if __name__ == "__main__":
    main()
