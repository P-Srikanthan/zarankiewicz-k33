"""Orchestrate Round 2 focused Zarankiewicz CUDA GPU sweep on Google Colab T4."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SESSION = "zarankiewicz-t4-r2"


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

        uploads = [
            ("solver_gpu.cu", "/content/solver_gpu.cu"),
            ("verify_zarankiewicz.py", "/content/verify_zarankiewicz.py"),
            ("witnesses/z_16_18_3_3.txt", "/content/w_16_18.txt"),
            ("witnesses/z_18_20_3_3.txt", "/content/w_18_20.txt"),
            ("witnesses/z_19_21_3_3.txt", "/content/w_19_21.txt"),
            ("witnesses/z_20_22_3_3.txt", "/content/w_20_22.txt"),
            ("witnesses/z_21_23_3_3.txt", "/content/w_21_23.txt"),
        ]
        for local_rel, remote in uploads:
            p = ROOT / local_rel
            if p.exists():
                run_cmd(["colab.exe", "upload", "-s", SESSION, str(p), remote])

        run_cmd([
            "colab.exe", "exec", "-s", SESSION,
            "-f", str(ROOT / "run_colab_sweep.py"),
            "--timeout", "0",
        ])

        for fname in [
            "z_16_18_3_3_r2.txt",
            "z_18_20_3_3_r2.txt",
            "z_19_21_3_3_r2.txt",
            "z_20_22_3_3_r2.txt",
            "z_21_23_3_3_r2.txt",
        ]:
            run_cmd(
                [
                    "colab.exe", "download", "-s", SESSION,
                    f"/content/results/{fname}",
                    str(ROOT / "witnesses" / fname),
                ],
                check=False,
            )
    finally:
        if created:
            print(f"[orch] Stopping Colab session {SESSION}...", flush=True)
            subprocess.run(["colab.exe", "stop", "-s", SESSION], check=False)


if __name__ == "__main__":
    main()
