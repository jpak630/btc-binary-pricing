"""Rebuild every result from the downloaded data, in order, with one command.

    python scripts/run_all.py              # panel + all analyses
    python scripts/run_all.py --with-btc   # also re-run the BTC-only calibration steps

Downloads are separate (download_markets.py, download_binance.py, download_trades.py)
because they hit external APIs. Each step's output is saved to logs/<step>.txt.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BTC_ONLY = ["validate_reference.py", "calibrate_fairvalue.py"]     # need markets + BTC data only
PIPELINE = ["build_panel.py", "test_h1.py", "tails.py", "train_model.py", "economics.py"]


def main():
    steps = (BTC_ONLY if "--with-btc" in sys.argv else []) + PIPELINE
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    for script in steps:
        t0 = time.time()
        print(f"--> {script}", flush=True)
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        (logs / f"{Path(script).stem}.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
        if r.returncode != 0:
            print(r.stderr[-3000:])
            sys.exit(f"{script} failed (see logs/{Path(script).stem}.txt)")
        print(f"    done in {time.time() - t0:.0f}s", flush=True)
    print("all results rebuilt: data/*.csv, figures/*.png, logs/*.txt")


if __name__ == "__main__":
    main()
