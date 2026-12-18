"""Reproduce every result and figure in order (about 10-15 minutes on a laptop CPU)."""
import subprocess, sys, time

STEPS = ["eda.py", "baselines.py", "mlp.py", "analysis.py", "sensitivity.py"]

for step in STEPS:
    t0 = time.time()
    print(f"\n===== {step} =====", flush=True)
    subprocess.run([sys.executable, step], check=True)
    print(f"----- {step} finished in {time.time() - t0:.0f} s", flush=True)
