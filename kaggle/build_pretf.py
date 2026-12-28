"""Packs pretf.py into a notebook: one seed per GPU, both share stage-1 predictions.   python build_pretf.py <run> <seed a> <seed b>
The two seeds use different, pre-set learning rates for the label stages; both are kept whatever they score."""
import json, sys; from pathlib import Path
run, a, b = sys.argv[1:4]; h = Path(__file__).parent; code = (h/"pretf.py").read_text()
go = f'SEEDS, RATES = ["{a}", "{b}"], ["5e-4", "2.5e-4"]\n' + '''import os, subprocess, sys, time, torch
from pathlib import Path
print(torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
print("earlier runs attached:", sorted(p.name for p in Path("/kaggle/input").rglob("gentf_big*_pred_*.npz")))
assert torch.cuda.device_count() == 2, "pick GPU T4 x2 in the session options"
ps = [subprocess.Popen([sys.executable, "-u", "pretf.py", str(i), s], env={**os.environ, "SEEDS": " ".join(SEEDS), "FLR": r}, stdout=open(f"log{i}.txt", "w"), stderr=subprocess.STDOUT) for i, (s, r) in enumerate(zip(SEEDS, RATES))]
seen = [0, 0]
while True:
    alive = any(p.poll() is None for p in ps)
    for i, p in enumerate(ps):
        t = open(f"log{i}.txt").read(); print(t[seen[i]:], end="", flush=True); seen[i] = len(t)
        if p.poll(): Path(f"stopped{SEEDS[i]}").touch()       # tells the other GPU not to wait
    if not alive: break
    time.sleep(20)
print("exit codes", [p.returncode for p in ps])'''
cell = lambda s: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.splitlines(keepends=True))
nb = dict(metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"), language_info=dict(name="python")), nbformat=4, nbformat_minor=4, cells=[cell("%%writefile pretf.py\n" + code), cell(go)])
o = h/f"pretf_{run}.ipynb"; o.write_text(json.dumps(nb, indent=1)); print("wrote", o, len(o.read_text())//1000, "KB")
