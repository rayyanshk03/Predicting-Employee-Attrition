"""Packs gentf_big.py into a notebook that trains folds 0,2,4 on GPU 0 and 1,3 on GPU 1."""
import json; from pathlib import Path
h = Path(__file__).parent; code = (h / "gentf_big.py").read_text()
run = '''import subprocess, sys, time, torch
print(torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
assert torch.cuda.device_count() == 2, "pick GPU T4 x2 in the session options"
ps = [subprocess.Popen([sys.executable, "-u", "gentf_big.py", *a], stdout=open(f"log{a[0]}.txt", "w"), stderr=subprocess.STDOUT) for a in (["0", "0", "2", "4"], ["1", "1", "3"])]
seen = [0, 0]
while True:
    alive = any(p.poll() is None for p in ps)
    for i in (0, 1):
        s = open(f"log{i}.txt").read(); print(s[seen[i]:], end="", flush=True); seen[i] = len(s)
    if not alive: break
    time.sleep(20)
assert all(p.returncode == 0 for p in ps), "a fold failed, see the log above"'''
cell = lambda s: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.splitlines(keepends=True))
nb = dict(metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"), language_info=dict(name="python")), nbformat=4, nbformat_minor=4, cells=[cell("%%writefile gentf_big.py\n" + code), cell(run)])
(h / "gentf_big.ipynb").write_text(json.dumps(nb, indent=1)); print("wrote", h / "gentf_big.ipynb")
