"""Print the UUID of the single least-used MIG slice (prefers >=40 GB slices).
Used as: export CUDA_VISIBLE_DEVICES=$(python3 code/pick_mig.py)"""
import re, subprocess, xml.etree.ElementTree as E

lst = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
uuid, g = {}, -1
for line in lst.splitlines():
    m = re.match(r"GPU (\d+):", line)
    if m:
        g = int(m.group(1)); continue
    m = re.search(r"MIG \S+\s+Device\s+(\d+): \(UUID: (MIG-[^)]+)\)", line)
    if m:
        uuid[(g, int(m.group(1)))] = m.group(2)

root = E.fromstring(subprocess.run(["nvidia-smi", "-q", "-x"], capture_output=True, text=True).stdout)
cands = []
for i, gpu in enumerate(root.findall("gpu")):
    for md in gpu.findall("mig_devices/mig_device"):
        k = (i, int(md.findtext("index")))
        used = int(md.findtext("fb_memory_usage/used").split()[0])
        total = int(md.findtext("fb_memory_usage/total").split()[0])
        if k in uuid:
            cands.append((total < 40000, used, k, uuid[k], total))
cands.sort()
best = cands[0]
import sys
print(f"picked GPU{best[2][0]} MIG{best[2][1]} used={best[1]}MiB total={best[4]}MiB", file=sys.stderr)
print(best[3])
