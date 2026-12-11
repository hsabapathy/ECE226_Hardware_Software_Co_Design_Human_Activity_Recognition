import time
import os
import sys
import subprocess
from datetime import datetime

import numpy as np
import torch

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(root)
sys.path.append(root)

from har_torch import get_dataloaders

log_file = "cpu_benchmark/results/power_log.txt"
report_file = "cpu_benchmark/results/cpu_report.txt"

torch.set_num_threads(1)


def mlp(x, w1, b1, w2, b2, w3, b3):
    h1 = np.maximum(x @ w1 + b1, 0)
    h2 = np.maximum(h1 @ w2 + b2, 0)
    return h2 @ w3 + b3


def get_weights(path):
    sd = torch.load(path)
    w1 = sd["0.weight"].numpy().T
    b1 = sd["0.bias"].numpy()
    w2 = sd["2.weight"].numpy().T
    b2 = sd["2.bias"].numpy()
    w3 = sd["4.weight"].numpy().T
    b3 = sd["4.bias"].numpy()
    return w1, b1, w2, b2, w3, b3


def torch_model(path, n_in):
    m = torch.nn.Sequential(
        torch.nn.Linear(n_in, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 6),
    )
    m.load_state_dict(torch.load(path))
    m.eval()
    return m


def median_time(fn, x, n):
    for i in range(200):
        fn(x)
    times = []
    for i in range(n):
        t0 = time.perf_counter()
        fn(x)
        times.append(time.perf_counter() - t0)
    return np.median(times) * 1e6


def run_for(fn, x, seconds):
    start = time.time()
    while time.time() - start < seconds:
        fn(x)
    return start, time.time()


def avg_power(samples, start, end):
    vals = []
    for t, p in samples:
        if t >= start + 2 and t <= end - 1:
            vals.append(p)
    return sum(vals) / len(vals)


def sysctl(name):
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True).stdout.strip()
    except Exception:
        return "unknown"


if not os.path.exists(log_file):
    print("start powermetrics first")
    exit()

chip = sysctl("machdep.cpu.brand_string")
cores = sysctl("hw.ncpu")

full = get_weights("har_mlp_torch.pt")
small = get_weights("pca/har_mlp_torch_pca32.pt")
full_t = torch_model("har_mlp_torch.pt", 561)
small_t = torch_model("pca/har_mlp_torch_pca32.pt", 32)
pca = np.load("pca/har_pca32_proj.npz")
pw = pca["W"].T
pb = pca["b"]

train_dl, val_dl, test_dl, info = get_dataloaders(batch_size=64, seed=0)
x_list = []
y_list = []
for xb, yb in test_dl:
    x_list.append(xb.numpy())
    y_list.append(yb.numpy())
x_full = np.concatenate(x_list)
y_full = np.concatenate(y_list)

x_raw = np.loadtxt("data/UCI HAR Dataset/test/X_test.txt", dtype=np.float32)
y_raw = np.loadtxt("data/UCI HAR Dataset/test/y_test.txt", dtype=np.int64) - 1
x_pca = (x_raw @ pw + pb).astype(np.float32)

acc_full = np.mean(np.argmax(mlp(x_full, *full), axis=1) == y_full) * 100
acc_pca = np.mean(np.argmax(mlp(x_pca, *small), axis=1) == y_raw) * 100
n_test = len(x_raw)


def full_np(x):
    return mlp(x, *full)


def pca_np(x):
    return mlp(x, *small)


def proj_np(x):
    return mlp(x @ pw + pb, *small)


def full_torch(x):
    with torch.no_grad():
        return full_t(x)


def pca_torch(x):
    with torch.no_grad():
        return small_t(x)


a = x_full[0:1]
b = x_pca[0:1]
c = x_raw[0:1]

print("measuring latency")
n = 10000
lat_full = median_time(full_np, a, n)
lat_pca = median_time(pca_np, b, n)
lat_proj = median_time(proj_np, c, n)
lat_full_torch = median_time(full_torch, torch.from_numpy(a), n)
lat_pca_torch = median_time(pca_torch, torch.from_numpy(b), n)
batch_full = median_time(full_np, x_full, 200) / n_test
batch_proj = median_time(proj_np, x_raw, 200) / n_test

print("idle for 15 s, dont touch anything")
idle_start = time.time()
time.sleep(15)
idle_end = time.time()

print("running full model, batch 1")
s1, e1 = run_for(full_np, a, 20)
print("running pca model, batch 1")
s2, e2 = run_for(pca_np, b, 20)
print("running pca + projection, batch 1")
s3, e3 = run_for(proj_np, c, 20)
print("running full model, full batch")
s4, e4 = run_for(full_np, x_full, 20)
print("running pca + projection, full batch")
s5, e5 = run_for(proj_np, x_raw, 20)

time.sleep(3)

samples = []
t = None
for line in open(log_file):
    if "Sampled system activity (" in line:
        s = line.split("(")[1].split(")")[0]
        t = datetime.strptime(s, "%a %b %d %H:%M:%S %Y %z").timestamp()
    if line.startswith("CPU Power:") and t is not None:
        mw = float(line.split(":")[1].replace("mW", "").strip())
        samples.append((t, mw / 1000))

p_idle = avg_power(samples, idle_start, idle_end)
p1 = avg_power(samples, s1, e1)
p2 = avg_power(samples, s2, e2)
p3 = avg_power(samples, s3, e3)
p4 = avg_power(samples, s4, e4)
p5 = avg_power(samples, s5, e5)

rows = [
    ["full, batch 1", lat_full, p1],
    ["pca, batch 1", lat_pca, p2],
    ["pca + projection, batch 1", lat_proj, p3],
    ["full, full batch (per sample)", batch_full, p4],
    ["pca + projection, full batch (per sample)", batch_proj, p5],
]

lines = []
lines.append("cpu: " + chip + ", " + cores + " cores")
lines.append("numpy float32, 1 thread, median of 10000 calls (batch 1) or 200 calls (full batch of " + str(n_test) + ")")
lines.append("")
lines.append("accuracy full: " + str(round(acc_full, 2)) + " %")
lines.append("accuracy pca: " + str(round(acc_pca, 2)) + " %")
lines.append("")
lines.append("pytorch batch 1 latency, full: " + str(round(lat_full_torch, 2)) + " us")
lines.append("pytorch batch 1 latency, pca: " + str(round(lat_pca_torch, 2)) + " us")
lines.append("")
lines.append("idle power: " + str(round(p_idle, 3)) + " W")
lines.append("")
for name, lat, p in rows:
    extra = p - p_idle
    lines.append(name)
    lines.append("  time: " + str(round(lat, 3)) + " us")
    lines.append("  busy power: " + str(round(p, 3)) + " W")
    lines.append("  power above idle: " + str(round(extra, 3)) + " W")
    lines.append("  energy (busy): " + str(round(p * lat, 3)) + " uJ")
    lines.append("  energy (above idle): " + str(round(extra * lat, 3)) + " uJ")
    lines.append("")

for line in lines:
    print(line)

f = open(report_file, "w")
f.write("\n".join(lines))
f.close()
print("saved to", report_file)
