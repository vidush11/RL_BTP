"""Tables of tables.md: mean and spread over seeds of every gpi_log.txt and the last train_log.txt evaluation.
Run: python3 tables.py tests/world_ladder_E1_E4 > tests/world_ladder_E1_E4/tables.md"""
import re, sys

import numpy as np

RUNS = sys.argv[1]  # folder with <world>/seed<s>/gpi_log.txt and train_log.txt
W = ["E1", "E2", "E3", "E4"]
R, T = {}, {}
for w in W:
    for s in range(3):
        task = None
        for line in open(f"{RUNS}/{w}/seed{s}/gpi_log.txt"):
            m = re.match(r"TASK (.*): weights", line)
            if m: task = m.group(1); continue
            m = re.match(r"  (\S.*?)\s{2,}(-?[\d.]+)\s", line)
            if m and task and m.group(1) != "policy":
                R.setdefault((w, task, m.group(1)), []).append(float(m.group(2)))
        txt = open(f"{RUNS}/{w}/seed{s}/train_log.txt").read().split("\nsteps 3,000,000")[1]
        for line in txt.splitlines():
            m = re.match(r"  (\S.*?)\s{2,}(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.inf]+)x?$", line)
            if m: T.setdefault((w, m.group(1)), []).append([float(m.group(i)) for i in (2, 3, 4)])
tasks = list(dict.fromkeys(k[1] for k in R))
f = lambda v: f"{np.mean(v):.2f}±{np.std(v):.2f}"
print("## GPI: task score (reward/step), mean±sd over 3 seeds")
for t in tasks:
    ws = [w for w in W if (w, t, "GPI") in R]
    print(f"\n### {t}")
    print("| world | random | best skill alone | local demons | GPI |\n|---|---|---|---|---|")
    for w in ws:
        alone = [k[2] for k in R if k[0] == w and k[1] == t and k[2].endswith(" alone")]
        b = max(alone, key=lambda p: np.mean(R[w, t, p]))
        print(f"| {w} | {f(R[w,t,'random'])} | {f(R[w,t,b])} ({b[:-6]}) | {f(R[w,t,'local demons'])} | {f(R[w,t,'GPI'])} |")
print("\n## Control demons at 3M: learned / random ratio")
names = list(dict.fromkeys(k[1] for k in T if "[ctrl]" in k[1]))
print("| skill | " + " | ".join(W) + " |\n" + "|---" * (len(W) + 1) + "|")
for n in names:
    print(f"| {n} | " + " | ".join(f"{np.mean([r[2] for r in T[w,n]]):.2f}× ({np.mean([r[0] for r in T[w,n]]):.3f} vs {np.mean([r[1] for r in T[w,n]]):.3f})" if (w, n) in T else "-" for w in W) + " |")
print("\n## Prediction demons at 3M: mean |predicted - actual|")
names = list(dict.fromkeys(k[1] for k in T if "[ctrl]" not in k[1]))
print("| demon | " + " | ".join(W) + " |\n" + "|---" * (len(W) + 1) + "|")
for n in names:
    print(f"| {n.replace('|', '\\|')} | " + " | ".join(f"{np.mean([r[2] for r in T[w,n]]):.2f}" if (w, n) in T else "-" for w in W) + " |")
