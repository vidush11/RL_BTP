# Many Skills from One Stream of Experience

**B.Tech project in reinforcement learning, IIIT-Delhi, under Prof. Sanjit Kaul (2026).**

Can one robot learn many predictions and skills at once, from a single stream of random experience, and reuse them for tasks it was never trained on? This repository builds a **Horde** of off-policy GQ(λ) learners on a simulated robot and extends it with **successor features and generalized policy improvement (GPI)** for zero-shot transfer.

📄 **[Report (PDF)](docs/report.pdf)** ([LaTeX source](docs/paper/main.tex)) · [Pseudocode](docs/horde_gpi_pseudocode.pdf) · [Semester 1 poster](docs/semester1_poster.pdf)

![GPI on three new tasks](docs/figures/gpi_tasks.gif)

*GPI solving three tasks it was never trained on, from five starting positions. Trail colour shows which learned skill's predictions gave the highest value.*

## Highlights

- **19 learners, one experience stream.** 4 prediction demons, 3 control skills (seek light, spin, avoid obstacles) and 12 successor-feature demons learn in parallel and off-policy while the robot moves randomly. They share one tile-coded representation: 14,735 binary features, of which 54 are active at a time.
- **Stable off-policy control.** A diverging run was traced to importance ratios of about 25 inflating the eligibility trace (a factor of γλρ ≈ 7.1 per step). Capping the ratio in the trace, as in Retrace, bounds that factor by 0.285. Nothing has diverged since.
- **Coverage beats the on/off-policy distinction.** The Horde beat plain on-policy Sarsa(λ) on all three skills (seek light 7.2× vs 3.4× a random policy), because plain on-policy learning parked at the light. Exploring starts fixed that (13.5×).
- **Zero-shot transfer to 8 new tasks.** GPI matched or beat every individually learned skill on all 8, with no task-specific training: +73% on *seek light safely*, with bumps falling from 0.181 to 0.001 per step. A Sarsa(λ) learner trained from scratch needed a median of 225k steps to catch up on 5 tasks, and had not caught up on the other 3 after 3M steps.

| task | reward | best skill | GPI | trained from scratch (3M) | from-scratch learner reaches GPI |
|---|---|---:|---:|---:|---:|
| seek light safely | light − 2 bump | 0.238 | **0.411** | 1.110 | 225k steps |
| hide from light | avoid − light | 0.771 | **0.789** | 0.819 | 350k |
| move fast safely | avoid + velocity | 0.808 | **0.846** | 1.107 | 125k |
| seek light, keep distance | light + avoid | 0.854 | **0.935** | 1.690 | 350k |
| seek light fast | light + velocity | 0.612 | **0.789** | 1.120 | 200k |
| spin safely | spin − 2 bump | 0.716 | **0.716** | 0.543 | never |
| spin in the dark | spin − light | 0.645 | **0.672** | 0.570 | never (stable) |
| spin and avoid | spin + avoid | 1.078 | **1.433** | 1.344 | never |

Task reward per step over the same 100 start states × 250 steps. All results are from a single training seed; see the [report](docs/report.pdf) for the set-up, observations and limitations.

## Code

| file | what it does |
|---|---|
| `worlds.py` | the worlds (E0-E4): arena size, pillars, lights, charging spot, death trap, sliding pillars |
| `env.py` | the simulated robot: 3 × 3 m arena, two pillars, a light with shadows, 13 sensor readings, 5 actions |
| `features.py` | tile coding of 11 sensor groups into one shared binary feature vector |
| `demons.py` | every demon: cumulant, discount, target policy (prediction, control and successor-feature demons) |
| `horde.py` | vectorised GQ(λ) update for all demons at once |
| `main.py` | trains the Horde from sticky-random behaviour and evaluates it every 25k steps |
| `gpi.py` | evaluates random, single skills, value sum and GPI on the tasks |
| `onpolicy/onpolicy.py` | Sarsa(λ) baseline for one skill or one task (plain or with exploring starts) |
| `tests/` | one folder per experiment, each with a `notes.txt` (question, set-up, results, conclusions, how to reproduce) |

Requirements: Python 3 with `numpy` and `matplotlib`.

```bash
python3 main.py                                               # train the 19-demon Horde (3M steps), writes results/checkpoint.npz
python3 gpi.py                                                # GPI and baselines on all tasks, writes results/gpi_log.txt
python3 onpolicy/onpolicy.py "seek light safely" episodic     # from-scratch baseline for one task
```

## References

- Sutton et al. (2011). Horde: A scalable real-time architecture for learning knowledge from unsupervised sensorimotor interaction. *AAMAS*.
- Maei & Sutton (2010). GQ(λ): A general gradient algorithm for temporal-difference prediction learning with eligibility traces. *AGI*.
- Barreto et al. (2017). Successor features for transfer in reinforcement learning. *NeurIPS*.
- Munos et al. (2016). Safe and efficient off-policy reinforcement learning. *NeurIPS*.
