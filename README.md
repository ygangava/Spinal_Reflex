# Spinal reflexes for robots

ECE 662 (Neuromorphic Computing, Duke), Team 12.

A simulated Franka Panda arm holds a pose under an operational-space controller (OSC) and gets pushed. A small
**event-driven spiking neural network (SNN)** works like a spinal reflex: it watches for changes in the arm's
state and adds a corrective torque on top of the OSC, so the push is cancelled before much error builds up.
We compare it with MLP reflexes and a classical momentum observer, on rejection quality and on compute cost.
The SNN is built to run on an FPGA.

```
push → arm state → features → send-on-delta events → SNN (64 LIF neurons) → torque → + OSC → arm
```

## What works now
- **Sim:** MuJoCo + Menagerie Panda at 1 kHz, our own OSC, real torque and torque-rate limits, impact /
  sustained / slow-press pushes, sensor noise and model mismatch.
- **Baselines:** OSC alone, high-gain OSC, a delayed oracle (the true push torque), and a momentum observer.
- **Learned reflexes:** periodic MLP (every tick), delta MLP (only on events), and the SNN.
- **SNN:** surrogate-gradient training (BPTT, DAgger, noise-aware). It uses 0 ops when calm and about 70 adds per
  tick during a push, and holds sustained pushes to about 4 mm (OSC alone: about 27 mm).
- **Fixed point:** a bit-exact integer SNN (the golden model) that matches float in closed loop, plus exported
  hex vectors for the SystemVerilog testbench.
- **Next:** SystemVerilog RTL and synthesis.

## Setup
```bash
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git
python -m venv venv && venv/bin/pip install -r requirements-mlp.txt
venv/bin/python -m pytest -q
```

## Layout
```
osc.py, disturbance.py   sim: OSC controller + run_episode; push sets (impact / sustained / press)
reflexes/                reflex interface + every non-spiking reflex
                         (encoder = send-on-delta, MLP, delta MLP, momentum observer)
reflex_snn/              the SNN: float model + reflex, torch LIF for training, fixed-point golden model
scripts/                 one script per experiment (data, training, sweeps, plots); run as python -m scripts.<name>
tests/                   pytest suite (fast, no long sims)
models/                  trained weights (.npz + JSON metadata, no pickle)
results/                 sweep CSVs per experiment; plots in results/renders/
runs/                    generated data, old model copies, golden vectors (gitignored: regenerate with scripts)
docs/                    design notes and results write-ups (IDEA.md = framing and main numbers)
mujoco_menagerie/        Franka Panda model (cloned separately, gitignored)
```

## Sim and models
All commands run from the repo root with `venv/bin/python`.

**Sim** (`osc.py`, `disturbance.py`)
- MuJoCo Panda at 1 ms ticks; our own OSC holds the hand at a fixed pose, with limits on the total torque
  (87 / 12 N·m, 1000 N·m/s).
- `run_episode(push, reflex=…)` pushes the hand, adds the reflex torque to the OSC every tick, and logs everything,
  including the true push torque −JᵀF (the training label).
- Run: `python osc.py` → `runs/grid_seed0/` (24 impact pushes, OSC only)

**OSC / high-KP**
- No reflex: the controller alone, at normal or very stiff gains.
- The floor any reflex has to beat.
- Run: `python -m scripts.baseline` → `results/renders/baseline.png`

**Delayed oracle**
- Applies the true push torque, D ms late.
- Upper bound: the best any reflex could do at that latency.
- Run: `python -m scripts.oracle_delay`

**Momentum observer**
- Classical: estimates the push from the dynamics model and joint momentum. No training.
- One gain K_O sets its speed; ~112 MACs every tick.
- Run: `python -m scripts.observer compare` (also `ablate`, `sweep`)

**Periodic MLP**
- 28 features → 64 tanh → 7 torques, every tick; trained on the push torque with 2 DAgger rounds.
- Accurate, but 2,240 MACs every tick, even when calm.
- Train: `python -m scripts.mlp train` · test: `python -m scripts.mlp evaluate`

**Delta MLP**
- Same MLP, but only recomputes on ticks where the send-on-delta encoder fires; holds its output otherwise.
- 0 ops when calm.
- Run: `python -m scripts.delta_mlp` (sweeps the threshold k; also prints the SNN row)

**SNN**
- Events → 64 leaky integrate-and-fire neurons → each spike adds its row into 7 non-leaky torque accumulators.
  Adds only, no multiplies.
- Surrogate-gradient training + DAgger + noise; 0 ops calm, ~70 adds/tick during a push.
- Data: `python -m scripts.snn_data` · train: `python -m scripts.snn_train` · eval: `python -m scripts.delta_mlp`

**Fixed-point SNN (golden model)**
- The same SNN in integers, bit-exact: the spec for the SystemVerilog.
- Matches float in closed loop; exports hex ROMs + test vectors.
- Run: `python -m reflex_snn.snn_fixed` → `runs/golden/`

**Robustness sweeps** (every reflex): `python -m scripts.noise_sweep` · `python -m scripts.mismatch_sweep`
