# Q-Board: Interactive Quantum Computing Simulator (PNW)

A Streamlit + Qiskit app for learning quantum computing: build circuits with gates, see Bloch spheres and probabilities, play a level-based puzzle game, and explore algorithms and noise.

This folder holds three versions of the project.

| Folder | Version | What it has |
|---|---|---|
| `1_start_version/` | Starting version (single page) | Single-qubit playground (H, X, Z), Bell state demo, Deutsch–Jozsa demo, Grover demo, 2-qubit circuit builder |
| `2_main_version/` | Q-Board v2 (full app) | Sidebar with five modules: **Puzzle Game** (10 levels × 10 questions, XP), **Algorithm**, **Q-Composer** (IBM-Composer-style builder incl. RX/RY/RZ, CCX), **Learn**, **Noise Lab** |
| `3_extended_version/` | Q-Board Extended | Circuit builder (1–3 qubits) with noise simulation, state evolution slider, circuit metrics, classical comparison |

## Run

```sh
pip install -r requirements.txt
cd 2_main_version        # or 1_start_version / 3_extended_version
streamlit run app.py
```

Use the pinned Qiskit range in `requirements.txt`. With Qiskit 2.6.3, Streamlit crashed (segmentation fault) the second time the page reran in testing. Qiskit 2.2 runs cleanly.

## Changes (Dec 2026)

All three versions were tested in a browser: every module loads, and buttons, levels and settings were clicked through without errors.

### 2_main_version
**Puzzle Game**
- The SUCCESS message now shows after a correct answer (it used to be wiped by the page reload).
- A **Target State** panel shows the goal for every question (Bloch sphere or Q-sphere plus probabilities). Objectives are written as kets, e.g. `Create (|000⟩ + |100⟩)/√2`.
- No question starts already solved (previously about 1 in 10 gave free XP).
- Level 3 now asks for all four Bell states, with a hint for each. Levels 6+ add CX(1,2) and levels 7+ add X gates for more variety.
- Adding a CX with the same control and target shows a warning.
- Restart resets the level, question, XP and gates.

**Q-Composer**
- CCX has a "Control 2" selector. Before, its second control was fixed to q0, so CCX silently did nothing when q0 was used.
- Invalid CX/CCX choices show a warning.

**Algorithm: Grover**
- Grover now runs the optimal number of iterations (⌊π/4·√N⌋). Target probability rose from 78% to 94.5% for 3 qubits and from 47% to 96% for 4 qubits.

**General**
- Matplotlib figures are closed after drawing, so memory no longer grows with every click.

**Quantum Maze module** (`modules/game_levels.py`, not yet linked from `app.py`)
- `st.experimental_rerun()` is replaced with `st.rerun()`, so Back/Next work.
- The solution circuit is hidden behind a "Show solution" expander.
- Undo works with Qiskit 2.

### 3_extended_version
- Ticking State Evolution before adding a gate no longer crashes it.
- Lowering the qubit count after adding gates no longer crashes it (gates that no longer fit are skipped).
- A CX with the same control and target shows a warning instead of crashing.
- Noise now applies to every gate (H, X, Y, Z at 5%, CX at 10%), and the circuit is transpiled before simulation.
- The classical comparison now shows the bit flips needed to reach the circuit's most likely output.
- Probability bars are sorted.

### 1_start_version
- Unchanged. All buttons tested and working.
