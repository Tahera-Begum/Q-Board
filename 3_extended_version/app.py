import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
import random

# ✅ IMPORT MODULES
from modules.noise_simulator import run_noisy_simulation
from modules.classical_solver import solve_classically
from modules.state_evolution import build_circuit_steps
from modules.metrics import get_metrics

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(layout="wide", page_title="Q-Board Extended")

st.title("🧠 Quantum Q-Board (Extended Project)")

# -----------------------------
# SESSION STATE
# -----------------------------
if "ops" not in st.session_state:
    st.session_state.ops = []

# -----------------------------
# SIDEBAR
# -----------------------------
with st.sidebar:
    st.header("⚙️ Controls")

    n_q = st.selectbox("Qubits", [1, 2, 3], index=1)
    gate = st.selectbox("Gate", ["H", "X", "Y", "Z", "CX"])
    target = st.selectbox("Target", list(range(n_q)))

    control = None
    if gate == "CX":
        control = st.selectbox("Control", list(range(n_q)))

    if st.button("➕ Add Gate"):
        if gate == "CX" and control == target:
            st.warning("CX needs different control and target qubits.")
        else:
            op = {"gate": gate, "target": target}
            if gate == "CX":
                op["control"] = control
            st.session_state.ops.append(op)

    if st.button("↩ Undo"):
        if st.session_state.ops:
            st.session_state.ops.pop()

    if st.button("🗑 Clear"):
        st.session_state.ops = []

    st.markdown("---")

    # ✅ NEW FEATURES
    st.subheader("🧪 Advanced Features")
    enable_noise = st.checkbox("Enable Noise Simulation")
    compare_classical = st.checkbox("Compare Classical")
    show_steps = st.checkbox("State Evolution")

# -----------------------------
# BUILD CIRCUIT
# -----------------------------
def build_circuit(n, ops):
    qc = QuantumCircuit(n)
    for op in ops:
        g = op["gate"]
        t = op["target"]
        c = op.get("control")
        # skip gates that no longer fit after the qubit count was lowered
        if t >= n or (c is not None and (c >= n or c == t)):
            continue

        if g == "H":
            qc.h(t)
        elif g == "X":
            qc.x(t)
        elif g == "Y":
            qc.y(t)
        elif g == "Z":
            qc.z(t)
        elif g == "CX" and c is not None:
            qc.cx(c, t)

    return qc

qc = build_circuit(n_q, st.session_state.ops)

# -----------------------------
# STATE EVOLUTION
# -----------------------------
if show_steps:
    steps = build_circuit_steps(n_q, st.session_state.ops)
    if len(steps) > 1:
        step_index = st.slider("Step", 0, len(steps) - 1, len(steps) - 1)
        qc = steps[step_index]
    else:
        st.info("Add a gate to see the state evolve step by step.")

# -----------------------------
# MAIN DISPLAY
# -----------------------------
col1, col2 = st.columns([1.2, 1.5])

with col1:
    st.subheader("📜 Circuit")
    st.code(qc.draw(output="text"))

    st.subheader("⚙️ Operations")
    st.write(st.session_state.ops)

with col2:
    st.subheader("📊 Probability Distribution")

    # ✅ NOISE / IDEAL SWITCH
    if enable_noise:
        probs = run_noisy_simulation(qc)
    else:
        state = Statevector.from_instruction(qc)
        probs = state.probabilities_dict()

    labels = sorted(probs.keys())
    values = [probs[k] for k in labels]

    fig, ax = plt.subplots()
    ax.bar(labels, values)
    ax.set_ylim(0, 1)

    st.pyplot(fig)
    plt.close(fig)

    # -------------------------
    # METRICS
    # -------------------------
    st.subheader("📈 Circuit Metrics")
    st.write(get_metrics(qc))

    # -------------------------
    # CLASSICAL COMPARISON
    # -------------------------
    if compare_classical:
        st.subheader("🧮 Classical Solver")
        goal = max(probs, key=probs.get)
        path = solve_classically(n_q, goal)
        st.write(f"Most likely output: |{goal}⟩. A classical bit register needs "
                 f"{len(path) - 1} bit flip(s) from |{'0' * n_q}⟩ to reach it:")
        st.write(" → ".join("|" + s + "⟩" for s in path))