# modules/algorithms.py

import streamlit as st
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
import matplotlib.pyplot as plt


def show_algorithms():
    # Simple placeholder page – we can make it fancier later
    st.markdown('<div class="qp-card">', unsafe_allow_html=True)
    st.markdown(
        '<div class="qp-section-title">Algorithm Lab</div>'
        '<div class="qp-section-sub">'
        'Inspect textbook circuits (Deutsch–Jozsa, Grover, teleportation) with fixed examples.'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    algo = st.selectbox(
        "Choose an algorithm",
        ["Deutsch–Jozsa (2-qubit)", "Grover (2-qubit)", "Teleportation (3-qubit)"],
    )

    if algo.startswith("Deutsch"):
        qc = QuantumCircuit(2)
        qc.x(1)
        qc.h([0, 1])
        qc.cx(0, 1)
        qc.h(0)
        description = "Deutsch–Jozsa circuit with a balanced oracle implemented as CNOT."
    elif algo.startswith("Grover"):
        qc = QuantumCircuit(2)
        qc.h([0, 1])
        qc.z([0, 1])
        qc.h([0, 1])
        description = "One Grover diffusion step on 2 qubits (up to global phase)."
    else:
        qc = QuantumCircuit(3)
        qc.h(1)
        qc.cx(1, 2)
        qc.cx(0, 1)
        qc.h(0)
        description = "Core teleportation circuit (without classical correction bits)."

    state = Statevector.from_instruction(qc)
    probs = state.probabilities_dict()
    labels = list(probs.keys())
    values = list(probs.values())

    col1, col2 = st.columns([1.1, 1.3])
    with col1:
        st.markdown('<div class="qp-card">', unsafe_allow_html=True)
        st.markdown("#### Circuit", unsafe_allow_html=True)
        st.code(str(qc))
        st.markdown("#### Description")
        st.markdown(description)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="qp-card">', unsafe_allow_html=True)
        st.markdown("#### Measurement probabilities")
        fig, ax = plt.subplots(figsize=(3.6, 2.6))
        ax.bar(range(len(values)), values, color="#6366f1")
        ax.set_ylim(0.0, 1.0)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_ylabel("Probability")
        ax.set_xlabel("Basis state")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)
