# modules/simulator.py
import streamlit as st
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.visualization import plot_bloch_multivector
import matplotlib.pyplot as plt


def _gate_story(gate_name: str, target: int) -> str:
    """Short step-by-step style explanation."""
    base = f"Step: You applied **{gate_name}** on qubit **q{target}**.\n\n"
    details = {
        "H": (
            "• Before H, the qubit is on the Z-axis (|0⟩ or |1⟩).\n"
            "• H rotates it to the X-axis and creates a **superposition**.\n"
            "• If you apply H twice, you come back to the original state."
        ),
        "X": (
            "• X is a **bit-flip** gate.\n"
            "• It swaps |0⟩ ↔ |1⟩ (like a NOT gate in classical logic).\n"
            "• On a superposition, it swaps the amplitudes of |0⟩ and |1⟩."
        ),
        "Y": (
            "• Y is a bit-flip **and** adds a phase i.\n"
            "• It rotates the Bloch vector around the Y-axis.\n"
            "• Useful when building more complex rotations."
        ),
        "Z": (
            "• Z leaves |0⟩ unchanged but multiplies |1⟩ by −1.\n"
            "• This is called a **phase flip**.\n"
            "• On |+⟩ it turns the state into |−⟩."
        ),
        "S": (
            "• S is a √Z gate: it adds a phase of π/2 to |1⟩.\n"
            "• Applying S twice is the same as Z."
        ),
        "T": (
            "• T is a 4th-root of Z: it adds a phase of π/4 to |1⟩.\n"
            "• Two T gates ≈ S, four T gates ≈ Z."
        ),
        "CNOT": (
            "• CNOT flips the **target** only when the **control** is |1⟩.\n"
            "• It is the basic 2-qubit entangling gate.\n"
            "• Many algorithms combine H + CNOT to create Bell pairs."
        ),
    }
    return base + details.get(gate_name, "This gate changes the phase or amplitude of the state.")


def show_simulator():
    # ---------------------------------------------------
    # INITIAL STATE
    # ---------------------------------------------------
    if "sim_qc" not in st.session_state:
        st.session_state.sim_qc = QuantumCircuit(1)
        st.session_state.sim_num_qubits = 1
        st.session_state.sim_last_gate = None
        st.session_state.sim_last_target = 0

    qc = st.session_state.sim_qc

    st.markdown('<div class="qp-card">', unsafe_allow_html=True)
    st.markdown(
        '<div class="qp-section-title">Quantum Simulator</div>'
        '<div class="qp-section-sub">'
        'Build small circuits (1–4 qubits), apply gates, and inspect the quantum state.'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    col_left, col_mid, col_right = st.columns([1.25, 1.1, 1.25])

    # ---------------------------------------------------
    # LEFT: CONTROLS
    # ---------------------------------------------------
    with col_left:
        st.markdown('<div class="qp-card">', unsafe_allow_html=True)
        st.markdown(
            '<div class="qp-section-title">Controls & Gates</div>'
            '<div class="qp-section-sub">Choose qubit count, target qubit, and apply gates.</div>',
            unsafe_allow_html=True,
        )

        num_qubits = st.selectbox(
            "Number of qubits",
            [1, 2, 3, 4],
            index=st.session_state.sim_num_qubits - 1,
            key="sim_num_select",
        )

        if num_qubits != st.session_state.sim_num_qubits:
            st.session_state.sim_qc = QuantumCircuit(num_qubits)
            st.session_state.sim_num_qubits = num_qubits
            st.session_state.sim_last_gate = None
            qc = st.session_state.sim_qc

        st.markdown('<div class="qp-label">Single-qubit target</div>', unsafe_allow_html=True)
        target = st.selectbox(
            "Target qubit",
            list(range(num_qubits)),
            key="sim_target",
            label_visibility="collapsed",
        )
        st.session_state.sim_last_target = target

        st.markdown('<div class="qp-label">Single-qubit gates</div>', unsafe_allow_html=True)
        r1 = st.columns(3)
        r2 = st.columns(3)

        if r1[0].button("H"):
            qc.h(target)
            st.session_state.sim_last_gate = "H"
        if r1[1].button("X"):
            qc.x(target)
            st.session_state.sim_last_gate = "X"
        if r1[2].button("Y"):
            qc.y(target)
            st.session_state.sim_last_gate = "Y"

        if r2[0].button("Z"):
            qc.z(target)
            st.session_state.sim_last_gate = "Z"
        if r2[1].button("S"):
            qc.s(target)
            st.session_state.sim_last_gate = "S"
        if r2[2].button("T"):
            qc.t(target)
            st.session_state.sim_last_gate = "T"

        if num_qubits >= 2:
            st.markdown('<div class="qp-label" style="margin-top:8px;">Two-qubit CNOT</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            ctrl = c1.selectbox("Control", list(range(num_qubits)), key="sim_ctrl")
            tgt2 = c2.selectbox("Target", list(range(num_qubits)), key="sim_tgt2")
            if st.button("Apply CNOT"):
                if ctrl == tgt2:
                    st.warning("Control and target must be different.")
                else:
                    qc.cx(ctrl, tgt2)
                    st.session_state.sim_last_gate = "CNOT"
                    st.session_state.sim_last_target = tgt2

        st.markdown("---")
        if st.button("Reset circuit"):
            st.session_state.sim_qc = QuantumCircuit(num_qubits)
            st.session_state.sim_last_gate = None
            qc = st.session_state.sim_qc

        st.markdown("</div>", unsafe_allow_html=True)

    # ---------------------------------------------------
    # MIDDLE: CIRCUIT & STEP EXPLANATION
    # ---------------------------------------------------
    with col_mid:
        st.markdown('<div class="qp-card">', unsafe_allow_html=True)
        st.markdown(
            '<div class="qp-section-title">Current Circuit</div>'
            '<div class="qp-section-sub">Text diagram of the circuit you have built.</div>',
            unsafe_allow_html=True,
        )
        st.code(str(qc))

        st.markdown(
            '<div class="qp-section-title" style="margin-top:10px;">Step-by-step explanation</div>',
            unsafe_allow_html=True,
        )

        last_gate = st.session_state.get("sim_last_gate", None)
        last_target = st.session_state.get("sim_last_target", 0)
        if last_gate is None:
            st.markdown(
                "<div class='qp-hint'>Apply a gate on the left to see a small explanation here.</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(_gate_story(last_gate, last_target))

        st.markdown("</div>", unsafe_allow_html=True)

    # ---------------------------------------------------
    # RIGHT: STATE VIEW
    # ---------------------------------------------------
    with col_right:
        st.markdown('<div class="qp-card">', unsafe_allow_html=True)
        st.markdown(
            '<div class="qp-section-title">State View</div>'
            '<div class="qp-section-sub">Bloch sphere for 1-qubit states and measurement probabilities.</div>',
            unsafe_allow_html=True,
        )

        state = Statevector.from_instruction(qc)
        tab1, tab2 = st.tabs(["Bloch sphere", "Probabilities"])

        with tab1:
            if num_qubits == 1:
                st.markdown('<div class="qp-hint">Single-qubit Bloch sphere of the current state.</div>',
                            unsafe_allow_html=True)
                fig = plot_bloch_multivector(state)
                fig.set_size_inches(2.8, 2.8)
                fig.tight_layout(pad=0.1)
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.markdown(
                    "<div class='qp-hint'>Bloch sphere is only defined for a single qubit. "
                    "Reduce to 1 qubit or use the Probabilities tab.</div>",
                    unsafe_allow_html=True,
                )

        with tab2:
            probs = state.probabilities_dict()
            labels = list(probs.keys())
            values = list(probs.values())

            fig2, ax = plt.subplots(figsize=(3.2, 2.4))
            ax.bar(range(len(values)), values, color="#6366f1")
            ax.set_ylim(0.0, 1.0)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels)
            ax.set_ylabel("Probability")
            ax.set_xlabel("Basis state")
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

        st.markdown("</div>", unsafe_allow_html=True)
