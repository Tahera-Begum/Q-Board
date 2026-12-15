# modules/game_levels.py

import streamlit as st
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
import numpy as np
import matplotlib.pyplot as plt


# ============== Utility: state fidelity ===================

def state_fidelity(user: Statevector, target: Statevector) -> float:
    """Compute |<target|user>|^2 (ignoring global phase)."""
    if len(user) != len(target):
        return 0.0
    overlap = np.vdot(target.data, user.data)
    return float(np.abs(overlap) ** 2)


# ============== Target circuit builders ===================

# --- Superposition & basic gates ---

def target_plus_state():
    qc = QuantumCircuit(1)
    qc.h(0)
    return qc

def target_minus_state():
    qc = QuantumCircuit(1)
    qc.x(0)
    qc.h(0)
    return qc

def target_plus_plus():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.h(1)
    return qc

def target_plus_zero():
    qc = QuantumCircuit(2)
    qc.h(0)
    return qc


# --- Bell / entanglement ---

def target_bell_phi_plus():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc

def target_bell_psi_plus():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.x(0)
    return qc

def target_bell_phi_minus():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.z(0)
    return qc


# --- Deutsch–Jozsa (2-qubit) ---

def target_dj_balanced():
    """Standard DJ balanced oracle: X on q1, H on both, CNOT, H on q0."""
    qc = QuantumCircuit(2)
    qc.x(1)
    qc.h([0, 1])
    qc.cx(0, 1)
    qc.h(0)
    return qc

def target_dj_constant_zero():
    """Constant-zero oracle (do nothing on ancilla)."""
    qc = QuantumCircuit(2)
    qc.x(1)
    qc.h([0, 1])
    # no oracle change
    qc.h(0)
    return qc

def target_dj_constant_one():
    """Constant-one oracle (X on ancilla before and after)."""
    qc = QuantumCircuit(2)
    qc.x(1)
    qc.h([0, 1])
    qc.x(1)
    qc.h(0)
    return qc


# --- Grover (2-qubit, marked |11>) ---

def target_grover_single_iteration():
    qc = QuantumCircuit(2)
    qc.h([0, 1])
    qc.cz(0, 1)
    qc.h([0, 1])
    qc.x([0, 1])
    qc.cz(0, 1)
    qc.x([0, 1])
    qc.h([0, 1])
    return qc

def target_grover_half_iteration():
    qc = QuantumCircuit(2)
    qc.h([0, 1])
    qc.cz(0, 1)
    qc.h([0, 1])
    return qc

def target_grover_with_x_11():
    qc = QuantumCircuit(2)
    qc.h([0, 1])
    qc.cz(0, 1)
    qc.h([0, 1])
    qc.x([0, 1])
    qc.cz(0, 1)
    return qc


# ============== Challenge definitions =====================

# Each algorithm (room) has a list of challenges.
# You can later extend each list to have up to 20 levels.

CHALLENGE_ROOMS = {
    "Superposition & basic gates": [
        {
            "id": 1,
            "title": "Level 1 – Create |+⟩ from |0⟩",
            "n_qubits": 1,
            "target_builder": target_plus_state,
            "goal": "Start from |0⟩ and build |+⟩ = (|0⟩ + |1⟩)/√2 on qubit 0.",
            "hint": "A single Hadamard on qubit 0 is enough.",
            "why": "H|0⟩ = (|0⟩ + |1⟩)/√2, which is the |+⟩ state.",
        },
        {
            "id": 2,
            "title": "Level 2 – Create |−⟩ from |0⟩",
            "n_qubits": 1,
            "target_builder": target_minus_state,
            "goal": "Start from |0⟩ and build |−⟩ = (|0⟩ − |1⟩)/√2 on qubit 0.",
            "hint": "First flip to |1⟩ with X, then apply H.",
            "why": "X|0⟩ = |1⟩ and H|1⟩ = (|0⟩ − |1⟩)/√2 = |−⟩.",
        },
        {
            "id": 3,
            "title": "Level 3 – Make |++⟩ from |00⟩",
            "n_qubits": 2,
            "target_builder": target_plus_plus,
            "goal": "Create |++⟩ = |+⟩⊗|+⟩ from |00⟩.",
            "hint": "Apply H on both qubits (q0 and q1).",
            "why": "H on each qubit independently creates |+⟩ on both: H⊗H |00⟩ = |++⟩.",
        },
        {
            "id": 4,
            "title": "Level 4 – Make |+0⟩",
            "n_qubits": 2,
            "target_builder": target_plus_zero,
            "goal": "Create |+0⟩ starting from |00⟩.",
            "hint": "Only apply H on q0; leave q1 unchanged.",
            "why": "H on q0 gives |+⟩ while q1 stays in |0⟩, giving |+0⟩.",
        },
    ],

    "Bell states & entanglement": [
        {
            "id": 1,
            "title": "Level 1 – Bell |Φ⁺⟩",
            "n_qubits": 2,
            "target_builder": target_bell_phi_plus,
            "goal": "Build Bell state |Φ⁺⟩ = (|00⟩ + |11⟩)/√2 from |00⟩.",
            "hint": "Apply H on q0, then CNOT with q0 as control and q1 as target.",
            "why": "H on q0 creates superposition; CNOT copies q0 into q1, entangling them.",
        },
        {
            "id": 2,
            "title": "Level 2 – Bell |Ψ⁺⟩",
            "n_qubits": 2,
            "target_builder": target_bell_psi_plus,
            "goal": "Build Bell state |Ψ⁺⟩ = (|01⟩ + |10⟩)/√2.",
            "hint": "First create |Φ⁺⟩ then flip q0 with X to swap the 00/11 pattern into 01/10.",
            "why": "X on q0 transforms |00⟩→|10⟩ and |11⟩→|01⟩, turning |Φ⁺⟩ into |Ψ⁺⟩.",
        },
        {
            "id": 3,
            "title": "Level 3 – Bell |Φ⁻⟩",
            "n_qubits": 2,
            "target_builder": target_bell_phi_minus,
            "goal": "Build Bell state |Φ⁻⟩ = (|00⟩ − |11⟩)/√2.",
            "hint": "Create |Φ⁺⟩ and then add a Z on q0.",
            "why": "Z adds a minus sign to the |11⟩ component only, turning |Φ⁺⟩ into |Φ⁻⟩.",
        },
    ],

    "Deutsch–Jozsa (2-qubit)": [
        {
            "id": 1,
            "title": "Level 1 – Balanced oracle",
            "n_qubits": 2,
            "target_builder": target_dj_balanced,
            "goal": "Build the 2-qubit Deutsch–Jozsa circuit with a balanced oracle.",
            "hint": "X on ancilla (q1), H on both, CNOT q0→q1, then H on q0.",
            "why": "This circuit makes the input qubit end in |1⟩, signaling a balanced function.",
        },
        {
            "id": 2,
            "title": "Level 2 – Constant-zero oracle",
            "n_qubits": 2,
            "target_builder": target_dj_constant_zero,
            "goal": "Build Deutsch–Jozsa with a constant-zero oracle (output always 0).",
            "hint": "Same as Level 1 but skip the CNOT oracle step.",
            "why": "If the oracle does nothing to the ancilla, it behaves like constant zero.",
        },
        {
            "id": 3,
            "title": "Level 3 – Constant-one oracle",
            "n_qubits": 2,
            "target_builder": target_dj_constant_one,
            "goal": "Build Deutsch–Jozsa with a constant-one oracle (output always 1).",
            "hint": "Add an X on ancilla inside the oracle region.",
            "why": "Flipping the ancilla independent of input simulates a constant-one output.",
        },
    ],

    "Grover search (2-qubit, |11⟩ marked)": [
        {
            "id": 1,
            "title": "Level 1 – One full Grover iteration",
            "n_qubits": 2,
            "target_builder": target_grover_single_iteration,
            "goal": "Build one full Grover iteration to amplify |11⟩.",
            "hint": "H on both, CZ oracle, then the H–X–CZ–X–H diffusion pattern on both.",
            "why": "Oracle + diffusion amplifies amplitude of |11⟩ while reducing others.",
        },
        {
            "id": 2,
            "title": "Level 2 – Half iteration",
            "n_qubits": 2,
            "target_builder": target_grover_half_iteration,
            "goal": "Build a Grover circuit that stops after oracle + H (no full diffusion).",
            "hint": "H on both, CZ oracle, then H on both again.",
            "why": "Stopping early creates a different probability pattern than the full iteration.",
        },
        {
            "id": 3,
            "title": "Level 3 – Grover variant",
            "n_qubits": 2,
            "target_builder": target_grover_with_x_11,
            "goal": "Build a Grover-like circuit with extra X gates before the second CZ.",
            "hint": "Start like a Grover step, but insert X gates before applying CZ the second time.",
            "why": "The extra Xs effectively change which state is marked before the second CZ.",
        },
    ],
}


ROOM_NAMES = list(CHALLENGE_ROOMS.keys())


# ============== Main UI: Game Mode (Maze) =================

def show_game_mode():
    # --- Styling for game page ---
    st.markdown(
        """
        <style>
        .game-title {
            font-size: 22px;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 4px;
        }
        .game-sub {
            font-size: 13px;
            color: #6b7280;
            margin-bottom: 12px;
        }
        .game-card {
            background: #ffffff;
            border-radius: 14px;
            padding: 12px 16px;
            border: 1px solid rgba(148,163,184,0.45);
            box-shadow: 0 10px 24px rgba(15,23,42,0.08);
        }
        .game-section-title {
            font-size: 15px;
            font-weight: 600;
            color: #111827;
            margin-bottom: 4px;
        }
        .game-note {
            font-size: 12px;
            color: #4b5563;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="game-title">Game Mode: Quantum Maze</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="game-sub">'
        'Each algorithm is a <b>room</b>. Inside each room, solve a sequence of challenges. '
        'Build the circuit with the gate buttons and see if you can match the target state.'
        '</div>',
        unsafe_allow_html=True,
    )

    # Global score / completion
    if "game_score" not in st.session_state:
        st.session_state.game_score = 0
    if "game_completed" not in st.session_state:
        st.session_state.game_completed = set()

    # --- Room (algorithm) selection ---
    room = st.selectbox("Choose a room (algorithm)", ROOM_NAMES)

    challenges = CHALLENGE_ROOMS[room]
    num_levels = len(challenges)

    # Track which room & level index we are in
    key_room = "game_current_room"
    key_idx = "game_current_index"

    if key_room not in st.session_state or st.session_state[key_room] != room:
        st.session_state[key_room] = room
        st.session_state[key_idx] = 0  # start at first challenge
        st.session_state.game_builder_qc = None
        st.session_state.game_last_feedback = ""

    idx = st.session_state[key_idx]
    current = challenges[idx]

    # Build / prepare target
    n_qubits = current["n_qubits"]
    target_qc = current["target_builder"]()
    target_state = Statevector.from_instruction(target_qc)

    # Create builder circuit if needed
    if st.session_state.get("game_builder_qc") is None or \
       st.session_state.get("game_builder_n") != n_qubits:
        st.session_state.game_builder_qc = QuantumCircuit(n_qubits)
        st.session_state.game_builder_n = n_qubits

    builder_qc: QuantumCircuit = st.session_state.game_builder_qc

    # =================== Layout ===================

    top_left, top_right = st.columns([1.2, 1.4])

    # -------- LEFT: Task & navigation ----------
    with top_left:
        st.markdown('<div class="game-card">', unsafe_allow_html=True)

        st.markdown(
            f'<div class="game-section-title">{current["title"]}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="game-note"><b>Goal:</b> {current["goal"]}</div>',
            unsafe_allow_html=True,
        )

        with st.expander("Need a hint?"):
            st.markdown(current["hint"])

        # Navigation inside room
        col_nav1, col_nav2, col_nav3 = st.columns([1, 1, 2])

        with col_nav1:
            if st.button("⬅ Back", disabled=(idx == 0)):
                if idx > 0:
                    st.session_state[key_idx] = idx - 1
                    st.session_state.game_builder_qc = None
                    st.session_state.game_last_feedback = ""
                st.rerun()

        with col_nav2:
            if st.button("Next ➜", disabled=(idx == num_levels - 1)):
                if idx < num_levels - 1:
                    st.session_state[key_idx] = idx + 1
                    st.session_state.game_builder_qc = None
                    st.session_state.game_last_feedback = ""
                st.rerun()

        st.markdown(
            f'<div class="game-note" style="margin-top:6px;">'
            f'Room progress: <b>{idx + 1} / {num_levels}</b> '
            f'· Total score: <b>{st.session_state.game_score} pts</b>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("</div>", unsafe_allow_html=True)

    # -------- RIGHT: Gate controls ----------
    with top_right:
        st.markdown('<div class="game-card">', unsafe_allow_html=True)
        st.markdown('<div class="game-section-title">Gate controls</div>', unsafe_allow_html=True)

        target_q = st.selectbox(
            f"Target qubit (0 to {n_qubits - 1})",
            list(range(n_qubits)),
            key=f"game_target_q_{room}_{idx}",
        )

        row1 = st.columns(4)
        row2 = st.columns(4)

        if row1[0].button("H", key=f"game_h_{room}_{idx}"):
            builder_qc.h(target_q)
        if row1[1].button("X", key=f"game_x_{room}_{idx}"):
            builder_qc.x(target_q)
        if row1[2].button("Y", key=f"game_y_{room}_{idx}"):
            builder_qc.y(target_q)
        if row1[3].button("Z", key=f"game_z_{room}_{idx}"):
            builder_qc.z(target_q)

        if row2[0].button("S", key=f"game_s_{room}_{idx}"):
            builder_qc.s(target_q)
        if row2[1].button("T", key=f"game_t_{room}_{idx}"):
            builder_qc.t(target_q)

        # Two-qubit CNOT if we have at least 2 qubits
        if n_qubits >= 2:
            st.markdown('<div class="game-note" style="margin-top:6px;">Two-qubit CNOT</div>',
                        unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            ctrl = c1.selectbox(
                "Control",
                list(range(n_qubits)),
                key=f"game_ctrl_{room}_{idx}",
            )
            tgt = c2.selectbox(
                "Target",
                list(range(n_qubits)),
                key=f"game_tgt_{room}_{idx}",
            )
            if st.button("Apply CNOT", key=f"game_cnot_{room}_{idx}"):
                if ctrl == tgt:
                    st.warning("Control and target must be different.")
                else:
                    builder_qc.cx(ctrl, tgt)

        # Undo last gate
        col_r1, col_r2 = st.columns(2)
        if col_r1.button("⟲ Undo last gate", key=f"game_undo_{room}_{idx}"):
            if len(builder_qc.data) > 0:
                trimmed = QuantumCircuit(n_qubits)
                for inst in builder_qc.data[:-1]:
                    trimmed.append(inst)
                st.session_state.game_builder_qc = trimmed
                builder_qc = trimmed
            else:
                st.info("No gates to undo.")

        if col_r2.button("Reset my circuit", key=f"game_reset_{room}_{idx}"):
            st.session_state.game_builder_qc = QuantumCircuit(n_qubits)
            builder_qc = st.session_state.game_builder_qc

        st.markdown("</div>", unsafe_allow_html=True)

    # -------- Bottom: circuits & feedback ----------
    st.markdown("")

    bottom_left, bottom_right = st.columns([1.15, 1.35])

    with bottom_left:
        st.markdown('<div class="game-card">', unsafe_allow_html=True)
        st.markdown('<div class="game-section-title">Your circuit</div>', unsafe_allow_html=True)
        st.code(str(builder_qc))

        try:
            user_state = Statevector.from_instruction(builder_qc)
            probs_user = user_state.probabilities_dict()

            st.markdown('<div class="game-section-title">Your state probabilities</div>',
                        unsafe_allow_html=True)

            labels = list(probs_user.keys())
            values = list(probs_user.values())

            fig, ax = plt.subplots(figsize=(3.4, 2.4))
            ax.bar(range(len(values)), values, color="#6366f1")
            ax.set_ylim(0.0, 1.0)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels)
            ax.set_xlabel("Basis state")
            ax.set_ylabel("Probability")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            # Check button
            if st.button("Check my answer", key=f"game_check_{room}_{idx}"):
                fid = state_fidelity(user_state, target_state)
                if fid > 0.999:
                    # Award score only once per unique challenge
                    completed_key = f"{room}::level{current['id']}"
                    if completed_key not in st.session_state.game_completed:
                        st.session_state.game_completed.add(completed_key)
                        st.session_state.game_score += 10
                    st.session_state.game_last_feedback = (
                        f"✅ Perfect! Fidelity ≈ {fid:.3f}. You matched the target state. "
                        f"You earned 10 points.\n\n<b>Why this is correct:</b> {current['why']}"
                    )
                else:
                    st.session_state.game_last_feedback = (
                        f"❌ Not quite. Fidelity is {fid:.3f}. "
                        "Try adjusting your gates or their order.\n\n"
                        "Hint again: " + current["hint"]
                    )
        except Exception as e:
            st.error(f"Could not simulate your circuit: {e}")

        # Feedback box
        fb = st.session_state.get("game_last_feedback", "")
        if fb:
            st.markdown("<hr/>", unsafe_allow_html=True)
            st.markdown(f'<div class="game-note">{fb}</div>', unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    with bottom_right:
        st.markdown('<div class="game-card">', unsafe_allow_html=True)
        st.markdown('<div class="game-section-title">Target state</div>', unsafe_allow_html=True)
        t_probs = target_state.probabilities_dict()
        st.markdown(" · ".join(f"|{k}⟩: {v:.2f}" for k, v in sorted(t_probs.items())))
        with st.expander("Show solution circuit"):
            st.code(str(target_qc))

        st.markdown('<div class="game-section-title">Target explanation</div>',
                    unsafe_allow_html=True)
        st.markdown(
            f'<div class="game-note">{current["why"]}</div>',
            unsafe_allow_html=True,
        )

        st.markdown("</div>", unsafe_allow_html=True)

    # Footer summary
    st.markdown("---")
    st.markdown(
        f"**Total score:** {st.session_state.game_score} points · "
        f"Challenges solved: {len(st.session_state.game_completed)}"
    )
