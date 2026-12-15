import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, DensityMatrix
from qiskit.visualization import plot_bloch_multivector, plot_state_qsphere
from qiskit.circuit.library import MCMTGate, ZGate
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, thermal_relaxation_error
from qiskit.compiler import transpile
import os
import random

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    layout="wide",
    page_title="PNW Quantum Computing",
    page_icon="🦁",
    initial_sidebar_state="expanded",
    menu_items={}
)

# --- 2. CSS STYLING ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Tinos:ital,wght@0,400;0,700;1,400&display=swap');

    :root {
        --gold-main: #C5A059;
        --gold-dark: #B08D55;
        --gold-gradient: linear-gradient(135deg, #C5A059 0%, #E6C77C 100%);
        --oxford-blue: #002147;
        --cream-bg: #FDFBF7;
        --text-dark: #1F1F1F;
    }

    html, body, [class*="css"] {
        font-family: 'Times New Roman', 'Tinos', Times, serif;
        color: var(--text-dark);
        background-color: var(--cream-bg);
    }

    .block-container {
        padding-top: 3rem !important;
        padding-bottom: 2rem !important;
        max-width: 95% !important;
    }

    /* --- SIDEBAR --- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #FFFFFF 0%, #F9F7F1 100%);
        border-right: 3px solid var(--gold-main);
        box-shadow: 2px 0 15px rgba(197, 160, 89, 0.15);
    }
    .sidebar-header {
        text-align: center;
        padding-bottom: 20px;
        border-bottom: 1px solid #E0E0E0;
        margin-bottom: 20px;
    }
    .sidebar-title {
        font-family: 'Times New Roman', 'Tinos', Times, serif;
        color: var(--gold-main);
        font-size: 28px;
        font-weight: 900;
        margin-top: 5px;
    }

    /* --- STATUS BOX --- */
    .status-box {
        background-color: #000;
        color: #fff;
        padding: 10px;
        border-radius: 6px;
        font-size: 12px;
        margin-top: 20px;
        border-left: 3px solid var(--gold-main);
    }

    /* --- TOP BANNER --- */
    .pnw-banner {
        background: linear-gradient(to right, #000000 0%, #1a1a1a 100%);
        padding: 20px 30px;
        border-bottom: 5px solid var(--gold-main);
        border-radius: 8px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.2);
        margin-bottom: 25px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .pnw-title {
        color: #FFFFFF;
        font-family: 'Times New Roman', 'Tinos', Times, serif;
        font-size: 26px;
        font-weight: 700;
        letter-spacing: 0.5px;
    }
    .pnw-badge {
        background-color: var(--gold-main);
        color: #000;
        padding: 5px 12px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* --- CARDS --- */
    .card-header {
        background: var(--gold-gradient);
        color: #1a1a1a;
        padding: 10px 15px;
        border-radius: 10px 10px 0 0;
        font-family: 'Times New Roman', 'Tinos', Times, serif;
        font-weight: 700;
        font-size: 15px;
        margin-top: 15px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    div[data-testid="stVerticalBlockBorderWrapper"] > div > div {
        border: 2px solid var(--gold-main) !important;
        border-top: none !important;
        border-radius: 0 0 10px 10px !important;
        background-color: #FFFFFF;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05) !important;
    }

    /* --- BUTTONS --- */
    .stButton button[kind="primary"] {
        background-color: var(--oxford-blue) !important;
        color: #FFFFFF !important;
        border: 1px solid var(--oxford-blue) !important;
    }
    .stButton button[kind="secondary"] {
        background: var(--gold-gradient) !important;
        color: #1a1a1a !important;
        border: none !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.15) !important;
    }

    /* --- SUCCESS --- */
    .success-box {
        background: linear-gradient(135deg, #002147 0%, #004280 100%);
        border-left: 5px solid var(--gold-main);
        color: #fff;
        padding: 15px;
        border-radius: 8px;
        text-align: center;
        margin-top: 10px;
    }

    /* --- LEARN MODULE EXTRAS --- */
    .learn-concept-box {
        background: linear-gradient(135deg, #002147 0%, #003366 100%);
        border-left: 5px solid var(--gold-main);
        color: #fff;
        padding: 15px 18px;
        border-radius: 8px;
        margin: 10px 0;
        font-size: 14px;
        line-height: 1.7;
    }
    .learn-concept-box b { color: #E6C77C; }

    .matrix-box {
        background: #0d0d0d;
        color: #C5A059;
        font-family: 'Courier New', monospace;
        font-size: 13px;
        padding: 12px 16px;
        border-radius: 6px;
        border: 1px solid #C5A059;
        margin: 8px 0;
        white-space: pre;
        line-height: 1.5;
    }

    .noise-ideal { color: #4CAF50; font-weight: bold; }
    .noise-noisy { color: #FF6B6B; font-weight: bold; }

    section[data-testid="stSidebar"] * {
        font-family: 'Times New Roman', Times, serif !important;
    }

    p, div, span, li, label, .stMarkdown, .stAlert {
        font-family: 'Times New Roman', Times, serif !important;
    }
    .learn-concept-box {
        font-family: 'Times New Roman', Times, serif !important;
    }
    div[data-testid="stAlert"] *,
    div[data-testid="stMetric"] *,
    div[data-testid="stWidgetLabel"] * {
        font-family: 'Times New Roman', Times, serif !important;
    }

    /* Keep sidebar visible */
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 0rem !important;
    }
</style>
""", unsafe_allow_html=True)

# --- 3. SESSION STATE ---
if 'game_level' not in st.session_state: st.session_state.game_level = 1
if 'game_question' not in st.session_state: st.session_state.game_question = 1
if 'xp' not in st.session_state: st.session_state.xp = 0
if 'game_ops' not in st.session_state: st.session_state.game_ops = []
if 'composer_ops' not in st.session_state: st.session_state.composer_ops = []
if 'show_hint' not in st.session_state: st.session_state.show_hint = False
if 'game_flash' not in st.session_state: st.session_state.game_flash = None
if 'composer_ry_angle' not in st.session_state: st.session_state.composer_ry_angle = 1.5708
if 'composer_rx_angle' not in st.session_state: st.session_state.composer_rx_angle = 1.5708
if 'composer_rz_angle' not in st.session_state: st.session_state.composer_rz_angle = 1.5708

# --- 4. PUZZLE GENERATOR ---
def ket_label(qc):
    """Readable Dirac form of a circuit's output, e.g. (|00⟩ + |11⟩)/√2."""
    sv = Statevector.from_instruction(qc)
    terms = [(format(i, f'0{qc.num_qubits}b'), a) for i, a in enumerate(sv.data) if abs(a) > 1e-9]
    if len(terms) == 1:
        return f"|{terms[0][0]}⟩"
    ref = terms[0][1] / abs(terms[0][1])
    parts = []
    for k, (b, a) in enumerate(terms):
        sign = "-" if (a / ref).real < 0 else "+"
        parts.append((f"{sign} " if (k or sign == "-") else "") + f"|{b}⟩")
    n = len(terms)
    norm = "√2" if n == 2 else ("2" if n == 4 else f"√{n}")
    return f"({' '.join(parts)})/{norm}"


def get_puzzle(level, q_num):
    rng = random.Random(level * 100 + q_num)
    init_qc = QuantumCircuit(1)
    target_qc = QuantumCircuit(1)
    desc = "Match the target state."
    hint = "Use the Bloch sphere visualization."
    n_q = 1

    if level == 1:
        n_q = 1
        end_state = rng.choice(['1', '+', '-'])
        if end_state == '1':
            target_qc.x(0)
        elif end_state == '+':
            target_qc.h(0)
        elif end_state == '-':
            target_qc.x(0)
            target_qc.h(0)
        desc = f"Transform |0⟩ to |{end_state}⟩"
        hint = f"Which gate creates |{end_state}⟩ from zero?"

    elif level == 2:
        n_q = 2
        init_qc = QuantumCircuit(2)
        target_qc = QuantumCircuit(2)
        s1, s2 = '0', '0'
        while s1 == '0' and s2 == '0':  # never ask for the starting state
            s1 = rng.choice(['0', '1', '+'])
            s2 = rng.choice(['0', '1', '+'])
        if s1 == '1': target_qc.x(0)
        if s1 == '+': target_qc.h(0)
        if s2 == '1': target_qc.x(1)
        if s2 == '+': target_qc.h(1)
        desc = f"Create state |{s2}{s1}⟩"
        hint = "Apply gates to each qubit independently."

    elif level == 3:
        n_q = 2
        init_qc = QuantumCircuit(2)
        target_qc = QuantumCircuit(2)
        bell = rng.choice(['Φ+', 'Φ-', 'Ψ+', 'Ψ-'])
        target_qc.h(0)
        if bell in ('Φ-', 'Ψ-'):
            target_qc.z(0)
        if bell in ('Ψ+', 'Ψ-'):
            target_qc.x(1)
        target_qc.cx(0, 1)
        desc = f"Create Bell State |{bell}⟩ = {ket_label(target_qc)}"
        hints = {
            'Φ+': "H on q0, then CNOT (control q0 → target q1).",
            'Φ-': "H on q0, Z on q0, then CNOT q0 → q1.",
            'Ψ+': "H on q0, X on q1, then CNOT q0 → q1.",
            'Ψ-': "H on q0, Z on q0, X on q1, then CNOT q0 → q1.",
        }
        hint = hints[bell]

    else:
        n_q = min(level, 3)
        init_qc = QuantumCircuit(n_q)
        while True:
            target_qc = QuantumCircuit(n_q)
            for i in range(n_q):
                if rng.random() > 0.5:
                    target_qc.h(i)
                if level >= 7 and rng.random() > 0.6:
                    target_qc.x(i)
            if n_q > 1 and rng.random() > 0.5:
                target_qc.cx(0, 1)
            if level >= 6 and n_q > 2 and rng.random() > 0.5:
                target_qc.cx(1, 2)
            if not Statevector.from_instruction(target_qc).equiv(Statevector.from_instruction(init_qc)):
                break  # never ask for the starting state
        desc = f"Create {ket_label(target_qc)}"
        hint = "Compare your probabilities and Q-sphere with the target panel. H makes superposition, X flips, CX entangles."

    return init_qc, target_qc, desc, hint, n_q

# --- 5. VISUALIZER ---
def render_visuals(qc):
    try:
        state = Statevector.from_instruction(qc)
    except Exception:
        return

    plt.rcParams.update({
        'font.size': 10,
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'figure.dpi': 300,
        'axes.spines.top': False,
        'axes.spines.right': False
    })

    st.markdown('<div class="card-header">⚡ Circuit Diagram</div>', unsafe_allow_html=True)
    with st.container(border=True):
        try:
            fig = qc.draw(output='mpl', style='iqp', scale=0.7)
            st.pyplot(fig, width="content")
            plt.close(fig)
        except Exception:
            st.code(qc.draw(output='text'))

    st.write("")

    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.markdown('<div class="card-header">⚛️ Bloch / Q-Sphere</div>', unsafe_allow_html=True)
        with st.container(border=True):
            try:
                if qc.num_qubits == 1:
                    fig = plot_bloch_multivector(state)
                    fig.set_size_inches(4, 4)
                else:
                    fig = plot_state_qsphere(state, figsize=(4, 4))
                try:
                    fig.tight_layout(pad=1.0)
                except Exception:
                    pass
                
                st.pyplot(fig, width="content")
                plt.close(fig)
            except Exception as e:
                st.warning(f"Visualization could not be rendered: {e}")

    with c2:
        st.markdown('<div class="card-header">📊 Probabilities</div>', unsafe_allow_html=True)
        with st.container(border=True):
            probs = state.probabilities_dict()
            keys = sorted(probs.keys())
            values = [probs[k] for k in keys]
            fig, ax = plt.subplots(figsize=(5, 3.5))
            bars = ax.bar(keys, values, color="#C5A059", width=0.5, edgecolor='#94712b', linewidth=1.5)
            ax.set_ylim(0, 1.15)
            ax.grid(axis='y', linestyle='--', alpha=0.3)
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.,
                    h + 0.02,
                    f'{h:.2f}',
                    ha='center',
                    va='bottom',
                    fontsize=9,
                    fontweight='bold',
                    color='#444'
                )
            st.pyplot(fig, width="stretch")
            plt.close(fig)

# --- 6. CIRCUIT BUILDER ---
def build_circuit(n, ops):
    qc = QuantumCircuit(n)
    for op in ops:
        g, t = op['gate'], op['target']
        c = op.get('control')
        angle = op.get('angle', np.pi / 2)
        if t >= n:
            continue
        if c is not None and c >= n:
            continue
        if g == 'CX' and c == t:
            continue

        if g == 'H':
            qc.h(t)
        elif g == 'X':
            qc.x(t)
        elif g == 'Y':
            qc.y(t)
        elif g == 'Z':
            qc.z(t)
        elif g == 'S':
            qc.s(t)
        elif g == 'T':
            qc.t(t)
        elif g == 'RX':
            qc.rx(angle, t)
        elif g == 'RY':
            qc.ry(angle, t)
        elif g == 'RZ':
            qc.rz(angle, t)
        elif g == 'CX':
            qc.cx(c, t)
        elif g == 'CCX':
            c2 = op.get('control2', 0)
            if c2 < n and c2 != t and c2 != c:
                qc.ccx(c, c2, t)
    return qc


# SIDEBAR

with st.sidebar:
    with st.container():
        st.markdown("<div style='margin-top: -20px;'></div>", unsafe_allow_html=True)

        logo_found = False
        possible_files = ["pnw.jpg", "pnw.png", "pnw.jpeg", "PNW.jpg", "logo.jpg"]
        for f in possible_files:
            if os.path.exists(f):
                col_l, col_m, col_r = st.columns([1, 2, 1])
                with col_m:
                    st.image(f, width=120)
                logo_found = True
                break
        if not logo_found:
            col_l, col_m, col_r = st.columns([1, 2, 1])
            with col_m:
                st.image("https://www.pnw.edu/wp-content/uploads/2020/10/pnw-logo-gold-black.png", width=110)

        st.markdown("""
            <div class="sidebar-header" style="padding-bottom: 10px; margin-bottom: 10px; margin-top: 6px;">
                <div class="sidebar-title" style="font-size: 26px;">Q-Board</div>
                <div style="font-size: 16px; color: #666; font-style: italic;">Interactive Simulation</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("**Select Module:**")
    mode = st.radio("Navigation", ["Puzzle Game", "Algorithm", "Q-Composer", "Learn", "Noise Lab"], label_visibility="collapsed")

    st.markdown("---")

    if mode == "Puzzle Game":
        st.markdown("**🎓 Session Progress**")
        c1, c2 = st.columns(2)
        c1.metric("Level", f"{st.session_state.game_level}")
        c2.metric("Points Earned", st.session_state.xp)
        if st.session_state.game_level <= 10:
            st.caption(f"Question {st.session_state.game_question} / 10")
            st.progress(st.session_state.game_question / 10)

    st.markdown("""
        <div class="status-box">
            <div>🟢 <b>System Status:</b> Online</div>
            <div>🦁 <b>User:</b> Tahera</div>
            <div style="margin-top:5px; opacity:0.7; font-size:11px;">PNW Master's Project · v2.0</div>
        </div>
    """, unsafe_allow_html=True)

# --- TOP BANNER ---
st.markdown("""
<div class="pnw-banner">
    <div>
        <div class="pnw-title">PNW Quantum Computing</div>
        <div style="color: #ccc; font-size: 14px; font-weight: 300;">Master's Project</div>
    </div>
    <div class="pnw-badge">Q-Board v2</div>
</div>
""", unsafe_allow_html=True)

col_ctrl, col_vis = st.columns([1, 1.8], gap="large")

# ======================================================
# MODE: PUZZLE GAME
# ======================================================
if mode == "Puzzle Game":
    if st.session_state.game_level <= 10:
        init_qc, target_qc, desc, hint_text, n_q = get_puzzle(
            st.session_state.game_level, st.session_state.game_question
        )
        target_state = Statevector.from_instruction(target_qc)

        with col_ctrl:
            # Message from the previous question survives the rerun
            if st.session_state.game_flash:
                st.markdown(f"""
                <div class="success-box">
                    <h3 style='margin:0; color:#F0E68C;'>SUCCESS!</h3>
                    <p style='margin:0;'>{st.session_state.game_flash}</p>
                </div>""", unsafe_allow_html=True)
                st.session_state.game_flash = None
            st.markdown(f'<div class="card-header">🎯 Level {st.session_state.game_level} Objective</div>', unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown(f"<h4 style='margin:0; color:#444; font-size:16px;'>{desc}</h4>", unsafe_allow_html=True)

            st.write("")
            st.markdown('<div class="card-header">🕹️ Operations Control</div>', unsafe_allow_html=True)
            with st.container(border=True):
                gate = st.selectbox("Gate", ["H", "X", "Z", "CX"], label_visibility="collapsed")
                c1, c2 = st.columns(2)
                with c1:
                    t_q = st.selectbox("Target", range(n_q))
                def_c = 1 if (n_q > 1 and t_q == 0) else 0
                with c2:
                    c_q = st.selectbox("Control", range(n_q), index=def_c, disabled=(gate != "CX"))

                if st.button("➕ Add Gate", type="secondary", use_container_width=True):
                    if gate == "CX" and c_q == t_q:
                        st.warning("CX needs different control and target qubits.")
                    else:
                        op = {'gate': gate, 'target': t_q}
                        if gate == "CX":
                            op['control'] = c_q
                        st.session_state.game_ops.append(op)

            st.write("")
            c_undo, c_verify = st.columns([1, 1.2])
            with c_undo:
                if st.button("↩ Undo", type="secondary", use_container_width=True):
                    if st.session_state.game_ops:
                        st.session_state.game_ops.pop()

            with c_verify:
                if st.button("✔ VERIFY", type="primary", use_container_width=True):
                    user_qc = build_circuit(n_q, st.session_state.game_ops)
                    full_qc = init_qc.compose(user_qc)
                    check_state = Statevector.from_instruction(full_qc)
                    if check_state.equiv(target_state):
                        st.balloons()
                        st.session_state.game_flash = (
                            f"Level {st.session_state.game_level}, question "
                            f"{st.session_state.game_question} solved. Target matched: +100 XP"
                        )
                        st.session_state.xp += 100
                        st.session_state.game_ops = []
                        if st.session_state.game_question < 10:
                            st.session_state.game_question += 1
                            st.rerun()
                        else:
                            st.session_state.game_question = 1
                            st.session_state.game_level += 1
                            st.rerun()
                    else:
                        st.error("State mismatch. Check visuals.")

            if st.button("💡 Hint", type="secondary"):
                st.info(hint_text)

        with col_vis:
            # Target the player must match
            st.markdown('<div class="card-header">🎯 Target State</div>', unsafe_allow_html=True)
            with st.container(border=True):
                t_probs = target_state.probabilities_dict()
                t_keys = sorted(t_probs.keys())
                tc1, tc2 = st.columns([1, 1.2])
                with tc1:
                    try:
                        if n_q == 1:
                            fig_t = plot_bloch_multivector(target_state)
                            fig_t.set_size_inches(3, 3)
                        else:
                            fig_t = plot_state_qsphere(target_state, figsize=(3, 3))
                        st.pyplot(fig_t, width="content")
                        plt.close(fig_t)
                    except Exception:
                        st.caption("Target sphere could not be drawn.")
                with tc2:
                    fig_t, ax_t = plt.subplots(figsize=(4, 2.6))
                    ax_t.bar(t_keys, [t_probs[k] for k in t_keys], color="#4C6EF5", width=0.5)
                    ax_t.set_ylim(0, 1.15)
                    ax_t.set_ylabel("Probability")
                    ax_t.set_title("Target probabilities")
                    ax_t.grid(axis='y', linestyle='--', alpha=0.3)
                    st.pyplot(fig_t, width="stretch")
                    plt.close(fig_t)
                st.caption("Match both the probabilities and the phase colours on the sphere.")

            st.write("")
            st.markdown('<div class="card-header">🧪 Your State</div>', unsafe_allow_html=True)
            user_qc = build_circuit(n_q, st.session_state.game_ops)
            vis_qc = init_qc.compose(user_qc)
            render_visuals(vis_qc)

    else:
        st.success(f"🏆 All Levels Completed! Total: {st.session_state.xp} XP")
        if st.button("Restart"):
            st.session_state.game_level = 1
            st.session_state.game_question = 1
            st.session_state.game_ops = []
            st.session_state.xp = 0
            st.session_state.game_flash = None
            st.rerun()

# ======================================================
# MODE: ALGORITHM
# ======================================================
elif mode == "Algorithm":
    with col_ctrl:
        st.markdown('<div class="card-header">⚙️ Configuration</div>', unsafe_allow_html=True)
        with st.container(border=True):
            algo = st.selectbox(
                "Select Algorithm",
                ["Grover's Search", "Teleportation", "Deutsch–Jozsa", "Bernstein–Vazirani"]
            )
            qc = None

            # ---- GROVER ----
            if algo == "Grover's Search":
                st.info("Standard Grover Implementation")

                n_g = st.slider("Qubits", 2, 4, 3)
                target = st.number_input("Target state (decimal)", 0, (2 ** n_g) - 1, (2 ** n_g) - 1)

                use_noise = st.checkbox("Enable Noise Simulation")
                noise_level_1q = 0.0
                noise_level_2q = 0.0
                shots = 1000

                if use_noise:
                    shots = st.slider("Measurement shots", 100, 4000, 1000, step=100)
                    noise_level_1q = st.slider("Single-qubit depolarizing noise (%)", 0.0, 15.0, 2.0, step=0.5)
                    noise_level_2q = st.slider("Two-qubit depolarizing noise (%)", 0.0, 25.0, 5.0, step=0.5)

                qc = QuantumCircuit(n_g)
                qc.h(range(n_g))

                t_str = format(int(target), f'0{n_g}b')
                n_iter = max(1, int(np.floor(np.pi / 4 * np.sqrt(2 ** n_g))))
                st.caption(f"Grover iterations: {n_iter} (optimal ≈ π/4·√{2 ** n_g})")

                for _ in range(n_iter):
                    # Oracle
                    for i, ch in enumerate(reversed(t_str)):
                        if ch == '0':
                            qc.x(i)

                    if n_g == 2:
                        qc.cz(0, 1)
                    elif n_g == 3:
                        qc.h(2)
                        qc.ccx(0, 1, 2)
                        qc.h(2)
                    else:
                        qc.compose(MCMTGate(ZGate(), n_g - 1, 1), inplace=True)

                    for i, ch in enumerate(reversed(t_str)):
                        if ch == '0':
                            qc.x(i)

                    # Diffusion
                    qc.h(range(n_g))
                    qc.x(range(n_g))

                    if n_g == 2:
                        qc.cz(0, 1)
                    elif n_g == 3:
                        qc.h(2)
                        qc.ccx(0, 1, 2)
                        qc.h(2)
                    else:
                        qc.compose(MCMTGate(ZGate(), n_g - 1, 1), inplace=True)

                    qc.x(range(n_g))
                    qc.h(range(n_g))

            # ---- TELEPORTATION ----
            elif algo == "Teleportation":
                qc = QuantumCircuit(3, 1)
                qc.ry(1.57, 0)
                qc.barrier()
                qc.h(1)
                qc.cx(1, 2)
                qc.cx(0, 1)
                qc.h(0)
                qc.barrier()
                qc.cx(1, 2)
                qc.cz(0, 2)

            # ---- DEUTSCH-JOZSA ----
            elif algo == "Deutsch–Jozsa":
                oracle_type = st.radio("Oracle Type", ["Constant (always 0)", "Constant (always 1)", "Balanced"], horizontal=True)
                n_dj = st.slider("Input qubits", 1, 4, 2)

                qc = QuantumCircuit(n_dj + 1)
                qc.x(n_dj)
                qc.barrier()
                qc.h(range(n_dj + 1))
                qc.barrier()

                if oracle_type == "Constant (always 1)":
                    qc.x(n_dj)
                elif oracle_type == "Balanced":
                    for i in range(n_dj):
                        qc.cx(i, n_dj)

                qc.barrier()
                qc.h(range(n_dj))

                st.markdown(
                    '<div class="learn-concept-box">'
                    '<b>Deutsch–Jozsa:</b> Determines if a hidden function is '
                    '<b>constant</b> (always same output) or <b>balanced</b> '
                    '(half 0, half 1) in ONE quantum query vs. 2ⁿ⁻¹+1 classical queries.<br><br>'
                    '📏 <b>Result rule:</b> If all input qubits measure |0⟩ → <b>Constant</b>. '
                    'If any input qubit is |1⟩ → <b>Balanced</b>.</div>',
                    unsafe_allow_html=True
                )

            # ---- BERNSTEIN-VAZIRANI ----
            elif algo == "Bernstein–Vazirani":
                n_bv = st.slider("Number of input qubits", 2, 5, 3)
                max_secret = 2 ** n_bv - 1
                secret_int = st.number_input("Secret string s (decimal)", 0, max_secret, max_secret // 2 + 1)
                secret_str = format(int(secret_int), f'0{n_bv}b')
                st.caption(f"Binary: **{secret_str}**  ← this is what the algorithm will recover")

                qc = QuantumCircuit(n_bv + 1)
                qc.x(n_bv)
                qc.barrier()
                qc.h(range(n_bv + 1))
                qc.barrier()

                for i, bit in enumerate(reversed(secret_str)):
                    if bit == '1':
                        qc.cx(i, n_bv)

                qc.barrier()
                qc.h(range(n_bv))

                st.markdown(
                    f'<div class="learn-concept-box">'
                    f'<b>Bernstein-Vazirani:</b> Recovers a hidden secret string <b>s = {secret_str}</b> '
                    f'in a single quantum query. A classical computer needs <b>n = {n_bv} queries</b> '
                    f'(one per bit). Quantum does it in <b>1 query</b>.<br><br>'
                    f'📏 <b>Result rule:</b> Measure the input qubits - the result IS the secret string s.</div>',
                    unsafe_allow_html=True
                )

    with col_vis:
        if qc:
            render_visuals(qc)

            if algo == "Grover's Search":
                st.markdown('<div class="card-header">📊 Grover Result Analysis</div>', unsafe_allow_html=True)
                with st.container(border=True):
                    ideal_state = Statevector.from_instruction(qc)
                    ideal_probs = ideal_state.probabilities_dict()

                    target_bin = format(int(target), f'0{n_g}b')
                    ideal_target_prob = ideal_probs.get(target_bin, 0.0)

                    if use_noise:
                        qc_meas = qc.copy()
                        qc_meas.measure_all()

                        noise_model = NoiseModel()

                        if noise_level_1q > 0:
                            err_1q = depolarizing_error(noise_level_1q / 100, 1)
                            noise_model.add_all_qubit_quantum_error(err_1q, ['h', 'x', 'y', 'z', 's', 't'])

                        if noise_level_2q > 0:
                            err_2q = depolarizing_error(noise_level_2q / 100, 2)
                            noise_model.add_all_qubit_quantum_error(err_2q, ['cx', 'cz'])

                        noisy_sim = AerSimulator(noise_model=noise_model)
                        noisy_job = noisy_sim.run(transpile(qc_meas, noisy_sim), shots=shots)
                        noisy_counts = noisy_job.result().get_counts()

                        all_keys = sorted(set(list(ideal_probs.keys()) + list(noisy_counts.keys())))
                        ideal_vals = [ideal_probs.get(k, 0.0) for k in all_keys]
                        noisy_vals = [noisy_counts.get(k, 0) / shots for k in all_keys]

                        c_ideal, c_noisy = st.columns(2)

                        with c_ideal:
                            st.markdown("**Ideal Grover**")
                            fig_i, ax_i = plt.subplots(figsize=(4.5, 3))
                            x = np.arange(len(all_keys))
                            ax_i.bar(x, ideal_vals)
                            ax_i.set_xticks(x)
                            ax_i.set_xticklabels(all_keys)
                            ax_i.set_ylim(0, 1.15)
                            ax_i.set_ylabel("Probability")
                            ax_i.set_title("Ideal")
                            ax_i.grid(axis='y', linestyle='--', alpha=0.3)
                            st.pyplot(fig_i, width="stretch")
                            plt.close(fig_i)

                        with c_noisy:
                            st.markdown("**Noisy Grover**")
                            fig_n, ax_n = plt.subplots(figsize=(4.5, 3))
                            x = np.arange(len(all_keys))
                            ax_n.bar(x, noisy_vals)
                            ax_n.set_xticks(x)
                            ax_n.set_xticklabels(all_keys)
                            ax_n.set_ylim(0, 1.15)
                            ax_n.set_ylabel("Probability")
                            ax_n.set_title(f"Noisy ({noise_level_1q:.1f}% / {noise_level_2q:.1f}%)")
                            ax_n.grid(axis='y', linestyle='--', alpha=0.3)
                            st.pyplot(fig_n, width="stretch")
                            plt.close(fig_n)

                        noisy_target_prob = noisy_counts.get(target_bin, 0) / shots

                        st.markdown(
                            f"""
                            **Target state:** `{target_bin}`  
                            **Ideal target probability:** {ideal_target_prob:.3f}  
                            **Noisy target probability:** {noisy_target_prob:.3f}
                            """
                        )

                        if noisy_target_prob < ideal_target_prob:
                            st.warning("Noise reduced the probability of the correct Grover target state.")
                        else:
                            st.success("Noise impact is minimal for the current settings.")
                    else:
                        st.info(
                            f"Noise is OFF. Target state is `{target_bin}` "
                            f"with ideal probability {ideal_target_prob:.3f}."
                        )

# ======================================================
# MODE: Q-COMPOSER

elif mode == "Q-Composer":
    with col_ctrl:
        st.markdown('<div class="card-header">🧰 Toolbox</div>', unsafe_allow_html=True)
        with st.container(border=True):
            n_q = st.number_input("Qubits", 1, 5, 2)
            g = st.selectbox("Gate", ["H", "X", "Y", "Z", "S", "T", "RX", "RY", "RZ", "CX", "CCX"])

            angle_val = None
            if g in ['RX', 'RY', 'RZ']:
                st.markdown(f"**θ angle for {g}**")
                angle_deg = st.slider(
                    "Rotation angle (degrees)",
                    0, 360,
                    int(np.degrees(st.session_state[f'composer_{g.lower()}_angle'])),
                    step=5,
                    key=f"slider_{g}"
                )
                angle_val = np.radians(angle_deg)
                st.session_state[f'composer_{g.lower()}_angle'] = angle_val
                st.caption(f"θ = {angle_deg}° = {angle_val:.4f} rad")

                if g == 'RX':
                    st.markdown(
                        f'<div class="matrix-box">'
                        f'RX(θ) =\n'
                        f'[ cos(θ/2)    -i·sin(θ/2) ]\n'
                        f'[ -i·sin(θ/2)  cos(θ/2)   ]\n\n'
                        f'θ = {angle_deg}° → cos = {np.cos(angle_val/2):.3f}</div>',
                        unsafe_allow_html=True
                    )
                elif g == 'RY':
                    st.markdown(
                        f'<div class="matrix-box">'
                        f'RY(θ) =\n'
                        f'[ cos(θ/2)  -sin(θ/2) ]\n'
                        f'[ sin(θ/2)   cos(θ/2) ]\n\n'
                        f'θ = {angle_deg}° → cos = {np.cos(angle_val/2):.3f}</div>',
                        unsafe_allow_html=True
                    )
                elif g == 'RZ':
                    st.markdown(
                        f'<div class="matrix-box">'
                        f'RZ(θ) =\n'
                        f'[ e^(-iθ/2)    0      ]\n'
                        f'[    0      e^(iθ/2)  ]\n\n'
                        f'θ = {angle_deg}° (phase rotation)</div>',
                        unsafe_allow_html=True
                    )

            gate_matrices = {
                'H': '[ 1/√2   1/√2 ]\n[ 1/√2  -1/√2 ]',
                'X': '[ 0  1 ]\n[ 1  0 ]',
                'Y': '[ 0  -i ]\n[ i   0 ]',
                'Z': '[ 1   0 ]\n[ 0  -1 ]',
                'S': '[ 1  0 ]\n[ 0  i ]',
                'T': '[ 1       0    ]\n[ 0  e^(iπ/4) ]',
            }
            if g in gate_matrices:
                st.markdown(f'<div class="matrix-box">{g} =\n{gate_matrices[g]}</div>', unsafe_allow_html=True)

            c1, c2 = st.columns(2)
            t = c1.selectbox("Target", range(n_q))
            c = c2.selectbox("Control", range(n_q), disabled=(g not in ['CX', 'CCX']))
            c_2 = None
            if g == 'CCX':
                c_2 = st.selectbox("Control 2", range(n_q), index=min(2, n_q - 1))

            if st.button("➕ Add Gate", type="secondary", use_container_width=True):
                if g == 'CX' and c == t:
                    st.warning("CX needs different control and target qubits.")
                elif g == 'CCX' and (n_q < 3 or len({c, c_2, t}) < 3):
                    st.warning("CCX needs 3 qubits: two different controls and a different target.")
                else:
                    op = {'gate': g, 'target': t}
                    if g in ['CX', 'CCX']:
                        op['control'] = c
                    if g == 'CCX':
                        op['control2'] = c_2
                    if angle_val is not None:
                        op['angle'] = angle_val
                    st.session_state.composer_ops.append(op)
                    st.rerun()

            if st.button("↩ Undo Last", type="secondary", use_container_width=True):
                if st.session_state.composer_ops:
                    st.session_state.composer_ops.pop()
                    st.rerun()

            if st.button("🗑️ Clear All", type="secondary", use_container_width=True):
                st.session_state.composer_ops = []
                st.rerun()

        if st.session_state.composer_ops:
            st.markdown('<div class="card-header">📋 Gate Sequence</div>', unsafe_allow_html=True)
            with st.container(border=True):
                for i, op in enumerate(st.session_state.composer_ops):
                    ang_str = f" θ={np.degrees(op.get('angle', 0)):.0f}°" if op['gate'] in ['RX', 'RY', 'RZ'] else ""
                    ctrl_str = f" ctrl={op.get('control', '')}" if op.get('control') is not None else ""
                    if op['gate'] == 'CCX':
                        ctrl_str += f",{op.get('control2')}"
                    st.caption(f"{i+1}. **{op['gate']}**{ang_str} → q{op['target']}{ctrl_str}")

    with col_vis:
        qc = build_circuit(n_q, st.session_state.composer_ops)
        render_visuals(qc)

# ======================================================
# MODE: LEARN

elif mode == "Learn":
    with col_ctrl:
        st.markdown('<div class="card-header">📖 Concept Explorer</div>', unsafe_allow_html=True)
        with st.container(border=True):
            topic = st.selectbox("Choose a Topic", [
                "Superposition & the Qubit",
                "Quantum Gates & Matrices",
                "Entanglement & Bell States",
                "Quantum Measurement",
                "Phase & Interference",
                "Quantum Advantage"
            ])

        st.markdown('<div class="card-header">🔍 Key Takeaway</div>', unsafe_allow_html=True)
        with st.container(border=True):
            takeaways = {
                "Superposition & the Qubit": "A qubit can be 0, 1, or **both at once** - until measured. The Bloch sphere shows every possible state as a point on a unit sphere.",
                "Quantum Gates & Matrices": "Every gate is a **unitary matrix** - it rotates the qubit's state on the Bloch sphere. Gates are reversible; no information is lost.",
                "Entanglement & Bell States": "Entangled qubits are **correlated regardless of distance**. Measuring one instantly determines the other - Einstein called it 'spooky action at a distance.'",
                "Quantum Measurement": "Measurement **collapses** the quantum state to a classical 0 or 1. The probability depends on where the state vector points on the Bloch sphere.",
                "Phase & Interference": "Phase is invisible to measurement but controls **interference** - the key mechanism that makes quantum algorithms faster than classical ones.",
                "Quantum Advantage": "Quantum computers don't beat classical computers at everything - only problems with **exploitable structure** (search, factoring, simulation)."
            }
            st.info(takeaways[topic])

    with col_vis:
        if topic == "Superposition & the Qubit":
            st.markdown('<div class="card-header">⚛️ Superposition Demo</div>', unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown("""
                <div class="learn-concept-box">
                <b>Classical bit:</b> Always exactly 0 or 1.<br>
                <b>Qubit:</b> Can be |0⟩, |1⟩, or any combination α|0⟩ + β|1⟩ where |α|² + |β|² = 1.<br><br>
                The <b>Hadamard gate (H)</b> puts |0⟩ into perfect equal superposition:<br>
                H|0⟩ = (|0⟩ + |1⟩) / √2 → each outcome has 50% probability.
                </div>""", unsafe_allow_html=True)

                superpos_step = st.radio("See the state after:", ["|0⟩ (start)", "After H gate", "After H then X"], horizontal=True)
                qc_learn = QuantumCircuit(1)
                if superpos_step == "After H gate":
                    qc_learn.h(0)
                elif superpos_step == "After H then X":
                    qc_learn.h(0)
                    qc_learn.x(0)
                render_visuals(qc_learn)

        elif topic == "Quantum Gates & Matrices":
            st.markdown('<div class="card-header">🔢 Gate Matrix Explorer</div>', unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown("""
                <div class="learn-concept-box">
                Every single-qubit gate is a <b>2×2 unitary matrix</b>. It transforms the state vector by rotation.<br><br>
                <b>Key property:</b> U†U = I (unitary → reversible). No quantum information is destroyed by a gate.
                </div>""", unsafe_allow_html=True)

                learn_gate = st.selectbox("Pick a gate to explore", ["H", "X", "Y", "Z", "S", "T"])
                gate_info = {
                    "H": {"matrix": "1/√2 · [[1, 1], [1, -1]]", "effect": "Rotates 180° around the X+Z axis. Creates superposition from |0⟩ or |1⟩.", "intuition": "Like flipping a coin - puts the qubit into a 50/50 state."},
                    "X": {"matrix": "[[0, 1], [1, 0]]", "effect": "Flips |0⟩ ↔ |1⟩. The quantum NOT gate. Rotates 180° around X axis.", "intuition": "Classical NOT gate - turns 0 into 1 and vice versa."},
                    "Y": {"matrix": "[[0, -i], [i, 0]]", "effect": "Rotates 180° around Y axis. Flips AND adds a phase.", "intuition": "Like X but also twists - combines a flip with a phase change."},
                    "Z": {"matrix": "[[1, 0], [0, -1]]", "effect": "Flips the phase of |1⟩. Invisible in probability, but critical for interference.", "intuition": "Doesn't change measurement odds, but moves the state on the Bloch sphere equator."},
                    "S": {"matrix": "[[1, 0], [0, i]]", "effect": "Rotates 90° around Z. S = √Z. Quarter-turn phase gate.", "intuition": "Half of a Z gate - a quarter-turn on the Bloch sphere equator."},
                    "T": {"matrix": "[[1, 0], [0, e^(iπ/4)]]", "effect": "Rotates 45° around Z. T = √S = ⁴√Z. The π/8 gate.", "intuition": "An eighth-turn - the finest standard phase gate, crucial for universal computation."}
                }
                info = gate_info[learn_gate]
                st.markdown(f"""
                <div class="learn-concept-box">
                <b>Matrix:</b> {info['matrix']}<br><br>
                <b>Effect:</b> {info['effect']}<br><br>
                <b>Intuition:</b> {info['intuition']}
                </div>""", unsafe_allow_html=True)

                qc_learn = QuantumCircuit(1)
                init_choice = st.radio("Apply gate to:", ["|0⟩", "|1⟩", "|+⟩ (after H)"], horizontal=True)
                if init_choice == "|1⟩":
                    qc_learn.x(0)
                elif init_choice == "|+⟩ (after H)":
                    qc_learn.h(0)

                if learn_gate == "H":
                    qc_learn.h(0)
                elif learn_gate == "X":
                    qc_learn.x(0)
                elif learn_gate == "Y":
                    qc_learn.y(0)
                elif learn_gate == "Z":
                    qc_learn.z(0)
                elif learn_gate == "S":
                    qc_learn.s(0)
                elif learn_gate == "T":
                    qc_learn.t(0)

                render_visuals(qc_learn)

        elif topic == "Entanglement & Bell States":
            st.markdown('<div class="card-header">🔗 Bell State Generator</div>', unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown("""
                <div class="learn-concept-box">
                <b>Entanglement</b> is when two qubits cannot be described independently - their fates are linked.<br><br>
                The 4 <b>Bell States</b> are the maximally entangled 2-qubit states:<br>
                • |Φ+⟩ = (|00⟩ + |11⟩)/√2<br>
                • |Φ-⟩ = (|00⟩ - |11⟩)/√2<br>
                • |Ψ+⟩ = (|01⟩ + |10⟩)/√2<br>
                • |Ψ-⟩ = (|01⟩ - |10⟩)/√2
                </div>""", unsafe_allow_html=True)

                bell = st.selectbox("Select Bell State", ["|Φ+⟩", "|Φ-⟩", "|Ψ+⟩", "|Ψ-⟩"])
                qc_bell = QuantumCircuit(2)
                qc_bell.h(0)
                if bell == "|Φ-⟩":
                    qc_bell.z(0)
                elif bell == "|Ψ+⟩":
                    qc_bell.x(1)
                elif bell == "|Ψ-⟩":
                    qc_bell.z(0)
                    qc_bell.x(1)
                qc_bell.cx(0, 1)
                render_visuals(qc_bell)

        elif topic == "Quantum Measurement":
            st.markdown('<div class="card-header">📏 Measurement & Collapse</div>', unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown("""
                <div class="learn-concept-box">
                <b>Before measurement:</b> The qubit exists in superposition - both 0 and 1 simultaneously.<br><br>
                <b>During measurement:</b> The wave function <b>collapses</b> to either |0⟩ or |1⟩.<br><br>
                <b>Probability rule (Born rule):</b> If state = α|0⟩ + β|1⟩, then<br>
                P(measuring 0) = |α|² and P(measuring 1) = |β|²<br><br>
                <b>Key point:</b> You can only get classical bits out of a quantum computer - 
                the art of quantum algorithms is ensuring the <b>right answer has the highest probability</b>.
                </div>""", unsafe_allow_html=True)

                angle_meas = st.slider("Rotate qubit from |0⟩ (degrees)", 0, 180, 90, step=5)
                qc_meas = QuantumCircuit(1)
                qc_meas.ry(np.radians(angle_meas), 0)
                state_meas = Statevector.from_instruction(qc_meas)
                probs_meas = state_meas.probabilities_dict()
                p0 = probs_meas.get('0', 0.0)
                p1 = probs_meas.get('1', 0.0)
                st.markdown(f"""
                <div class="learn-concept-box">
                At <b>{angle_meas}° rotation</b>:<br>
                P(|0⟩) = <b>{p0:.3f}</b> ({p0*100:.1f}%)<br>
                P(|1⟩) = <b>{p1:.3f}</b> ({p1*100:.1f}%)
                </div>""", unsafe_allow_html=True)
                render_visuals(qc_meas)

        elif topic == "Phase & Interference":
            st.markdown('<div class="card-header">🌊 Phase & Interference</div>', unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown("""
                <div class="learn-concept-box">
                <b>Phase</b> is the complex angle of a quantum amplitude. It's <b>invisible to measurement</b> directly,
                but controls how amplitudes add together - <b>constructive</b> or <b>destructive interference</b>.<br><br>
                This is the core mechanism behind quantum speedup. Good algorithms amplify the target answer's
                amplitude and cancel out wrong answers via destructive interference.<br><br>
                Example below: H → Z → H shows how phase becomes probability difference.
                </div>""", unsafe_allow_html=True)

                phase_step = st.radio(
                    "Observe interference:",
                    ["|0⟩", "After H (superposition)", "After H→Z (phase flip)", "After H→Z→H (interference)"],
                    horizontal=False
                )
                qc_phase = QuantumCircuit(1)
                if phase_step == "After H (superposition)":
                    qc_phase.h(0)
                elif phase_step == "After H→Z (phase flip)":
                    qc_phase.h(0)
                    qc_phase.z(0)
                elif phase_step == "After H→Z→H (interference)":
                    qc_phase.h(0)
                    qc_phase.z(0)
                    qc_phase.h(0)
                render_visuals(qc_phase)

        elif topic == "Quantum Advantage":
            st.markdown('<div class="card-header">🚀 Quantum vs Classical</div>', unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown("""
                <div class="learn-concept-box">
                <b>Quantum computers are NOT universally faster.</b> They offer advantages only for specific problem types:<br><br>
                ✅ <b>Search (Grover's):</b> √N vs N - quadratic speedup<br>
                ✅ <b>Factoring (Shor's):</b> Polynomial vs exponential - exponential speedup<br>
                ✅ <b>Simulation:</b> Exponential vs exponential, but quantum is natural<br>
                ✅ <b>Optimization:</b> Potential speedup (QAOA, VQE - still being studied)<br><br>
                ❌ <b>Sorting, general computation:</b> No known quantum advantage<br><br>
                The key: quantum computers exploit <b>superposition + interference + entanglement</b>
                to explore many solutions simultaneously.
                </div>""", unsafe_allow_html=True)

                ns = [4, 8, 16, 32, 64, 128, 256, 512, 1024]
                classical = ns
                quantum = [int(np.sqrt(n)) for n in ns]
                plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif']})
                fig, ax = plt.subplots(figsize=(6, 3.5))
                ax.plot(ns, classical, color='#FF6B6B', linewidth=2, marker='o', markersize=5, label='Classical (N)')
                ax.plot(ns, quantum, color='#C5A059', linewidth=2, marker='s', markersize=5, label='Grover (√N)')
                ax.set_xlabel("Database size N", fontsize=10)
                ax.set_ylabel("Queries needed", fontsize=10)
                ax.set_title("Grover's Search: Quantum Advantage", fontsize=11, fontweight='bold')
                ax.legend()
                ax.grid(axis='y', linestyle='--', alpha=0.3)
                ax.fill_between(ns, quantum, classical, alpha=0.1, color='#C5A059')
                st.pyplot(fig, width="stretch")
                plt.close(fig)


# MODE: NOISE LAB

elif mode == "Noise Lab":
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif']})

    with col_ctrl:
        st.markdown('<div class="card-header">🔬 Noise Configuration</div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("""
            <div class="learn-concept-box" style="font-size:13px;">
            Real quantum computers suffer from <b>noise</b> - random errors that corrupt the quantum state.
            This lab compares <b>ideal simulation</b> vs. a <b>noisy model</b> to show how errors degrade results.
            </div>""", unsafe_allow_html=True)

            noise_circuit = st.selectbox("Choose circuit", [
                "Bell State (2-qubit entanglement)",
                "GHZ State (3-qubit)",
                "Hadamard + Measure (1-qubit)"
            ])
            shots = st.slider("Measurement shots", 100, 4000, 1000, step=100)

            st.markdown("**Noise Parameters**")
            depol_1q = st.slider("Single-qubit depolarizing error (%)", 0.0, 15.0, 2.0, step=0.5)
            depol_2q = st.slider("Two-qubit depolarizing error (%)", 0.0, 25.0, 5.0, step=0.5)

        st.markdown('<div class="card-header">📘 What is this noise?</div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("""
            **Depolarizing error:** After each gate, with probability p, the qubit is replaced by a
            completely random state. Models gate imperfections in real hardware.

            **Higher error rate** → Results look more like a uniform distribution (all states equally likely),
            because errors randomize the quantum information.
            """)

    with col_vis:
        if noise_circuit == "Bell State (2-qubit entanglement)":
            qc_noise = QuantumCircuit(2, 2)
            qc_noise.h(0)
            qc_noise.cx(0, 1)
            qc_noise.measure([0, 1], [0, 1])

        elif noise_circuit == "GHZ State (3-qubit)":
            qc_noise = QuantumCircuit(3, 3)
            qc_noise.h(0)
            qc_noise.cx(0, 1)
            qc_noise.cx(0, 2)
            qc_noise.measure([0, 1, 2], [0, 1, 2])

        else:
            qc_noise = QuantumCircuit(1, 1)
            qc_noise.h(0)
            qc_noise.measure(0, 0)

        ideal_sim = AerSimulator()
        ideal_job = ideal_sim.run(transpile(qc_noise, ideal_sim), shots=shots)
        ideal_counts = ideal_job.result().get_counts()

        noise_model = NoiseModel()
        if depol_1q > 0:
            err_1q = depolarizing_error(depol_1q / 100, 1)
            noise_model.add_all_qubit_quantum_error(err_1q, ['h', 'x', 'y', 'z', 's', 't', 'ry'])
        if depol_2q > 0:
            err_2q = depolarizing_error(depol_2q / 100, 2)
            noise_model.add_all_qubit_quantum_error(err_2q, ['cx', 'cz'])

        noisy_sim = AerSimulator(noise_model=noise_model)
        noisy_job = noisy_sim.run(transpile(qc_noise, noisy_sim), shots=shots)
        noisy_counts = noisy_job.result().get_counts()

        st.markdown('<div class="card-header">⚡ Circuit Being Tested</div>', unsafe_allow_html=True)
        with st.container(border=True):
            try:
                fig_c = qc_noise.draw(output='mpl', style='iqp', scale=0.7)
                st.pyplot(fig_c, width="content")
                plt.close(fig_c)
            except Exception:
                st.code(str(qc_noise.draw(output='text')))

        st.write("")

        all_keys = sorted(set(list(ideal_counts.keys()) + list(noisy_counts.keys())))
        ideal_vals = [ideal_counts.get(k, 0) / shots for k in all_keys]
        noisy_vals = [noisy_counts.get(k, 0) / shots for k in all_keys]

        c_ideal, c_noisy = st.columns(2)

        with c_ideal:
            st.markdown('<div class="card-header">✅ Ideal Simulator</div>', unsafe_allow_html=True)
            with st.container(border=True):
                fig_i, ax_i = plt.subplots(figsize=(4, 3))
                x = np.arange(len(all_keys))
                ax_i.bar(x, ideal_vals, color='#4CAF50', width=0.5, edgecolor='#2E7D32', linewidth=1.5)
                ax_i.set_xticks(x)
                ax_i.set_xticklabels(all_keys, fontsize=9)
                ax_i.set_ylim(0, 1.15)
                ax_i.set_ylabel("Probability", fontsize=9)
                ax_i.set_title(f"Ideal ({shots} shots)", fontsize=10, fontweight='bold')
                ax_i.grid(axis='y', linestyle='--', alpha=0.3)
                for xi, v in zip(x, ideal_vals):
                    ax_i.text(xi, v + 0.02, f'{v:.2f}', ha='center', fontsize=9, fontweight='bold', color='#2E7D32')
                st.pyplot(fig_i, width="stretch")
                plt.close(fig_i)

        with c_noisy:
            st.markdown('<div class="card-header">⚠️ Noisy Simulator</div>', unsafe_allow_html=True)
            with st.container(border=True):
                fig_n, ax_n = plt.subplots(figsize=(4, 3))
                ax_n.bar(x, noisy_vals, color='#FF6B6B', width=0.5, edgecolor='#C62828', linewidth=1.5)
                ax_n.set_xticks(x)
                ax_n.set_xticklabels(all_keys, fontsize=9)
                ax_n.set_ylim(0, 1.15)
                ax_n.set_ylabel("Probability", fontsize=9)
                ax_n.set_title(f"Noisy {depol_1q}%/{depol_2q}% ({shots} shots)", fontsize=10, fontweight='bold')
                ax_n.grid(axis='y', linestyle='--', alpha=0.3)
                for xi, v in zip(x, noisy_vals):
                    ax_n.text(xi, v + 0.02, f'{v:.2f}', ha='center', fontsize=9, fontweight='bold', color='#C62828')
                st.pyplot(fig_n, width="stretch")
                plt.close(fig_n)

        st.markdown('<div class="card-header">📊 Noise Impact Analysis</div>', unsafe_allow_html=True)
        with st.container(border=True):
            tvd = 0.5 * sum(abs(ideal_counts.get(k, 0) / shots - noisy_counts.get(k, 0) / shots) for k in all_keys)
            fidelity_approx = max(0.0, 1.0 - tvd)

            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("Circuit Fidelity (approx.)", f"{fidelity_approx:.3f}", delta=f"{(fidelity_approx - 1.0):.3f}", delta_color="inverse")
            mc2.metric("Total Variation Distance", f"{tvd:.3f}")
            mc3.metric("Error Budget (1Q / 2Q)", f"{depol_1q}% / {depol_2q}%")

            if fidelity_approx > 0.92:
                st.success(f"✅ High fidelity ({fidelity_approx:.1%}) - noise has minimal impact on results.")
            elif fidelity_approx > 0.75:
                st.warning(f"⚠️ Moderate noise ({fidelity_approx:.1%}) - results are degraded but recognizable.")
            else:
                st.error(f"❌ High noise ({fidelity_approx:.1%}) - results are significantly corrupted. This is why quantum error correction is crucial.")

            st.markdown("""
            **How to read this:**
            The ideal simulator shows the theoretically perfect result. The noisy simulator applies
            realistic hardware errors after each gate. As error rates increase, spurious outcomes appear -
            states that *should* have zero probability start showing up because noise randomly flips qubits.
            """)