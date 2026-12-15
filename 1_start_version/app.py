import streamlit as st
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.visualization import plot_bloch_multivector
import matplotlib.pyplot as plt

# Basic page settings
st.set_page_config(page_title="QAV-PNW", page_icon="⚛️", layout="wide")

st.title("QAV-PNW: Quantum Algorithm Visualizer")
st.caption("Purdue University Northwest • Student Quantum Teaching Tool")

st.markdown(
    "This app is an interactive teaching aid for visualizing basic quantum computing concepts:\n"
    "- Single-qubit gates and the Bloch sphere\n"
    "- Superposition and state changes\n"
    "- Entanglement (Bell state)\n"
    "- Simple quantum algorithms (Deutsch–Jozsa, Grover)\n"
)

st.info("Scroll down to explore sections: Single-Qubit Playground, Entanglement Demo, and Algorithm Demos.")

# --------- Session state setup (memory for the circuit) ----------
if "qc" not in st.session_state:
    st.session_state.qc = QuantumCircuit(1)
if "last_gate" not in st.session_state:
    st.session_state.last_gate = "None"

# --------- Layout: buttons on left, explanation on right ----------
st.markdown("---")
st.header("Single-Qubit Playground")
st.write("Apply gates to a single qubit and watch the circuit and Bloch sphere update in real time.")


col1, col2 = st.columns([1, 2])

with col1:
    if st.button("Apply H Gate (Hadamard)"):
        st.session_state.qc.h(0)
        st.session_state.last_gate = "H"

    if st.button("Apply X Gate"):
        st.session_state.qc.x(0)
        st.session_state.last_gate = "X"

    if st.button("Apply Z Gate"):
        st.session_state.qc.z(0)
        st.session_state.last_gate = "Z"

    if st.button("Reset Qubit"):
        st.session_state.qc = QuantumCircuit(1)
        st.session_state.last_gate = "None"

with col2:
    st.subheader("Explain in Simple Words")
    gate = st.session_state.last_gate

    if gate == "H":
        st.markdown(
            "**H (Hadamard) Gate**  \n"
            "- Technical: Puts the qubit into an equal superposition of |0⟩ and |1⟩.  \n"
            "- Simple: *Turns a sure 0 into a 50–50 maybe between 0 and 1.*"
        )
    elif gate == "X":
        st.markdown(
            "**X (Pauli-X) Gate**  \n"
            "- Technical: Flips |0⟩↔|1⟩.  \n"
            "- Simple: *If it was 0, make it 1; if it was 1, make it 0 (like a NOT gate).*"
        )
    elif gate == "Z":
        st.markdown(
            "**Z (Pauli-Z) Gate**  \n"
            "- Technical: Adds a phase of -1 to the |1⟩ state.  \n"
            "- Simple: *Keeps chances of 0/1 the same, but flips the ‘sign’ of the 1 part.*"
        )
    else:
        st.write("Click a gate on the left to see an explanation here.")

# --------- Show circuit ----------
st.subheader("Quantum Circuit")
st.code(str(st.session_state.qc))

# --------- Bloch sphere ----------
st.subheader("Bloch Sphere Visualization")
try:
    state = Statevector.from_instruction(st.session_state.qc)
    fig = plot_bloch_multivector(state)
    st.pyplot(fig)
except Exception as e:
    st.write("Unable to compute Bloch sphere. Error:", e)

# ================== ENTANGLEMENT DEMO (BELL STATE) ==================
st.markdown("---")
st.header("Entanglement Demo: Bell State")

st.write(
    "This demo prepares a 2-qubit Bell state using a Hadamard (H) on the first qubit "
    "followed by a CNOT. The result is an entangled pair."
)

if st.button("Create Bell State"):
    # 2-qubit circuit for Bell state
    bell_qc = QuantumCircuit(2)
    bell_qc.h(0)     # Put qubit 0 into superposition
    bell_qc.cx(0, 1) # Entangle qubit 1 with qubit 0

    st.subheader("Bell State Circuit")
    st.code(str(bell_qc))

    # Get statevector and show some info
    try:
        bell_state = Statevector.from_instruction(bell_qc)
        st.subheader("Statevector of Bell State")
        st.write(bell_state)

        st.subheader("Explain in Simple Words (Entanglement)")
        st.markdown(
            "- The first gate (H) makes qubit 0 a 50–50 maybe between 0 and 1.  \n"
            "- The CNOT uses qubit 0 as control and qubit 1 as target.  \n"
            "- If qubit 0 is 0, nothing happens; if it is 1, qubit 1 is flipped.  \n"
            "- Because qubit 0 was in a maybe state, they become linked (entangled):  \n"
            "  *they will always be the same when measured (00 or 11).*"
        )
    except Exception as e:
        st.write("Could not compute Bell state. Error:", e)
else:
    st.write("Click 'Create Bell State' to see an entangled 2-qubit state.")

# ================== Deutsch–Jozsa Algorithm Demo ==================
st.markdown("---")
st.header("Deutsch–Jozsa Algorithm Demo")

st.write(
    "The Deutsch–Jozsa algorithm determines whether a function (oracle) is "
    "'constant' or 'balanced' in a single evaluation using quantum parallelism."
)

if st.button("Run Deutsch–Jozsa Algorithm"):
    # Create 2-qubit circuit: 1 input qubit, 1 output qubit
    dj_qc = QuantumCircuit(2)

    # Start: put output qubit into |1>
    dj_qc.x(1)

    # Apply Hadamards to both qubits
    dj_qc.h(0)
    dj_qc.h(1)

    # Oracle example: balanced oracle (CNOT with input as control, output as target)
    dj_qc.cx(0, 1)

    # Apply Hadamard again to the input qubit
    dj_qc.h(0)

    st.subheader("Deutsch–Jozsa Circuit")
    st.code(str(dj_qc))

    try:
        # Get final statevector (no measurement here, just state)
        dj_state = Statevector.from_instruction(dj_qc)
        st.subheader("Statevector of DJ Output State")
        st.write(dj_state)

        st.subheader("Explain in Simple Words (Deutsch–Jozsa)")
        st.markdown(
            "- We want to know if a hidden function (the oracle) is **constant** or **balanced**.  \n"
            "- Constant: it always returns the same answer (all 0s or all 1s).  \n"
            "- Balanced: it returns 0 for half the inputs and 1 for the other half.  \n"
            "- A classical computer needs to check many inputs.  \n"
            "- The quantum version checks **all inputs at once** in superposition.  \n"
            "- If the result (on the input qubit) is |0⟩ → the function is constant.  \n"
            "- If the result is |1⟩ → the function is balanced."
        )
    except Exception as e:
        st.write("Could not compute Deutsch–Jozsa state. Error:", e)
else:
    st.write("Click 'Run Deutsch–Jozsa Algorithm' to start the demo.")

# ================== Grover's Algorithm Demo ==================
st.markdown("---")
st.header("Grover's Algorithm Demo")

st.write(
    "Grover's algorithm is a quantum search algorithm. Here we use 2 qubits to search for "
    "one special state (|11⟩) among 4 possibilities (00, 01, 10, 11)."
)

if st.button("Run Grover's Algorithm (2-qubit search)"):
    # 2-qubit Grover circuit searching for |11>
    grover_qc = QuantumCircuit(2)

    # Step 1: Put both qubits into equal superposition
    grover_qc.h(0)
    grover_qc.h(1)

    # Step 2: Oracle that marks |11> with a phase flip (CZ gate acts as phase oracle)
    grover_qc.cz(0, 1)

    # Step 3: Diffusion operator (inversion about the mean)
    grover_qc.h([0, 1])
    grover_qc.x([0, 1])
    grover_qc.cz(0, 1)
    grover_qc.x([0, 1])
    grover_qc.h([0, 1])

    st.subheader("Grover Circuit (2-qubit search for |11⟩)")
    st.code(str(grover_qc))

    try:
        grover_state = Statevector.from_instruction(grover_qc)
        st.subheader("Statevector After One Grover Iteration")
        st.write(grover_state)

        st.subheader("Explain in Simple Words (Grover)")
        st.markdown(
            "- There are 4 possible states for 2 qubits: 00, 01, 10, 11.  \n"
            "- We pretend that **|11⟩ is the 'correct' answer** we want to find.  \n"
            "- First, we put all 4 states into an equal superposition (all are equally likely).  \n"
            "- The **oracle** (CZ gate) flips the phase of the target state |11⟩.  \n"
            "- The **diffusion operator** then amplifies the probability of |11⟩ and reduces the others.  \n"
            "- After one Grover iteration, measuring the qubits is much more likely to give |11⟩."
        )
    except Exception as e:
        st.write("Could not compute Grover state. Error:", e)
else:
    st.write("Click 'Run Grover's Algorithm (2-qubit search)' to start the demo.")

# ================== 2-Qubit Circuit Builder ==================
st.markdown("---")
st.header("2-Qubit Circuit Builder")

st.write(
    "Use these buttons to build your own 2-qubit circuit with standard gates "
    "(H, X, Z, CNOT). The circuit and resulting state are shown below."
)

# Session state for the builder circuit
if "qc_builder" not in st.session_state:
    st.session_state.qc_builder = QuantumCircuit(2)

# Layout: gate buttons in two columns
bcol1, bcol2 = st.columns(2)

with bcol1:
    st.subheader("Single-Qubit Gates")

    if st.button("H on qubit 0"):
        st.session_state.qc_builder.h(0)

    if st.button("H on qubit 1"):
        st.session_state.qc_builder.h(1)

    if st.button("X on qubit 0"):
        st.session_state.qc_builder.x(0)

    if st.button("X on qubit 1"):
        st.session_state.qc_builder.x(1)

    if st.button("Z on qubit 0"):
        st.session_state.qc_builder.z(0)

    if st.button("Z on qubit 1"):
        st.session_state.qc_builder.z(1)

with bcol2:
    st.subheader("Two-Qubit Gates")

    if st.button("CNOT 0 → 1"):
        st.session_state.qc_builder.cx(0, 1)

    if st.button("CNOT 1 → 0"):
        st.session_state.qc_builder.cx(1, 0)

    if st.button("Reset 2-qubit circuit"):
        st.session_state.qc_builder = QuantumCircuit(2)

# Show the builder circuit
st.subheader("Your 2-Qubit Circuit")
st.code(str(st.session_state.qc_builder))

# Show statevector and probabilities for the 2-qubit circuit
try:
    builder_state = Statevector.from_instruction(st.session_state.qc_builder)

    st.subheader("Statevector of Current Circuit")
    st.write(builder_state)

    st.subheader("Measurement Probabilities")
    probs = builder_state.probabilities_dict()
    st.write(probs)

    st.markdown(
        "_Each key (like '00', '01', '10', '11') is a basis state, and the value is "
        "the probability of measuring that outcome._"
    )
except Exception as e:
    st.write("Could not compute state for the builder circuit. Error:", e)
