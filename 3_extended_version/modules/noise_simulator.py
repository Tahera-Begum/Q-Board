from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error


def run_noisy_simulation(qc, p1=0.05, p2=0.10, shots=1024):
    """Simulate `qc` with depolarizing noise on every 1-qubit (p1) and 2-qubit (p2) gate."""
    noise_model = NoiseModel()
    noise_model.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["h", "x", "y", "z"])
    noise_model.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])

    simulator = AerSimulator(noise_model=noise_model)

    qc_measure = qc.copy()
    qc_measure.measure_all()

    result = simulator.run(transpile(qc_measure, simulator), shots=shots).result()
    counts = result.get_counts()

    return {k: v / shots for k, v in counts.items()}
