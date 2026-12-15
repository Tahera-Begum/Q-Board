from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

# 1. Make a circuit with 1 qubit and 1 classical bit
qc = QuantumCircuit(1, 1)

# 2. Put the qubit into superposition using Hadamard gate (H)
qc.h(0)

# 3. Measure the qubit into the classical bit
qc.measure(0, 0)

print("Circuit:")
print(qc)

# 4. Create a simulator backend
simulator = AerSimulator()

# 5. Run the circuit 1000 times (shots)
job = simulator.run(qc, shots=1000)
result = job.result()

# 6. Get the measurement counts (how many 0s and 1s)
counts = result.get_counts(qc)
print("Measurement counts:", counts)
