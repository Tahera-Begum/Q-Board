from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.visualization import plot_bloch_multivector
import matplotlib.pyplot as plt

# 1. Create a 1-qubit circuit
qc = QuantumCircuit(1)

# 2. Apply a Hadamard gate to put the qubit into superposition
qc.h(0)

print("Circuit:")
print(qc)

# 3. Get the statevector (the full quantum state of the qubit)
state = Statevector.from_instruction(qc)
print("Statevector:", state)

# 4. Plot the Bloch sphere for this state
bloch = plot_bloch_multivector(state)

# 5. Show the plot window
plt.show()
