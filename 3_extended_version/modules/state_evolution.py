from qiskit import QuantumCircuit

def build_circuit_steps(n, ops):
    qc = QuantumCircuit(n)
    steps = [qc.copy()]

    for op in ops:
        g, t = op['gate'], op['target']
        c = op.get('control')
        if t >= n or (c is not None and (c >= n or c == t)):
            continue

        if g == 'H': qc.h(t)
        elif g == 'X': qc.x(t)
        elif g == 'Y': qc.y(t)
        elif g == 'Z': qc.z(t)
        elif g == 'CX': qc.cx(c, t)

        steps.append(qc.copy())

    return steps