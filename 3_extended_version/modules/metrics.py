def get_metrics(qc):
    return {
        "depth": qc.depth(),
        "gate_count": len(qc.data),
        "qubits": qc.num_qubits
    }