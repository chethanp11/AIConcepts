# =============================================================== #
# ============ 03_normalization_vs_dot.py ======================= #
# --------------------------------------------------------------- #
# 📌 Purpose   : Explain why normalization is crucial in similarity
#               computations by comparing dot vs cosine metrics
# 🎯 Returns   : Numerical evidence of magnitude bias removal
# ✅ Called by : Run directly or from run_all.sh
# =============================================================== #

import numpy as np

# =============================================================== #
# ===================== COSINE FUNCTION ========================= #
# =============================================================== #

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na and nb else 0.0

# =============================================================== #
# =========================== DEMO ============================== #
# =============================================================== #

if __name__ == "__main__":
    # Two customers with identical pattern but different scale
    A = np.array([15000, 5])
    B = np.array([30000, 10])

    print("dot(A,B) =", np.dot(A, B), "(magnitude-sensitive)")
    print("cos(A,B) =", cosine(A, B), "(pattern only → 1.0)")

    # Slightly different pattern
    C = np.array([26000, 8])
    print("cos(A,C) =", cosine(A, C), "(similar but < 1)")

# =============================================================== #
# ======================== END OF FILE ========================== #
# =============================================================== #