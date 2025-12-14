# =============================================================== #
# =============== 02_cosine_similarity.py ====================== #
# --------------------------------------------------------------- #
# 📌 Purpose   : Implement cosine similarity and interpret values
# 🎯 Returns   : Cosine scores showing directional similarity
# ✅ Called by : Run directly or from run_all.sh
# =============================================================== #

import numpy as np

# =============================================================== #
# ======================= CORE FUNCTION ========================= #
# =============================================================== #

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na and nb else 0.0

# =============================================================== #
# =========================== DEMO ============================== #
# =============================================================== #

if __name__ == "__main__":
    A = np.array([1, 2])
    B = np.array([2, 4])  # same direction
    print("cos(A,B) =", cosine(A, B))

    C = np.array([1, 0])
    D = np.array([0, 1])  # orthogonal
    print("cos(C,D) =", cosine(C, D))

    E = np.array([1, 0])
    F = np.array([-1, 0])  # opposite
    print("cos(E,F) =", cosine(E, F))

# =============================================================== #
# ======================== END OF FILE ========================== #
# =============================================================== #