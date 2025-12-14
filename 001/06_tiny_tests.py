# =============================================================== #
# ================ 06_tiny_tests.py ============================= #
# --------------------------------------------------------------- #
# 📌 Purpose   : Quick validation of Chapter 1 vector utilities
# 🎯 Returns   : Pass/fail messages confirming correctness
# ✅ Called by : Run directly or from run_all.sh
# =============================================================== #

import numpy as np

# =============================================================== #
# ======================= COSINE TESTS ========================== #
# =============================================================== #

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na and nb else 0.0

# =============================================================== #
# =========================== DEMO ============================== #
# =============================================================== #

if __name__ == "__main__":
    # L2 norm test
    A = np.array([3, 4])
    assert abs(np.linalg.norm(A) - 5) < 1e-9

    # Same direction test
    B = 2 * A
    assert abs(cosine(A, B) - 1) < 1e-9

    # Orthogonal test
    assert abs(cosine(np.array([1, 0]), np.array([0, 1]))) < 1e-9

    print("All tiny tests passed ✔")

# =============================================================== #
# ======================== END OF FILE ========================== #
# =============================================================== #