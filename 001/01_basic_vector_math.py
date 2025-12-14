# =============================================================== #
# ================ 01_basic_vector_math.py ====================== #
# --------------------------------------------------------------- #
# 📌 Purpose   : Demonstrate vector fundamentals — dot product and
#               norms (L1, L2, L∞)
# 🎯 Returns   : Printed outputs verifying mathematical intuition
# ✅ Called by : Run directly or from run_all.sh
# =============================================================== #

import numpy as np

# =============================================================== #
# ==================== CORE MATH FUNCTIONS ====================== #
# =============================================================== #

def dot(a: np.ndarray, b: np.ndarray) -> float:
    """Compute dot product."""
    return float(np.dot(a, b))

def l1(v: np.ndarray) -> float:
    """Compute L1 norm (sum of absolute values)."""
    return float(np.sum(np.abs(v)))

def l2(v: np.ndarray) -> float:
    """Compute L2 norm (Euclidean distance)."""
    return float(np.sqrt(np.sum(v**2)))

def linf(v: np.ndarray) -> float:
    """Compute L∞ norm (maximum magnitude element)."""
    return float(np.max(np.abs(v)))

def normalize(v: np.ndarray) -> np.ndarray:
    """Return unit vector (length = 1)."""
    n = l2(v)
    return v / n if n > 0 else v

# =============================================================== #
# ========================= DEMO LOGIC ========================== #
# =============================================================== #

if __name__ == "__main__":
    A = np.array([3, 4])
    B = np.array([2, 3])

    print("A =", A, "B =", B)
    print("dot(A,B) =", dot(A, B))
    print("||A||₁ =", l1(A))
    print("||A||₂ =", l2(A))
    print("||A||∞ =", linf(A))

    A_unit = normalize(A)
    print("normalize(A) =", A_unit, "||normalize(A)||₂ =", l2(A_unit))

# =============================================================== #
# ======================== END OF FILE ========================== #
# =============================================================== #