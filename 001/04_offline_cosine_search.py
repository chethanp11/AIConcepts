# =============================================================== #
# ============ 04_offline_cosine_search.py ====================== #
# --------------------------------------------------------------- #
# 📌 Purpose   : Simulate a toy retrieval system using cosine
#               similarity across static embeddings
# 🎯 Returns   : Ranked similarity list for a query vector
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
# ===================== RANKING FUNCTION ======================== #
# =============================================================== #

def rank_by_cosine(query: np.ndarray, docs: dict) -> list:
    """Return list of (doc_name, cosine_score) sorted desc."""
    sims = {k: cosine(query, v) for k, v in docs.items()}
    return sorted(sims.items(), key=lambda x: x[1], reverse=True)

# =============================================================== #
# =========================== DEMO ============================== #
# =============================================================== #

if __name__ == "__main__":
    docs = {
        "doc_policy_late_fee": np.array([0.20, 0.51, 0.31]),
        "doc_savings_account": np.array([0.91, 0.11, 0.02]),
        "doc_dispute_charges": np.array([0.18, 0.49, 0.34]),
        "doc_mortgage_rate":   np.array([0.75, 0.05, 0.10]),
    }
    query = np.array([0.19, 0.50, 0.33])

    ranked = rank_by_cosine(query, docs)

    print("Query:", query)
    print("Ranked Results:")
    for name, score in ranked:
        print(f"  {name:>22s} -> {score:.6f}")

# =============================================================== #
# ======================== END OF FILE ========================== #
# =============================================================== #