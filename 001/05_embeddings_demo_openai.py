# =============================================================== #
# =========== 05_embeddings_demo_openai.py ====================== #
# --------------------------------------------------------------- #
# 📌 Purpose   : Use OpenAI embeddings to rank semantic similarity
#               between real text snippets (mini RAG demo)
# 🎯 Returns   : Ranked list of documents by similarity score
# ✅ Called by : Run manually (requires OPENAI_API_KEY)
# =============================================================== #

import os
import sys
import numpy as np
from openai import OpenAI

# =============================================================== #
# ==================== CONFIG IMPORT SECTION ==================== #
# =============================================================== #
# ✅ Import environment config from centralized Dev/configs/env_config.py

try:
    # Dynamically locate and import env_config
    current_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.abspath(os.path.join(current_dir, "..", ".."))  # /Dev/
    sys.path.append(os.path.join(root_dir, "configs"))

    from env_config import OPENAI_API_KEY  # Must be defined inside env_config.py
except Exception as e:
    print(f"[ERROR] Failed to import OPENAI_API_KEY from env_config.py: {e}")
    OPENAI_API_KEY = None

# =============================================================== #
# ===================== COSINE FUNCTION ========================= #
# =============================================================== #

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na and nb else 0.0

# =============================================================== #
# ===================== EMBEDDING FUNCTION ====================== #
# =============================================================== #

def embed_text(client: OpenAI, text: str) -> np.ndarray:
    """
    Fetch an embedding vector for `text` using OpenAI embeddings API.

    Args:
        client (OpenAI): Authenticated OpenAI client.
        text (str): The input text to embed.

    Returns:
        np.ndarray: Embedding vector for the input text.
    """
    try:
        emb = client.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        return np.array(emb.data[0].embedding, dtype=np.float32)
    except Exception as e:
        raise RuntimeError(f"Embedding call failed: {e}") from e

# =============================================================== #
# =========================== DEMO ============================== #
# =============================================================== #

if __name__ == "__main__":

    # ✅ Validate and use API key from env_config
    if not OPENAI_API_KEY:
        print("[ERROR] OPENAI_API_KEY not found in Dev/configs/env_config.py")
        print("Please ensure env_config.py defines: OPENAI_API_KEY = '<your_key>'")
        sys.exit(1)

    # ✅ Initialize client with centralized key
    client = OpenAI(api_key=OPENAI_API_KEY)

    # Demo corpus
    docs = [
        "Credit card late fee refund policy and eligibility.",
        "How to open a new savings account online.",
        "Steps to dispute a suspicious transaction on your card.",
        "Mortgage interest rates and application checklist."
    ]
    query = "Can I get my credit card late fee refunded?"

    try:
        doc_embs = [embed_text(client, d) for d in docs]
        q_emb = embed_text(client, query)
    except RuntimeError as err:
        print(f"[ERROR] {err}")
        sys.exit(2)

    # Rank by cosine similarity
    results = sorted(
        ((d, cosine(q_emb, e)) for d, e in zip(docs, doc_embs)),
        key=lambda x: x[1],
        reverse=True
    )

    # Output results
    print("Query:", query)
    print("Top Matches:")
    for rank, (text, score) in enumerate(results, 1):
        print(f"{rank}. {score:.4f} → {text}")

# =============================================================== #
# ======================== END OF FILE ========================== #
# =============================================================== #