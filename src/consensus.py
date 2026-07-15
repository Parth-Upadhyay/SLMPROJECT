import numpy as np
import logging
from typing import List
from ollama import AsyncClient

logger = logging.getLogger("Consensus")

async def get_embeddings(client: AsyncClient, texts: List[str], model: str = "nomic-embed-text") -> List[List[float]]:
    vectors = []
    for text in texts:
        if not text.strip():
            vectors.append([0.0] * 768)
            continue
        try:
            resp = await client.embeddings(model=model, prompt=text)
            vectors.append(resp.get("embedding", [0.0] * 768))
        except Exception as e:
            logger.error(f"Embedding failure in consensus: {e}")
            vectors.append([0.0] * 768)
    return vectors

async def compute_consensus_choice(client: AsyncClient, candidates: List[str], model: str = "nomic-embed-text") -> str:
    if not candidates:
        return ""
    if len(candidates) == 1:
        return candidates[0]

    # Get embeddings for each candidate
    vectors = await get_embeddings(client, candidates, model=model)
    vectors_arr = np.array(vectors) # shape (N, D)

    # Compute pairwise cosine similarities
    norms = np.linalg.norm(vectors_arr, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10 # prevent divide by zero
    normalized_vecs = vectors_arr / norms
    
    similarity_matrix = np.dot(normalized_vecs, normalized_vecs.T) # shape (N, N)
    
    # Sum similarities for each choice against all others
    total_similarities = np.sum(similarity_matrix, axis=1)
    
    best_index = int(np.argmax(total_similarities))
    logger.info(f"Consensus selected choice index {best_index} out of {len(candidates)} candidates.")
    return candidates[best_index]
