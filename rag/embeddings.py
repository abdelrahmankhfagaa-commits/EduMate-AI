
from sentence_transformers import SentenceTransformer


# Model Configuration
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


# Load the embedding model
model = SentenceTransformer(MODEL_NAME)


def create_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Convert a list of texts into numerical embeddings.

    Args:
        texts: A list of text chunks.

    Returns:
        A list of embedding vectors.
    """

    if not isinstance(texts, list):
        raise TypeError("texts must be a list")

    if not texts:
        return []

    if not all(isinstance(text, str) for text in texts):
        raise TypeError("Every item in texts must be a string")

    cleaned_texts = [text.strip() for text in texts]

    if any(not text for text in cleaned_texts):
        raise ValueError("Texts cannot contain empty strings")

    embeddings = model.encode(
        cleaned_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return embeddings.tolist()
