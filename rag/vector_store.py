
from pathlib import Path
import hashlib
import math
import re
from collections import Counter

import chromadb

from rag.embeddings import create_embeddings


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DB_PATH = PROJECT_ROOT / "data" / "chroma_db"

COLLECTION_NAME = "edumate_lectures_v2"

# Retrieve more candidates than the number of final results.
CANDIDATE_MULTIPLIER = 5
MIN_CANDIDATES = 20
MAX_CANDIDATES = 50

# RRF parameter. Smaller values give more influence
# to high-ranked results.
RRF_K = 20


client = chromadb.PersistentClient(path=str(DB_PATH))

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


# ========================================
# 1. TEXT PROCESSING FOR LEXICAL SEARCH
# ========================================

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "what", "which", "who", "where", "when", "why",
    "how", "do", "does", "did", "of", "in", "on",
    "at", "to", "for", "from", "with", "by", "and",
    "or", "it", "its", "this", "that", "these",
    "those", "explain", "describe", "define"
}


def tokenize(text: str) -> list[str]:
    """
    Extract searchable words from English or Arabic text.
    """

    tokens = re.findall(
        r"[a-zA-Z0-9]+|[\u0600-\u06FF]+",
        text.lower()
    )

    return [
        token
        for token in tokens
        if token not in STOP_WORDS and len(token) > 1
    ]


# ========================================
# 2. BM25 LEXICAL RANKING
# ========================================

def calculate_bm25_scores(
    query: str,
    documents: list[str],
    k1: float = 1.5,
    b: float = 0.75
) -> list[float]:
    """
    Calculate BM25 scores for the retrieved candidate documents.

    BM25 measures how well document words match the query,
    considering word frequency and rarity.
    """

    query_tokens = tokenize(query)

    if not query_tokens or not documents:
        return [0.0] * len(documents)

    tokenized_documents = [
        tokenize(document)
        for document in documents
    ]

    document_count = len(tokenized_documents)

    document_lengths = [
        len(tokens)
        for tokens in tokenized_documents
    ]

    average_length = (
        sum(document_lengths) / document_count
        if document_count
        else 0
    )

    if average_length == 0:
        return [0.0] * document_count

    document_frequencies = Counter()

    for tokens in tokenized_documents:
        document_frequencies.update(set(tokens))

    scores = []

    for tokens, document_length in zip(
        tokenized_documents,
        document_lengths
    ):
        term_frequencies = Counter(tokens)
        score = 0.0

        for term in query_tokens:
            frequency = term_frequencies.get(term, 0)

            if frequency == 0:
                continue

            doc_frequency = document_frequencies[term]

            inverse_document_frequency = math.log(
                1 + (
                    document_count - doc_frequency + 0.5
                ) / (
                    doc_frequency + 0.5
                )
            )

            denominator = frequency + k1 * (
                1 - b + b * document_length / average_length
            )

            score += inverse_document_frequency * (
                frequency * (k1 + 1)
            ) / denominator

        scores.append(score)

    return scores




def extract_definition_concept(question: str) -> list[str]:
    """
    Extract the concept being defined from common
    definition-style questions.
    """

    question = question.lower().strip()

    prefixes = [
        r"what\s+is\s+the\s+definition\s+of",
        r"what\s+are\s+the\s+definitions\s+of",
        r"definition\s+of",
        r"define",
        r"what\s+is",
        r"what\s+are",
        r"explain\s+what\s+is",
        r"explain\s+what\s+are"
    ]

    concept = question

    for prefix in prefixes:
        match = re.match(
            rf"^{prefix}\s+(?:(?:a|an|the)\s+)?(.+?)\s*[?.!]*$",
            question
        )

        if match:
            concept = match.group(1)
            break

    # Remove common answer-format instructions.
    concept = re.sub(
        r"\s+(?:in\s+one\s+(?:line|sentence)|briefly|in\s+detail)$",
        "",
        concept
    )

    return tokenize(concept)



def has_direct_definition(
    text: str,
    concept_tokens: list[str]
) -> bool:
    if not concept_tokens:
        return False

    normalized_text = re.sub(r"\s+", " ", text.lower()).strip()
    sentences = re.split(r"(?<=[.!?])\s+", normalized_text)

    concept = r"\s+".join(
        re.escape(token) for token in concept_tokens
    )

    definition_pattern = re.compile(
        rf"^\s*(?:a|an|the)?\s*"
        rf"{concept}\b"
        # Allow a short parenthetical between the concept and predicate.
        rf"(?:\s*,\s*[^.!?]{{1,100}},)?"
        rf"\s+(?:"
        rf"is\s+defined\s+as|"
        rf"are\s+defined\s+as|"
        rf"refers\s+to|"
        rf"represents|"
        rf"means|"
        rf"is\s+(?:a|an|the)\s+|"
        rf"are\s+(?:a|an|the)\s+"
        rf")",
        re.IGNORECASE
    )

    for sentence in sentences:
        if definition_pattern.search(sentence.strip()):
            return True

    return False


# ========================================
# 3. RECIPROCAL RANK FUSION
# ========================================



def rerank_candidates(
    question: str,
    candidates: list[dict]
) -> list[dict]:
    """
    Combine semantic and lexical ranking.

    Apply a definition bonus only when a candidate
    contains a direct definition of the requested concept.
    """

    if len(candidates) <= 1:
        return candidates

    documents = [
        item["text"]
        for item in candidates
    ]

    bm25_scores = calculate_bm25_scores(
        question,
        documents
    )

    semantic_ranking = sorted(
        range(len(candidates)),
        key=lambda index: candidates[index]["distance"]
    )

    lexical_ranking = sorted(
        range(len(candidates)),
        key=lambda index: bm25_scores[index],
        reverse=True
    )

    semantic_ranks = {
        index: rank
        for rank, index in enumerate(semantic_ranking, start=1)
    }

    lexical_ranks = {
        index: rank
        for rank, index in enumerate(lexical_ranking, start=1)
    }

    concept_tokens = extract_definition_concept(question)

    definition_question = bool(concept_tokens)

    for index, candidate in enumerate(candidates):
        semantic_rank = semantic_ranks[index]
        lexical_rank = lexical_ranks[index]

        rrf_score = (
            1 / (RRF_K + semantic_rank)
            + 1 / (RRF_K + lexical_rank)
        )

        definition_bonus = 0.0

        if definition_question:
            if has_direct_definition(
                candidate["text"],
                concept_tokens
            ):
                definition_bonus = 0.02

        candidate["bm25_score"] = bm25_scores[index]
        candidate["semantic_rank"] = semantic_rank
        candidate["lexical_rank"] = lexical_rank
        candidate["definition_bonus"] = definition_bonus
        candidate["rrf_score"] = rrf_score + definition_bonus

    return sorted(
        candidates,
        key=lambda item: item["rrf_score"],
        reverse=True
    )



# ========================================
# 4. STORE CHUNKS
# ========================================

def store_chunks(
    chunks: list[str],
    embeddings: list[list[float]],
    course: str,
    lecture: str | None = None,
    source_type: str = "lecture",
    source_name: str | None = None,
    start_index: int = 0,
    replace_source: bool = True
):
    if len(chunks) != len(embeddings):
        raise ValueError(
            "Chunks and embeddings must have the same length"
        )

    if not chunks:
        raise ValueError("No chunks provided")

    if not course.strip():
        raise ValueError("Course cannot be empty")

    if source_type not in ["lecture", "reference", "section"]:
        raise ValueError("source_type must be 'lecture', 'reference', or 'section'")

    if lecture is not None and not lecture.strip():
        raise ValueError("Lecture cannot be empty")

    if source_type == "lecture" and lecture is None:
        raise ValueError(
            "Lecture name is required for lecture sources"
        )

    if source_type == "reference" and not source_name:
        raise ValueError(
            "Source name is required for reference sources"
        )

    if source_name is None:
        source_name = lecture

    if not source_name or not source_name.strip():
        raise ValueError("Source name cannot be empty")

    if start_index < 0:
        raise ValueError("start_index cannot be negative")

    if replace_source:
        collection.delete(
            where={
                "$and": [
                    {"course": {"$eq": course}},
                    {"source_type": {"$eq": source_type}},
                    {"source_name": {"$eq": source_name}}
                ]
            }
        )

    chunk_indices = [
        start_index + index
        for index in range(len(chunks))
    ]

    ids = [
        hashlib.sha256(
            f"{course}|{source_type}|{source_name}|{index}".encode()
        ).hexdigest()
        for index in chunk_indices
    ]

    metadatas = [
        {
            "course": course,
            "source_type": source_type,
            "source_name": source_name,
            "lecture": lecture or "",
            "chunk_index": index
        }
        for index in chunk_indices
    ]

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )


# ========================================
# 5. SEARCH CHUNKS
# ========================================

def search_chunks(
    question: str,
    course: str,
    lecture: str | None = None,
    n_results: int = 3,
    source_type: str | None = None
) -> list[dict]:

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty")

    if not isinstance(course, str) or not course.strip():
        raise ValueError("Course cannot be empty")

    if n_results <= 0:
        raise ValueError("n_results must be greater than zero")

    if lecture is not None and not lecture.strip():
        raise ValueError("Lecture cannot be empty")

    if source_type is not None and source_type not in [
    "lecture",
    "reference",
    "section"
]:
        raise ValueError(
        "source_type must be 'lecture', 'reference', or 'section'"
    )

    if collection.count() == 0:
        return []

    # Build metadata filters.
    conditions = [
        {"course": {"$eq": course}}
    ]

    if lecture is not None:
        conditions.append(
            {"lecture": {"$eq": lecture}}
        )

    if source_type is not None:
        conditions.append(
            {"source_type": {"$eq": source_type}}
        )

    filters = (
        conditions[0]
        if len(conditions) == 1
        else {"$and": conditions}
    )

    # Embed the question once.
    question_embedding = create_embeddings([question])

    # Retrieve a larger candidate pool.
    candidate_count = min(
        max(n_results * CANDIDATE_MULTIPLIER, MIN_CANDIDATES),
        MAX_CANDIDATES
    )

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=candidate_count,
        where=filters,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    documents = results["documents"][0] or []
    metadatas = results["metadatas"][0] or []
    distances = results["distances"][0] or []

    candidates = []

    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances
    ):
        candidates.append({
            "text": document,
            "metadata": metadata,
            "distance": distance
        })

    # Combine semantic and lexical rankings.
    ranked_candidates = rerank_candidates(
        question=question,
        candidates=candidates
    )

    # Return only the requested number of final results.
    return ranked_candidates[:n_results]


# ========================================
# 6. COLLECTION INFORMATION
# ========================================

def get_collection_count():
    return collection.count()
