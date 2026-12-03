
import re


PAGE_MARKER_PATTERN = re.compile(
    r"(?m)^--- PAGE (\d+) ---[ \t]*$"
)


def _split_content(
    text: str,
    chunk_size: int,
    chunk_overlap: int
) -> list[str]:
    """
    Split content into overlapping chunks.

    Prefer paragraph and line boundaries instead of cutting
    text at arbitrary positions whenever possible.
    """

    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(start + chunk_size, text_length)

        if end < text_length:

            # Prefer a paragraph boundary.
            min_boundary = start + int(chunk_size * 0.6)

            paragraph_boundary = text.rfind(
                "\n\n",
                min_boundary,
                end
            )

            if paragraph_boundary != -1:
                end = paragraph_boundary

            else:
                # Otherwise, prefer a line boundary.
                line_boundary = text.rfind(
                    "\n",
                    min_boundary,
                    end
                )

                if line_boundary != -1:
                    end = line_boundary

                else:
                    # Last preference: a word boundary.
                    word_boundary = text.rfind(
                        " ",
                        min_boundary,
                        end
                    )

                    if word_boundary != -1:
                        end = word_boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        # Move forward while retaining overlap.
        next_start = max(
            start + 1,
            end - chunk_overlap
        )

        # Avoid starting a chunk with unnecessary whitespace.
        while (
            next_start < text_length
            and text[next_start].isspace()
        ):
            next_start += 1

        start = next_start

    return chunks


def split_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100
) -> list[str]:
    """
    Split extracted PDF text into page-aware chunks.

    Features:
        - Preserve PDF page boundaries.
        - Keep page numbers in every related chunk.
        - Prefer paragraph and line boundaries.
        - Preserve configurable overlap.
        - Keep visual analysis associated with its page.
        - Support ordinary text without page markers.

    Args:
        text: Original extracted PDF text.
        chunk_size: Maximum content characters per chunk.
        chunk_overlap: Number of overlapping characters.

    Returns:
        A list of text chunks.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if chunk_size <= 0:
        raise ValueError(
            "chunk_size must be greater than zero"
        )

    if chunk_overlap < 0:
        raise ValueError(
            "chunk_overlap cannot be negative"
        )

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size"
        )

    text = text.strip()

    if not text:
        return []

    page_matches = list(
        PAGE_MARKER_PATTERN.finditer(text)
    )

    # If the input has no PDF page markers,
    # use the same improved splitter on the full text.
    if not page_matches:
        return _split_content(
            text,
            chunk_size,
            chunk_overlap
        )

    chunks = []

    # Preserve any text appearing before the first page.
    preamble = text[:page_matches[0].start()].strip()

    if preamble:
        chunks.extend(
            _split_content(
                preamble,
                chunk_size,
                chunk_overlap
            )
        )

    # Process every page independently.
    for index, match in enumerate(page_matches):

        page_number = match.group(1)

        content_start = match.end()

        if index + 1 < len(page_matches):
            content_end = page_matches[index + 1].start()
        else:
            content_end = len(text)

        page_content = text[
            content_start:content_end
        ].strip()

        if not page_content:
            continue

        page_chunks = _split_content(
            page_content,
            chunk_size,
            chunk_overlap
        )

        # Repeat the page marker in every chunk so that
        # retrieval always knows the original page number.
        page_header = f"--- PAGE {page_number} ---"

        for chunk in page_chunks:
            chunks.append(
                f"{page_header}\n{chunk}"
            )

    return chunks
