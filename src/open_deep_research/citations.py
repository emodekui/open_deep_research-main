"""Extract source identifiers without absorbing surrounding prose punctuation."""

import re


REFERENCE_PATTERN = re.compile(
    r"https?://[^\\\s<>\"'`\]\)（）【】「」『』《》“”‘’，。；：！？]+|\[D\d+\]"
)


def extract_references(text: str) -> set[str]:
    """Keep URL paths, queries and attachment IDs; discard citation delimiters."""
    references = set()
    for match in REFERENCE_PATTERN.finditer(text):
        reference = match.group().rstrip(".,;:!?")
        if reference.endswith(("**", "__")):
            marker = reference[-2:]
            line_start = text.rfind("\n", 0, match.start()) + 1
            if text[line_start:match.start()].count(marker) % 2:
                reference = reference[:-2].rstrip(".,;:!?")
        references.add(reference)
    return references


def extract_urls(text: str) -> set[str]:
    """Return only the web sources from a citation-bearing text."""
    return {reference for reference in extract_references(text) if reference.startswith(("http://", "https://"))}
