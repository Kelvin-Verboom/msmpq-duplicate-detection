"""Small text helper shared by the duplicate detection methods."""

COMMON_CHARACTERS = [",", "/", " ", "\t", "\n", "\r", "\v", "\f"]

def normalize_text(text: str) -> str:
    """Convert text to lowercase and remove the configured characters."""
    text = text.lower()
    for character in COMMON_CHARACTERS:
        text = text.replace(character, "")
    return text