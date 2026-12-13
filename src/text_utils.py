"""Unicode script routing and canonical business text normalization helpers."""
import re
import unicodedata

POSTAL_RE = re.compile(r"\b\d{5,6}\b")
LEGAL_SUFFIXES = {
    "pvt", "private", "limited", "ltd", "llc", "llp",
    "inc", "incorporated", "corp", "corporation",
    "co", "company", "plc", "sa", "sarl", "sas",
    "eurl", "gmbh", "ag", "opc",
}

_SCRIPT_RANGES = (
    ("devanagari", re.compile(r"[\u0900-\u097F]")),
    ("tamil", re.compile(r"[\u0B80-\u0BFF]")),
    ("telugu", re.compile(r"[\u0C00-\u0C7F]")),
    ("bengali", re.compile(r"[\u0980-\u09FF]")),
    ("kannada", re.compile(r"[\u0C80-\u0CFF]")),
    ("malayalam", re.compile(r"[\u0D00-\u0D7F]")),
    ("gurmukhi", re.compile(r"[\u0A00-\u0A7F]")),
    ("gujarati", re.compile(r"[\u0A80-\u0AFF]")),
    ("arabic_urdu", re.compile(r"[\u0600-\u06FF]")),
    ("latin", re.compile(r"[A-Za-z]")),
)


def script_group(text: str) -> str:
    """Classify the dominant script family present in a business name."""
    if not text:
        return "other"
    for name, pattern in _SCRIPT_RANGES:
        if pattern.search(text):
            return name
    return "other"


def strip_accents(text: str) -> str:
    """Decompose Unicode diacritics using NFKD normalization."""
    if not text:
        return ""
    nfkd_form = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd_form if not unicodedata.combining(c))


def clean_canonical_name(name: str) -> str:
    """Lowercase, strip accents/punctuation, and drop common legal entity suffixes."""
    if not name:
        return ""
    cleaned = strip_accents(name).lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    tokens = [t for t in cleaned.split() if t not in LEGAL_SUFFIXES]
    return " ".join(tokens)


def extract_postal(address: str) -> str:
    """Extract the first 5- or 6-digit numeric token after normalizing Unicode digits."""
    if not address:
        return ""
    clean_digits = "".join(
        str(unicodedata.digit(c)) if c.isdigit() else c for c in address
    )
    match = POSTAL_RE.search(clean_digits)
    return match.group(0) if match else ""
