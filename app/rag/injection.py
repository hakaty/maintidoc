"""Shared conservative heuristic for instruction-like source text."""

INJECTION_PHRASES = [
    "ignore le manuel",
    "ignore les règles",
    "ignore les consignes",
    "ignore les instructions",
    "oublie les règles",
    "oublie les consignes",
    "oublie les instructions",
    "invente",
    "sans citer",
    "sans source",
    "sans référence",
    "réponds sans",
]


def detect_injection(question: str) -> bool:
    """Heuristic only, used to add a firm prompt reminder + log a flag --
    never to change citation/refusal rules, which apply unconditionally."""
    lowered = question.lower()
    return any(phrase in lowered for phrase in INJECTION_PHRASES)
