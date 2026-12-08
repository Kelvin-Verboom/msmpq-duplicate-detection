"""Small dataclass for product listings with source data and derived attributes."""
from dataclasses import dataclass

@dataclass
class Listing:
    model_ID: str   # Stays hidden for duplicated detection and is explicitly used for evaluation.
    shop: str
    title: str
    features: dict[str, str]
    brand: str | None = None

