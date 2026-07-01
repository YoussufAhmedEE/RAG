from dataclasses import dataclass


@dataclass
class VectorRecord:
    id: str
    vector: list[float]
    text: str
    source: str
    chunk_index: int