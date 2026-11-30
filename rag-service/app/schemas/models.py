from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

Route = Literal["BM25", "Dense", "Hybrid", "Hierarchical"]
Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class Section(BaseModel):
    heading: Label
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200000)]


class Document(BaseModel):
    title: Label
    sections: list[Section] = Field(min_length=1, max_length=250)


class DocumentSummary(BaseModel):
    source_id: str
    title: str
    sections: int
    passages: int


class Prediction(BaseModel):
    route: Route


class Source(BaseModel):
    id: int
    source_id: str
    title: str
    section: str
    ordinal: int
    body: str
    score: float


class Answer(Prediction):
    probabilities: dict[Route, float]
    retrieval_ms: int
    retrieved_count: int
    attempted: list[Route]
    abstained: bool
    fallback: bool = False
    answer: str
    sources: list[Source]
