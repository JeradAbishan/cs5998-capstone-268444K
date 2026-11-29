import logging
from typing import Annotated

import psycopg
from fastapi import APIRouter, HTTPException, Path as ApiPath, Request

from app.core.config import database_url
from app.rag.embeddings import encoder
from app.rag.retrieval.router import predict
from app.rag.vectorstore.postgres import Store
from app.schemas.models import Answer, Document, DocumentSummary, Prediction, Question
from app.services.questions import ask

api = APIRouter()
log = logging.getLogger(__name__)


def database():
    try:
        return Store(database_url())
    except ValueError as exc:
        raise HTTPException(503, str(exc)) from exc


@api.post("/route", response_model=Prediction)
def route(request: Question):
    return {"route": predict(request.question)}


@api.get("/documents", response_model=list[DocumentSummary])
def documents():
    try:
        return database().documents()
    except psycopg.Error as exc:
        log.exception("Document listing failed")
        raise HTTPException(503, "Document index unavailable. Check the database configuration.") from exc


@api.put("/documents/{source_id}")
def index_document(source_id: Annotated[str, ApiPath(min_length=1, max_length=200)], document: Document):
    store = database()
    try:
        count = store.replace(source_id, document, encoder.embed)
    except psycopg.Error as exc:
        log.exception("Database indexing failed")
        raise HTTPException(503, "Index unavailable. Check DATABASE_URL and the database schema.") from exc
    except OSError as exc:
        log.exception("Embedding model unavailable")
        raise HTTPException(503, "The embedding model is unavailable.") from exc
    return {"source_id": source_id, "passages": count}


@api.post("/ask", response_model=Answer)
def answer(request: Question, http: Request):
    store = database()
    try:
        return ask(request.question, store, http.app.state.threshold)
    except psycopg.Error as exc:
        log.exception("Database retrieval failed")
        raise HTTPException(503, "Index unavailable. Check DATABASE_URL and the database schema.") from exc
    except Exception as exc:
        log.exception("Retrieval or generation failed")
        raise HTTPException(503, "Model unavailable. Check local model files and Gemini configuration.") from exc
