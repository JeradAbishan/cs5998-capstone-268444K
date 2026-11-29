import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.v1.routes import api
from app.rag.retrieval.router import router


@asynccontextmanager
async def lifespan(app):
    router()
    threshold = float(os.getenv("EVIDENCE_THRESHOLD", "0.5"))
    if not 0 <= threshold <= 1:
        raise ValueError("EVIDENCE_THRESHOLD must be between 0 and 1.")
    app.state.threshold = threshold
    yield


app = FastAPI(title="Legal retrieval API", lifespan=lifespan)
app.include_router(api)
