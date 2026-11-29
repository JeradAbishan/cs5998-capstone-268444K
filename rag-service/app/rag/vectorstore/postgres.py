import json
from collections import Counter

import numpy as np

from app.db.connection import connect
from app.rag.ingestion.chunking import passages, terms


def vector(values):
    return json.dumps(np.asarray(values).tolist(), allow_nan=False)


FIELDS = """p.id, s.source_id, s.title, s.section, p.ordinal, p.body"""
JOIN = "legal_passages p JOIN legal_sections s ON p.section_id = s.id"
BM25 = f"""
    WITH corpus AS (
        SELECT count(*) AS n, avg(length) AS avg_len FROM legal_passages
    ), hits AS (
        SELECT passage_id, frequency, count(*) OVER (PARTITION BY term) AS df
        FROM legal_terms WHERE term = ANY(%s::text[])
    )
    SELECT {FIELDS} FROM {JOIN} JOIN hits h ON h.passage_id = p.id
    CROSS JOIN corpus c GROUP BY p.id, s.id
    ORDER BY sum(ln(1 + (c.n - h.df + 0.5) / (h.df + 0.5)) *
        h.frequency * 2.2 / (h.frequency + 1.2 *
        (0.25 + 0.75 * p.length / nullif(c.avg_len, 0)))) DESC, p.id
    LIMIT %s
"""
DENSE = f"SELECT {FIELDS} FROM {JOIN} ORDER BY p.embedding <=> %s::vector, p.id LIMIT %s"
HIERARCHICAL = f"""
    WITH parents AS (
        SELECT id FROM legal_sections ORDER BY embedding <=> %s::vector, id LIMIT 3
    )
    SELECT {FIELDS} FROM {JOIN} WHERE s.id IN (SELECT id FROM parents)
    ORDER BY p.embedding <=> %s::vector, p.id LIMIT %s
"""


def fuse(*rankings):
    scores = Counter()
    rows = {}
    for ranking in rankings:
        for rank, row in enumerate(ranking, start=1):
            key = row["id"]
            scores[key] += 1 / (60 + rank)
            rows[key] = row
    return [rows[key] for key in sorted(scores, key=lambda key: (-scores[key], key))]


class Store:
    def __init__(self, dsn):
        self.dsn = dsn

    def documents(self):
        with connect(self.dsn) as db:
            return db.execute(
                """SELECT s.source_id, min(s.title) AS title,
                          count(DISTINCT s.id) AS sections, count(p.id) AS passages
                   FROM legal_sections s LEFT JOIN legal_passages p ON p.section_id = s.id
                   GROUP BY s.source_id ORDER BY lower(min(s.title)), s.source_id"""
            ).fetchall()

    def replace(self, source_id, document, embed):
        sections = []
        for section in document.sections:
            texts = list(passages(section.text))
            vectors = embed([f"{document.title}\n{section.heading}\n{text}" for text in texts])
            sections.append((section.heading, texts, vectors))
        with connect(self.dsn) as db:
            # Serialize replacement of the same source, including its first insert.
            db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (source_id,))
            db.execute("DELETE FROM legal_sections WHERE source_id = %s", (source_id,))
            for heading, texts, vectors in sections:
                section_id = db.execute(
                    """INSERT INTO legal_sections (source_id,title,section,embedding)
                       VALUES (%s,%s,%s,%s::vector) RETURNING id""",
                    (source_id, document.title, heading, vector(np.mean(vectors, axis=0))),
                ).fetchone()["id"]
                for ordinal, (body, embedding) in enumerate(zip(texts, vectors, strict=True), 1):
                    counts = Counter(terms(f"{document.title} {heading} {body}"))
                    passage_id = db.execute(
                        """INSERT INTO legal_passages (section_id,ordinal,body,length,embedding)
                           VALUES (%s,%s,%s,%s,%s::vector) RETURNING id""",
                        (section_id, ordinal, body, counts.total(), vector(embedding)),
                    ).fetchone()["id"]
                    with db.cursor() as cursor:
                        cursor.executemany(
                            "INSERT INTO legal_terms (passage_id,term,frequency) VALUES (%s,%s,%s)",
                            [(passage_id, term, count) for term, count in counts.items()],
                        )
        return sum(len(texts) for _, texts, _ in sections)

    def search(self, route, question, query_vector, limit=16):
        if route not in ("BM25", "Dense", "Hybrid", "Hierarchical"):
            raise ValueError(f"Unknown retrieval strategy: {route}")
        embedding = None if route == "BM25" else vector(query_vector())
        with connect(self.dsn) as db:
            db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            if route in ("BM25", "Hybrid"):
                lexical = db.execute(BM25, (terms(question), limit)).fetchall()
                if route == "BM25":
                    return lexical
            if route == "Hierarchical":
                return db.execute(HIERARCHICAL, (embedding, embedding, limit)).fetchall()
            dense = db.execute(DENSE, (embedding, limit)).fetchall()
            return fuse(lexical, dense)[:limit] if route == "Hybrid" else dense
