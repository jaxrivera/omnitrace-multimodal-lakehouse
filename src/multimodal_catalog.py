import hashlib
import os
from typing import Literal
import duckdb
import numpy as np
from pydantic import BaseModel, Field

class MultimodalArtifact(BaseModel):
    artifact_id: str
    modality: Literal["clinical_note", "assay_image_meta", "telemetry_log"]
    raw_content: str
    clearance_level: int = Field(ge=1, le=3)  # 1=Public, 2=Internal, 3=Restricted_R&D
    department: str

class OmniTraceLakehouse:
    def __init__(self, db_path: str = "data/omnitrace.duckdb"):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.con = duckdb.connect(db_path)
        self.embedding_compute_calls = 0
        self._init_catalog()

    def _init_catalog(self):
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS multimodal_manifest (
                content_hash VARCHAR PRIMARY KEY,
                artifact_id VARCHAR,
                modality VARCHAR,
                raw_content VARCHAR,
                clearance_level INTEGER,
                department VARCHAR,
                embedding FLOAT[8],
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

    @staticmethod
    def compute_content_hash(modality: str, raw_content: str) -> str:
        canonical = f"{modality}::{raw_content.strip()}".encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def _compute_normalized_embedding(self, text: str) -> list[float]:
        """Tracks compute invocations so tests can verify idempotent deduplication."""
        self.embedding_compute_calls += 1
        digest = hashlib.blake2b(text.lower().encode("utf-8"), digest_size=8).digest()
        vec = np.array([b / 255.0 for b in digest], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return (vec / norm).tolist() if norm > 0 else vec.tolist()

    def ingest_artifacts(self, artifacts: list[MultimodalArtifact]) -> dict:
        inserted, skipped_duplicates = 0, 0
        for item in artifacts:
            c_hash = self.compute_content_hash(item.modality, item.raw_content)
            exists = self.con.execute(
                "SELECT 1 FROM multimodal_manifest WHERE content_hash = ?", [c_hash]
            ).fetchone()

            if exists:
                skipped_duplicates += 1
                continue

            emb = self._compute_normalized_embedding(item.raw_content)
            self.con.execute("""
                INSERT INTO multimodal_manifest
                (content_hash, artifact_id, modality, raw_content, clearance_level, department, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, [
                c_hash, item.artifact_id, item.modality, item.raw_content,
                item.clearance_level, item.department, emb
            ])
            inserted += 1

        return {"inserted": inserted, "skipped_duplicates": skipped_duplicates}

    def secure_semantic_query(
        self,
        query_text: str,
        user_clearance: int,
        modality_filter: str | None = None,
        top_k: int = 3
    ) -> list[dict]:
        """Enforces row-level clearance predicates BEFORE vector cosine ranking."""
        q_vec = self._compute_normalized_embedding(query_text)
        sql = """
            SELECT
                artifact_id,
                modality,
                clearance_level,
                department,
                raw_content,
                array_cosine_similarity(embedding, ?::FLOAT[8]) AS score
            FROM multimodal_manifest
            WHERE clearance_level <= ?
        """
        params: list = [q_vec, user_clearance]

        if modality_filter:
            sql += " AND modality = ?"
            params.append(modality_filter)

        sql += " ORDER BY score DESC LIMIT ?"
        params.append(top_k)

        rows = self.con.execute(sql, params).fetchall()
        return [
            {
                "artifact_id": r[0],
                "modality": r[1],
                "clearance_level": r[2],
                "department": r[3],
                "raw_content": r[4],
                "score": float(r[5]),
            }
            for r in rows
        ]

if __name__ == "__main__":
    lakehouse = OmniTraceLakehouse()
    batch = [
        MultimodalArtifact(artifact_id="DOC-01", modality="clinical_note", raw_content="IL-6 sensitivity spike at 0.04 pg/mL", clearance_level=3, department="R&D"),
        MultimodalArtifact(artifact_id="DOC-02", modality="telemetry_log", raw_content="API batch ingestion latency 110ms", clearance_level=1, department="Platform"),
        MultimodalArtifact(artifact_id="DOC-01-DUP", modality="clinical_note", raw_content="IL-6 sensitivity spike at 0.04 pg/mL", clearance_level=3, department="R&D"),
    ]
    print("Ingestion Stats:", lakehouse.ingest_artifacts(batch))
    print("Clearance=1 Search Results:", lakehouse.secure_semantic_query("IL-6 sensitivity", user_clearance=1))
