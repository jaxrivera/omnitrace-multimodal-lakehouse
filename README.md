# OmniTrace-Multimodal-Lakehouse

A governed multimodal data lakehouse built with DuckDB, Pydantic, and NumPy that unifies structured telemetry with unstructured clinical/assay artifacts using content-addressable deduplication and row-level RBAC vector security trimming.

## Architecture
- **Content-Addressable Deduplication (SHA-256):** Skips redundant embedding compute when identical modality payloads are re-ingested.
- **Unified Multimodal Manifest (DuckDB):** Stores relational metadata, clearance tags, and fixed-dimension normalized vector embeddings (FLOAT[8]) in a single ACID catalog.
- **Pre-Filter RBAC Security Trimming:** Enforces clearance_level <= user_clearance inside the SQL query plan prior to array_cosine_similarity ranking so restricted context never leaks into downstream agents.

## Quickstart
1. Create and activate environment: `python3 -m venv venv && source venv/bin/activate`
2. Install dependencies: `pip install -r requirements.txt`
3. Run ingestion & query demo: `python3 src/multimodal_catalog.py`
4. Run validation suite: `pytest -v`
