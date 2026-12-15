from src.multimodal_catalog import OmniTraceLakehouse, MultimodalArtifact

def test_idempotent_hash_deduplication_saves_embedding_compute(tmp_path):
    lh = OmniTraceLakehouse(db_path=str(tmp_path / "omni.duckdb"))
    a1 = MultimodalArtifact(artifact_id="A1", modality="telemetry_log", raw_content="Spark executor OOM on partition 9", clearance_level=2, department="DataEng")
    a2 = MultimodalArtifact(artifact_id="A2", modality="telemetry_log", raw_content="Spark executor OOM on partition 9", clearance_level=2, department="DataEng")

    stats = lh.ingest_artifacts([a1, a2])
    assert stats == {"inserted": 1, "skipped_duplicates": 1}
    assert lh.embedding_compute_calls == 1

def test_rbac_security_trimming_blocks_restricted_records(tmp_path):
    lh = OmniTraceLakehouse(db_path=str(tmp_path / "omni_sec.duckdb"))
    items = [
        MultimodalArtifact(artifact_id="SEC-99", modality="clinical_note", raw_content="Proprietary protein assay formula XYZ", clearance_level=3, department="BioR&D"),
        MultimodalArtifact(artifact_id="PUB-01", modality="clinical_note", raw_content="Public assay calibration guide", clearance_level=1, department="Support"),
    ]
    lh.ingest_artifacts(items)

    low_priv_results = lh.secure_semantic_query("Proprietary protein assay formula XYZ", user_clearance=1)
    assert all(r["artifact_id"] != "SEC-99" for r in low_priv_results)
    assert len(low_priv_results) == 1

    high_priv_results = lh.secure_semantic_query("Proprietary protein assay formula XYZ", user_clearance=3)
    assert high_priv_results[0]["artifact_id"] == "SEC-99"
