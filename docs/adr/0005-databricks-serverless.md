# ADR 0005: Serverless Databricks, and the ingestion rewrite that turned out to be unnecessary

## Status

Accepted — 2026-12-02. Amends ADR 0001 (Medallion lakehouse): the lakehouse gains a second target,
not a second design.

## Context

The pipeline runs locally in a devcontainer against MinIO and local Parquet. Adding Databricks was a
CV-driven goal with a real engineering question behind it: *what changes when the same Medallion
pipeline moves onto a managed platform?* Free Edition answers it in the harshest way available —
serverless only, no cluster configuration, no RDDs, a handful of concurrent tasks.

The plan assumed the expensive part would be ingestion: "no JARs on serverless" was read as "no
`spark-xml`", so bronze would need a Python XML parser, and an ADR was reserved for that trade-off.

## Decision

Target Free Edition with a Databricks Asset Bundle and one serverless job, and **keep the same
ingestion as local mode**. The JAR restriction covers user-supplied JARs; `com.databricks.spark.xml`
ships inside the Databricks Runtime, so `spark.read.format("xml")` works and the bronze layer is
portable with one changed line (`input_file_name()` → `_metadata.file_path`).

## Consequences

- **Won**: Delta with `zstd`, row tracking and deletion vectors for free; three-level governance
  (catalog/schema/table); managed tables that need no storage path; a run reproducible from two files.
- **Lost**: `cache()`/`persist()`, RDDs, ANSI-lax date parsing, and `input_file_name()`. Don't touch
  Spark on serverless where a lazy parser is assumed.
- **Not done**: `MERGE INTO` (no natural key), scheduled runs (a closed corpus has nothing to prove),
  MLflow, Databricks Apps. The LangGraph agent stays out: outbound internet is restricted.
- **Cost of the correction**: an ADR about a rewrite nobody wrote is worth more than a rewrite
  written to satisfy a documentation claim that turned out to be false.
