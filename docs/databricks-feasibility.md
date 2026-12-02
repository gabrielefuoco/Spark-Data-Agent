# Databricks Free Edition — feasibility checks (ticket 01)

**Date**: 2026-12-02 · **Workspace**: `dbc-a4f5392d-ce28.cloud.databricks.com` · **Runtime**: Spark
4.2.0, serverless · **Cost**: 0,00 €

Three questions decided whether the deploy costs a day or a week. Each was answered by running code,
not by reading the documentation — one of the three answers contradicts the docs.

Method: a single throwaway Asset Bundle (`.scratch/databricks-run/spike/`) with one serverless task
(`environment_key` + `spec.client: "2"`), synthesising its own `<INDIVIDUAL><WRITING>…` documents into
a Unity Catalog Volume inside the run, so no corpus was copied anywhere. Every probe is wrapped: a
"no" is recorded as an error message instead of failing the run, because the error message *is* the
evidence.

```bash
databricks current-user me
databricks bundle validate && databricks bundle deploy && databricks bundle run spike
databricks jobs get-run-output <task_run_id>
```

## Q1 — Can a Personal Access Token be created and used by the CLI?

**Yes.** *Settings → Developer → Access tokens → Generate* offers a name, a lifetime in days and a
scope type (BI Tools / Other APIs); the token authenticates the CLI immediately
(`current-user me` → `gabriele.fuoco99@gmail.com`). Maximum lifetime was not probed: no "non
verificato" is needed for the decision, since «CI/CD» is now a word this project may use. The token
used here was scoped `all-apis`; a scoped token would need `workspace`, `files`, `jobs`,
`unity-catalog` and `sql`.

## Q2 — Does `from_xml` work on a column of `read.text(wholetext=True)`?

**Yes, but only with a struct or variant schema — an array schema is rejected.** Two working forms:

```python
# form 1: root struct, children as a nested array (the only way to get many rows per file)
F.from_xml("value", "struct<WRITING:array<struct<TITLE:string,DATE:string,INFO:string,TEXT:string>>>")
# form 2: rowTag, one struct per document
F.from_xml("value", WRITING_SCHEMA, {"rowTag": "WRITING"})
```

```
F.from_xml("value", "array<struct<…>>", {"rowTag": "WRITING"})
→ DATATYPE_MISMATCH.INVALID_XML_SCHEMA: Input schema "ARRAY<STRUCT<…>>" must be a struct or a variant
```

`_metadata.file_path` works and yields `/Volumes/workspace/spike/raw/xml/subject000_1.xml`.

**The larger finding: `spark.read.format("xml")` also works on serverless.** `com.databricks.spark.xml`
ships inside the Databricks Runtime, so "no JARs on serverless" applies to *user-supplied* JARs, not to
the bundled reader. The read below returned the same 6 rows from 3 files as `from_xml`:

```python
spark.read.format("xml").option("rowTag", "WRITING").option("wholetext", True).load(f"{path}/*.xml")
```

This changes ticket 02: the local `spark-xml` ingestion is portable as-is, and no Python XML rewrite
is forced.

## Q3 — Is `mapInPandas` available?

**Yes.** A pandas UDF parsing each document with `xml.etree.ElementTree` returned one row per file.
So the pure-Python path is available too — but it is now a choice, not a necessity.

## Constraints confirmed by the run

| Probe | Result |
|---|---|
| `.rdd` | `PySparkNotImplementedError: [NOT_IMPLEMENTED] rdd is not implemented` |
| `input_file_name()` | `UC_COMMAND_NOT_SUPPORTED … use _metadata.file_path instead` |
| `spark.conf.get("spark.databricks.clusterUsageTags.clusterName")` | raises `CONFIG_NOT_AVAILABLE`, does **not** return the default — `conf.get(key, None)` is unsafe here |
| POSIX write to `/Volumes/…` | works: volumes are FUSE-mounted, so a Python task needs no `dbutils` |
| `workspace.host` in `databricks.yml` | `Variable interpolation is not supported for fields that configure authentication` — host and token come from the environment only |

## What this means for ticket 02

Branch A becomes «`spark-xml`, as in local mode», with one line changed: `input_file_name()` →
`F.col("_metadata.file_path")`. The Parquet fallback stays as insurance, but the XML branch is no
longer a rewrite, and the ADR must record the corrected premise instead of the documented one.
