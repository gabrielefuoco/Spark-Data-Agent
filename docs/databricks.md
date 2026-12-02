# Running the Medallion pipeline on Databricks

The local pipeline runs on **Databricks Free Edition** as well: `raw` XML → `bronze_posts` →
`silver_posts` + `quarantine_posts` → `gold_subject_stats`, as Delta tables in Unity Catalog, deployed
from a **Databricks Asset Bundle** and executed as a **serverless job**. Everything here is
reproducible from the repository; the workspace itself is disposable.

```bash
databricks bundle validate
databricks bundle deploy
databricks bundle run medallion          # prints MEDALLION_SUMMARY_JSON
```

## Execution card

| | |
|---|---|
| **Run** | 2026-12-02, `SUCCESS`, attempt 0, 35.7 s total (33.0 s of task execution) |
| **Edition** | Databricks Free Edition — serverless only, Spark 4.2.0, CLI 1.28.0 |
| **Dataset** | synthetic corpus (`scripts/generate_dev_sample.py`): 102 XML files, 100 labelled subjects |
| **Storage** | Unity Catalog Volume `/Volumes/workspace/medallion/raw` (input) + `workspace.medallion` (tables) |
| **Cost** | **0,00 €** — Free Edition, no payment method, fair-usage quota. Any whole-corpus figure would be an **unmeasured order of magnitude** |
| **Reproduced** | twice from a clean checkout by the `databricks-deploy` workflow (`workflow_dispatch`, 64 s and 58 s): identical counts, secrets masked in the log |

## What the run produced

| Table | Rows | Files | Size | Format |
|---|---|---|---|---|
| `bronze_posts` | 5 004 | 1 | 218 062 B | delta |
| `silver_posts` (partitioned by `label`, `year`) | 5 000 | 6 | 244 753 B | delta |
| `quarantine_posts` | 4 | 1 | 4 098 B | delta |
| `gold_subject_stats` | 100 | 1 | 5 151 B | delta |

`DESCRIBE HISTORY` (version 2 of the silver table) reports
`operation: CREATE OR REPLACE TABLE AS SELECT` with
`operationMetrics: {numOutputRows: 5000, numFiles: 6, numOutputBytes: 244753}` — the same numbers as
`DESCRIBE DETAIL`, and the same as the counts printed by the job, which asserted
`bronze == silver + quarantine` **before** Gold was written. `saveAsTable` produces a CTAS rather
than a plain `WRITE`; the metric is what matters and it agrees with `DESCRIBE DETAIL`.

The four quarantined posts are one of each defect, which is what the synthetic fixture plants:
`missing_subject_id`, `malformed_date`, `null_or_blank_text`, `orphan_subject_id`.

## What did not work

Six frictions, all met while getting to the green run — the first four are properties of the
platform, the last two of the CLI:

1. **`cache()`/`persist()` do not exist.** `NOT_SUPPORTED_WITH_SERVERLESS: PERSIST TABLE`. The job
   reads its counts back from the written tables instead.
2. **ANSI mode is on by default on DBR 4.2.** `to_timestamp()` **raises** on an unparsable date
   instead of returning `NULL`, so the `malformed_date` quarantine branch was unreachable and the
   first end-to-end run died. `try_to_timestamp()` fixes it and is the only reason the dead-letter
   row exists.
3. **`input_file_name()` is rejected by Unity Catalog.** `UC_COMMAND_NOT_SUPPORTED … use
   _metadata.file_path instead`. One line in `databricks/medallion_job.py`.
4. **`.rdd` is not implemented** on Spark Connect, and `spark.conf.get("spark.databricks.clusterUsageTags.…")`
   *raises* `CONFIG_NOT_AVAILABLE` rather than returning the default.
5. **`workspace.host` cannot be interpolated** in `databricks.yml`: host and token must come from
   `DATABRICKS_HOST`/`DATABRICKS_TOKEN`.
6. **`sys.exit()` fails the task.** The serverless runner `exec()`s the script inside IPython, so
   `SystemExit` is reported as a workflow error even with code 0. The file ends with a bare `main()`.

A premise was also corrected rather than obeyed: the JAR restriction applies to *user* JARs.
`spark.read.format("xml")` works, because `spark-xml` ships inside the Databricks Runtime — so the
bronze layer is the local one, not a Python rewrite. Evidence in
[`databricks-feasibility.md`](databricks-feasibility.md).

## Shutdown

Suspended on 02/12/2026 because the demonstration is complete and the repository is the source of
truth: the bundle, the job and the evidence above are committed, the workspace is a shop window that
Databricks may reclaim for inactivity. Reviving it costs one `bundle deploy`.

## Layout

```
databricks/databricks.yml        bundle: one job, one serverless environment, no cluster config
databricks/medallion_job.py      the pipeline (self-contained, ~300 lines)
.github/workflows/databricks-deploy.yml   manual deploy: validate, deploy, run, keep the run summary
docs/evidence/databricks-run-summary.json   the numbers above, machine-readable
docs/adr/0005-databricks-serverless.md      why serverless, what it costs
```

The workflow exists to make the deploy reproducible, not to run a service: it is
`workflow_dispatch`-only, because Free Edition offers no service principals and therefore no
durable credential — the PAT it uses will expire, and an expired token must not be able to turn the
commit history red. There is no test workflow yet: calling this "CI/CD" would overstate it.
