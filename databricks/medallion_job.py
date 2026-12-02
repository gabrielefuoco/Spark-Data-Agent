"""Medallion pipeline for Databricks Free Edition (serverless).

A port of the local lakehouse: raw eRISK XML -> ``bronze_posts`` -> ``silver_posts``
+ ``quarantine_posts`` -> ``gold_subject_stats``, as Delta tables in Unity Catalog.

Deliberately self-contained rather than importing ``src.lakehouse``: a serverless job
cannot install the repository package without building and staging a wheel, and
``sys.path`` games through a Volume are worse than the duplication. The column names,
the rejection reasons and the order of the validation checks are kept identical to
``src/lakehouse/bronze.py`` and ``src/lakehouse/silver.py`` so the two cannot drift
silently in behaviour, only in packaging.

Two things the local code does that this cannot, because serverless forbids them:

* ``input_file_name()`` -> ``_metadata.file_path`` (Unity Catalog rejects the former);
* the Pandera contract pass -> the same row predicates, inlined. Pandera is an extra
  dependency for a check whose four predicates are already in the rejection chain,
  so no ``contract_violation:`` reason is ever produced here.

The invariant ``bronze == silver + quarantine`` is asserted **before** Gold is
written: a failure after publication leaves a wrong table visible to readers.
"""

from __future__ import annotations

import argparse
import json
import os
from functools import reduce
from typing import Any

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StringType, StructField, StructType

RAW_POST_XML_SCHEMA = StructType(
    [
        StructField("TITLE", StringType(), True),
        StructField("DATE", StringType(), True),
        StructField("INFO", StringType(), True),
        StructField("TEXT", StringType(), True),
    ]
)

SUBJECT_LABEL_SCHEMA = StructType(
    [
        StructField("subject_id", StringType(), True),
        StructField("label", IntegerType(), True),
    ]
)

_SUBJECT_ID_REGEX = r"(?:^|/)(subject[A-Za-z0-9]+?)(?:_\d+)?\.xml$"

REASON_MISSING_SUBJECT_ID = "missing_subject_id"
REASON_MALFORMED_DATE = "malformed_date"
REASON_NULL_OR_BLANK_TEXT = "null_or_blank_text"
REASON_ORPHAN_SUBJECT_ID = "orphan_subject_id"
REASON_DUPLICATE_POST = "duplicate_post"

SILVER_COLUMNS = (
    "subject_id",
    "title",
    "text",
    "info",
    "date",
    "year",
    "label",
    "_source_file",
    "_ingested_at",
    "_row_hash",
)

QUARANTINE_COLUMNS = (
    "subject_id",
    "title",
    "raw_date",
    "info",
    "text",
    "label",
    "_source_file",
    "_ingested_at",
    "_row_hash",
    "_rejection_reason",
)


def _row_hash_expr(columns: tuple[str, ...]) -> F.Column:
    """Coalesce nulls before concat_ws so missing fields cannot shift delimiters."""
    normalized = [F.coalesce(F.col(name).cast(StringType()), F.lit("")) for name in columns]
    return F.sha2(F.concat_ws("||", *normalized), 256)


def _clean_text_expr(column_name: str) -> F.Column:
    return F.regexp_replace(F.trim(F.col(column_name)), r"\s+", " ")


def _xml_directories(posts_dir: str) -> list[str]:
    """Directories holding XML files, found on the FUSE mount.

    ``spark-xml`` accepts a single path and ignores the ``paths`` option that Spark
    sets for a list of paths, so the corpus is read per directory and unioned. This
    mirrors ``_resolve_xml_inputs`` in the local bronze layer.
    """
    if not os.path.isdir(posts_dir):
        raise FileNotFoundError(f"raw posts directory not found: {posts_dir}")
    found = sorted(
        root
        for root, _dirs, files in os.walk(posts_dir)
        if any(name.endswith(".xml") for name in files)
    )
    if not found:
        raise FileNotFoundError(f"no XML files under {posts_dir}")
    return found


def read_raw_xml(posts_dir: str) -> DataFrame:
    """Read the raw posts, one read per directory, unioned by name."""

    def read_one(directory: str) -> DataFrame:
        return (
            spark.read.format("xml")
            .option("rootTag", "INDIVIDUAL")
            .option("rowTag", "WRITING")
            .schema(RAW_POST_XML_SCHEMA)
            .load(f"{directory}/*.xml")
        )

    return reduce(DataFrame.unionByName, (read_one(d) for d in _xml_directories(posts_dir)))


def build_bronze(raw_df: DataFrame) -> DataFrame:
    """Bronze: immutable ingestion with lineage and a stable row hash."""
    with_source = raw_df.withColumn("_source_file", F.col("_metadata.file_path"))
    extracted_id = F.regexp_extract(F.col("_source_file"), _SUBJECT_ID_REGEX, 1)

    return with_source.select(
        F.when(F.length(extracted_id) > 0, extracted_id)
        .otherwise(F.lit(None).cast(StringType()))
        .alias("subject_id"),
        F.col("TITLE").alias("title"),
        F.col("DATE").alias("date"),
        F.col("INFO").alias("info"),
        F.col("TEXT").alias("text"),
        F.col("_source_file"),
        F.current_timestamp().alias("_ingested_at"),
    ).withColumn("_row_hash", _row_hash_expr(("subject_id", "title", "date", "info", "text")))


def read_subject_labels(labels_path: str) -> DataFrame:
    """Ground-truth labels, deduplicated exactly as ``_deduplicate_subjects`` does."""
    raw = spark.read.csv(labels_path, sep="\t", header=False, schema=SUBJECT_LABEL_SCHEMA)

    valid = raw.filter(
        F.col("subject_id").isNotNull()
        & (F.length(F.trim(F.col("subject_id"))) > 0)
        & F.col("label").isin(0, 1)
    ).withColumn("subject_id", F.trim(F.col("subject_id")))

    window = Window.partitionBy("subject_id").orderBy(F.col("label").asc())
    return (
        valid.withColumn("_rank", F.row_number().over(window))
        .filter(F.col("_rank") == 1)
        .select("subject_id", F.col("label").cast(IntegerType()).alias("label"))
    )


def build_silver(bronze_df: DataFrame, labels_df: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Silver: validated, deduplicated posts; everything else to dead-letter."""
    normalized_posts = bronze_df.select(
        F.when(F.length(F.trim(F.col("subject_id"))) > 0, F.trim(F.col("subject_id")))
        .otherwise(F.lit(None).cast(StringType()))
        .alias("subject_id"),
        _clean_text_expr("title").alias("title"),
        F.col("date").alias("raw_date"),
        # try_to_timestamp, not to_timestamp: ANSI mode is ON by default on DBR 4.2, so
        # to_timestamp() raises on 'not-a-valid-date' instead of returning NULL, which
        # would make the malformed_date quarantine branch unreachable and abort the job.
        F.try_to_timestamp(F.trim(F.col("date")), F.lit("yyyy-MM-dd HH:mm:ss")).alias("date"),
        _clean_text_expr("info").alias("info"),
        _clean_text_expr("text").alias("text"),
        F.col("_source_file"),
        F.col("_ingested_at"),
        F.col("_row_hash"),
    )

    joined = normalized_posts.join(F.broadcast(labels_df), on="subject_id", how="left")

    validation_error = (
        F.when(F.col("subject_id").isNull(), F.lit(REASON_MISSING_SUBJECT_ID))
        .when(F.col("date").isNull(), F.lit(REASON_MALFORMED_DATE))
        .when(
            F.col("text").isNull() | (F.length(F.col("text")) == 0),
            F.lit(REASON_NULL_OR_BLANK_TEXT),
        )
        .when(F.col("label").isNull() | ~F.col("label").isin(0, 1), F.lit(REASON_ORPHAN_SUBJECT_ID))
        .otherwise(F.lit(None).cast(StringType()))
    )

    dedup_window = Window.partitionBy("subject_id", "date", "_row_hash").orderBy(
        F.col("_ingested_at").asc_nulls_last(),
        F.col("_source_file").asc_nulls_last(),
    )
    dedup_rank = F.when(validation_error.isNull(), F.row_number().over(dedup_window)).otherwise(
        F.lit(1)
    )

    classified = (
        joined.withColumn("_validation_error", validation_error)
        .withColumn("_dedup_rank", dedup_rank)
        .withColumn(
            "_rejection_reason",
            F.coalesce(
                F.col("_validation_error"),
                F.when(F.col("_dedup_rank") > 1, F.lit(REASON_DUPLICATE_POST)),
            ),
        )
    )

    silver_df = (
        classified.filter(F.col("_rejection_reason").isNull())
        .withColumn("year", F.year("date").cast(IntegerType()))
        .withColumn("label", F.col("label").cast(IntegerType()))
        .select(*SILVER_COLUMNS)
    )

    quarantine_df = classified.filter(F.col("_rejection_reason").isNotNull()).select(
        *QUARANTINE_COLUMNS
    )
    return silver_df, quarantine_df


def build_gold(silver_df: DataFrame) -> DataFrame:
    """Gold: one row per subject, the aggregate a reader can sanity-check by eye."""
    return silver_df.groupBy("subject_id", "label").agg(
        F.count("*").alias("n_posts"),
        F.min("date").alias("first_post_at"),
        F.max("date").alias("last_post_at"),
        F.countDistinct(F.to_date("date")).alias("n_active_days"),
        F.round(F.avg(F.length("text")), 2).alias("avg_text_chars"),
        F.round(F.avg(F.length("title")), 2).alias("avg_title_chars"),
        F.countDistinct("_source_file").alias("n_source_files"),
    )


def write_delta(df: DataFrame, table: str, *, partition_by: tuple[str, ...] = ()) -> None:
    """Overwrite a managed Delta table. A closed corpus makes atomic overwrite honest."""
    writer = df.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
    if partition_by:
        writer = writer.partitionBy(*partition_by)
    writer.saveAsTable(table)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", default="workspace")
    parser.add_argument("--schema", default="medallion")
    parser.add_argument("--raw-path", default="/Volumes/workspace/medallion/raw")
    parser.add_argument("--labels-file", default="risk-golden-truth-test.txt")
    parser.add_argument("--posts-subdir", default="posts")
    args = parser.parse_args()

    prefix = f"{args.catalog}.{args.schema}"
    posts_dir = f"{args.raw_path.rstrip('/')}/{args.posts_subdir}"
    labels_path = f"{args.raw_path.rstrip('/')}/labels/{args.labels_file}"

    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {prefix}")

    # No cache()/persist() anywhere: serverless rejects PERSIST TABLE
    # (NOT_SUPPORTED_WITH_SERVERLESS). The corpus is small enough that the counts can
    # simply be read back from the written tables, which also makes every number in the
    # summary a statement about what was actually stored, not about a lazy plan.
    write_delta(build_bronze(read_raw_xml(posts_dir)), f"{prefix}.bronze_posts")
    bronze_count = spark.table(f"{prefix}.bronze_posts").count()

    silver_df, quarantine_df = build_silver(
        spark.table(f"{prefix}.bronze_posts"), read_subject_labels(labels_path)
    )
    write_delta(silver_df, f"{prefix}.silver_posts", partition_by=("label", "year"))
    write_delta(quarantine_df, f"{prefix}.quarantine_posts")

    silver_count = spark.table(f"{prefix}.silver_posts").count()
    quarantine_count = spark.table(f"{prefix}.quarantine_posts").count()

    # The invariant is checked before Gold is published, not after.
    if bronze_count != silver_count + quarantine_count:
        raise AssertionError(
            "invariant bronze == silver + quarantine violated: "
            f"{bronze_count} != {silver_count} + {quarantine_count}"
        )

    write_delta(build_gold(spark.table(f"{prefix}.silver_posts")), f"{prefix}.gold_subject_stats")

    reasons = {
        row["_rejection_reason"]: row["n"]
        for row in spark.table(f"{prefix}.quarantine_posts")
        .groupBy("_rejection_reason")
        .count()
        .withColumnRenamed("count", "n")
        .collect()
    }

    summary: dict[str, Any] = {
        "catalog": args.catalog,
        "schema": args.schema,
        "posts_dir": posts_dir,
        "bronze_posts": bronze_count,
        "silver_posts": silver_count,
        "quarantine_posts": quarantine_count,
        "gold_subject_stats": spark.table(f"{prefix}.gold_subject_stats").count(),
        "invariant_holds": bronze_count == silver_count + quarantine_count,
        "quarantine_reasons": reasons,
        "spark_version": spark.version,
    }
    print("MEDALLION_SUMMARY_JSON:" + json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    # Not `sys.exit(main())`: the serverless runner exec()s this file inside IPython, so
    # SystemExit is reported as a failure even with code 0.
    main()
