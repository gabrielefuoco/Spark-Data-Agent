"""Feasibility spike for Databricks Free Edition (ticket 01 of .scratch/databricks-run).

Answers three questions that decide the shape of the real job, in a single run:

  Q1  Can a PAT authenticate the CLI?          -> proven before this script runs.
  Q2  Does ``F.from_xml`` work on a column of ``read.text(wholetext=True)``,
      against a Unity Catalog Volume, with a nested document (rowTag)?
  Q3  Is ``mapInPandas`` available on serverless Spark Connect?

Every check is wrapped so the run exits 0 even when an answer is "no": the point of
a spike is the answer, not a green build. The last line of stdout is a single JSON
object prefixed with ``SPIKE_RESULT_JSON:`` so it can be parsed out of the run log.

Data is generated in-script on purpose: the spike must not need an upload, and the
eRISK corpus must not be copied anywhere to prove a parser works.
"""

from __future__ import annotations

import json
import traceback
import xml.etree.ElementTree as ET
from typing import Any

from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, StringType, StructField, StructType

# Shape of the real corpus: <INDIVIDUAL> with repeated <WRITING> children.
SAMPLE_XML = """<INDIVIDUAL>
  <WRITING>
    <TITLE> Thoughts about reading documentation </TITLE>
    <DATE> 2016-03-21 22:58:41 </DATE>
    <INFO> reddit post </INFO>
    <TEXT> Tried focusing on reading documentation before getting distracted. </TEXT>
  </WRITING>
  <WRITING>
    <TITLE> Quick update regarding garden project </TITLE>
    <DATE> 2015-05-21 19:35:34 </DATE>
    <INFO> reddit post </INFO>
    <TEXT> Another day dealing with garden project while trying to manage weekend hike. </TEXT>
  </WRITING>
</INDIVIDUAL>
"""

WRITING_SCHEMA = StructType(
    [
        StructField("TITLE", StringType(), True),
        StructField("DATE", StringType(), True),
        StructField("INFO", StringType(), True),
        StructField("TEXT", StringType(), True),
    ]
)

# from_xml's PySpark wrapper accepts a StructType, a Column or a DDL *string* — an
# ArrayType object is rejected with NOT_COLUMN_OR_STR_OR_STRUCT. The array case
# (rowTag matching several elements) therefore only exists as DDL text.
WRITINGS_DDL = "array<struct<TITLE:string, DATE:string, INFO:string, TEXT:string>>"

results: dict[str, Any] = {}


def check(name: str, fn) -> None:
    """Run one probe, record ok/answer/error, never raise."""
    try:
        results[name] = {"ok": True, "answer": fn()}
    except Exception as exc:  # noqa: BLE001 - the failure *is* the answer
        results[name] = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}"[:600],
            "trace": traceback.format_exc(limit=2)[-600:],
        }


def pick_catalog() -> str:
    """First catalog we can create a schema in; ``workspace`` on Free Edition."""
    cats = [r[0] for r in spark.sql("SHOW CATALOGS").collect()]
    for preferred in ("workspace", "main"):
        if preferred in cats:
            return preferred
    if not cats:
        raise RuntimeError("no catalogs visible")
    return cats[0]


def write_sample(directory: str) -> str:
    """Write the sample XML into a Volume via the POSIX/FUSE mount."""
    import os

    os.makedirs(directory, exist_ok=True)
    for i in range(3):
        with open(f"{directory}/subject{i:03d}_1.xml", "w", encoding="utf-8") as fh:
            fh.write(SAMPLE_XML)
    return directory


def q2_from_xml(path: str) -> dict[str, Any]:
    """from_xml over wholetext, nested rowTag, plus _metadata.file_path."""
    raw = spark.read.option("wholetext", True).text(f"{path}/*.xml")
    parsed = raw.select(
        F.col("_metadata.file_path").alias("source_file"),
        F.from_xml("value", WRITINGS_DDL, {"rowTag": "WRITING"}).alias("writings"),
    ).select("source_file", F.explode("writings").alias("w"))

    rows = parsed.select("source_file", "w.TITLE", "w.TEXT").collect()
    return {
        "rows": len(rows),
        "files": len({r["source_file"] for r in rows}),
        "first_title": rows[0]["TITLE"].strip() if rows else None,
        "file_path_has_volume": "/Volumes/" in (rows[0]["source_file"] if rows else ""),
    }


def q2b_xml_reader(path: str) -> dict[str, Any]:
    """The path the ticket assumed impossible: spark-xml on serverless.

    ``com.databricks.spark.xml`` ships inside the Databricks Runtime, so
    ``format("xml")`` needs no JAR upload — which is what the local bronze layer
    already uses. If this works, ticket 02's branch B is not needed at all.
    """
    df = (
        spark.read.format("xml")
        .option("rowTag", "WRITING")
        .option("wholetext", True)
        .load(f"{path}/*.xml")
        .select(F.col("_metadata.file_path").alias("source_file"), "TITLE", "TEXT")
    )
    rows = df.collect()
    return {
        "rows": len(rows),
        "files": len({r["source_file"] for r in rows}),
        "first_title": rows[0]["TITLE"].strip() if rows else None,
        "file_path_has_volume": "/Volumes/" in (rows[0]["source_file"] if rows else ""),
    }


def q2c_from_xml_root(path: str) -> dict[str, Any]:
    """from_xml with the *root* struct schema, children as a nested array.

    The direct array form is rejected (see q2_from_xml), but a struct whose field
    is an array is accepted, which is the only way to get many rows per file out
    of from_xml.
    """
    root_ddl = "struct<WRITING:array<struct<TITLE:string, DATE:string, INFO:string, TEXT:string>>>"
    raw = spark.read.option("wholetext", True).text(f"{path}/*.xml")
    parsed = raw.select(
        F.col("_metadata.file_path").alias("source_file"),
        F.from_xml("value", root_ddl).alias("doc"),
    ).select("source_file", F.explode("doc.WRITING").alias("w"))
    rows = parsed.select("source_file", "w.TITLE").collect()
    return {
        "rows": len(rows),
        "files": len({r["source_file"] for r in rows}),
        "first_title": rows[0]["TITLE"].strip() if rows else None,
    }


def q3_map_in_pandas(path: str) -> dict[str, Any]:
    """mapInPandas: pure-Python XML parsing without any JAR."""
    raw = spark.read.option("wholetext", True).text(f"{path}/*.xml")

    out_schema = StructType([StructField("first_title", StringType()), StructField("n", StringType())])

    def parse(iterator):
        import pandas as pd

        for pdf in iterator:
            out = []
            for value in pdf["value"]:
                root = ET.fromstring(value)
                writings = root.findall("WRITING")
                out.append(
                    {
                        "first_title": (writings[0].findtext("TITLE") or "").strip() if writings else "",
                        "n": str(len(writings)),
                    }
                )
            yield pd.DataFrame(out, columns=["first_title", "n"])

    rows = raw.mapInPandas(parse, schema=out_schema).collect()
    return {"rows": len(rows), "first": rows[0]["first_title"] if rows else None}


def safe_conf(key: str) -> str | None:
    """Read a Spark conf if serverless allows it.

    On serverless, reading ``spark.databricks.clusterUsageTags.*`` raises
    CONFIG_NOT_AVAILABLE rather than returning a default: a plain
    ``conf.get(key, None)`` is not safe here.
    """
    try:
        return spark.conf.get(key)
    except Exception:  # noqa: BLE001 - absence is the expected path
        return None


def main() -> None:
    results["environment"] = {
        "spark_version": spark.version,
        "catalogs": [r[0] for r in spark.sql("SHOW CATALOGS").collect()],
        "cluster_name": safe_conf("spark.databricks.clusterUsageTags.clusterName"),
    }

    catalog = pick_catalog()
    schema = "spike"
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
    spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.raw")
    volume_path = f"/Volumes/{catalog}/{schema}/raw"
    results["environment"]["target"] = f"{catalog}.{schema}"
    results["environment"]["volume"] = volume_path

    check("volume_write_fuse", lambda: write_sample(f"{volume_path}/xml"))
    check("q2_from_xml", lambda: q2_from_xml(f"{volume_path}/xml"))
    check("q2b_xml_reader", lambda: q2b_xml_reader(f"{volume_path}/xml"))
    check("q2c_from_xml_root", lambda: q2c_from_xml_root(f"{volume_path}/xml"))
    check("q3_map_in_pandas", lambda: q3_map_in_pandas(f"{volume_path}/xml"))

    # Negative probes: both are expected to fail on serverless. Recording the error
    # message is what proves the limit is the platform's, not the project's.
    check("jar_xml_reader", lambda: spark.read.format("xml").option("rowTag", "WRITING").load(
        f"{volume_path}/xml/*.xml"
    ).count())
    check("rdd_api", lambda: spark.range(3).rdd.map(lambda x: x[0]).sum())
    check("input_file_name", lambda: spark.read.text(f"{volume_path}/xml/*.xml").select(
        F.input_file_name().alias("f")
    ).limit(1).collect()[0]["f"])

    print("SPIKE_RESULT_JSON:" + json.dumps(results, indent=2, default=str))


main()
