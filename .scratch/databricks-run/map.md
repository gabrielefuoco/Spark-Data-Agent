# Map: eseguire la pipeline Spark su Databricks

## Destination

La pipeline Medallion gira anche su **Databricks Free Edition**, su un sottoinsieme del corpus, con
storage su Unity Catalog Volumes e ingestione XML portata in Python (i JAR non sono ammessi nei
notebook serverless). Documentata in `docs/databricks.md` e citata nel README e nel CV.

## Decisions so far

- Databricks Free Edition (la Community Edition non esiste più dal 2026): è il nome che i recruiter
  cercano ed è gratis.
- Sottoinsieme del corpus, non i 544.447 record.
- Storage: Unity Catalog Volumes accanto a locale e `s3a://`.
- L'agente LangGraph resta fuori dal primo taglio.

## Not yet specified

- Formato del notebook (`.ipynb` versionato o script con `%run`).
- Job schedulato o esecuzione manuale.
- Se Databricks Apps per l'agente valga la pena.
- Quale sottoinsieme esatto del corpus.

## Out of scope

- Cluster multi-nodo, tuning, benchmark: il serverless non lo permette.
- Kubernetes, Terraform, CI/CD verso Databricks.
- L'intero corpus (eventualmente GCP Dataproc).
- Sostituire MinIO nel percorso locale.

## Spec

[`spec.md`](spec.md) — i ticket vanno creati da qui.
