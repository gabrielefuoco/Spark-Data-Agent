# Map: eseguire la pipeline Spark su Databricks

## Destination

La pipeline Medallion gira anche su **Databricks Free Edition**, su un sottoinsieme del corpus, con
storage su Unity Catalog Volumes e ingestione XML senza JAR. Documentata in `docs/databricks.md` e
citata nel README e nel CV.

**Il deploy non deve restare vivo: deve restare dimostrabile.** Il workspace può sparire per
inattività e il token scade; quello che resta è ciò che è committato — bundle, job, evidenza, ADR e
la data di spegnimento.

## Decisions so far

- Databricks Free Edition (la Community Edition non esiste più dal 2026): è il nome che i recruiter
  cercano ed è gratis.
- Sottoinsieme del corpus, non i 544.447 record.
- Storage: Unity Catalog Volumes accanto a locale e `s3a://`.
- **Formato: script Python + Databricks Asset Bundle**, non notebook `.ipynb`. Il bundle è ciò che
  rende il deploy ricostruibile da chiunque, ed è l'unico artefatto che sopravvive al workspace.
- **Esecuzione: `databricks bundle run`**, non un job schedulato. Su un corpus chiuso la schedulazione
  non dimostra niente in più.
- **Ingestione XML: `from_xml`** (funzione built-in, lavora su una colonna) su
  `read.text(wholetext=True)`. `spark.read.format("xml")` non è documentato su serverless. Piano di
  riserva: i Parquet già prodotti dal progetto.
- **Autenticazione: PAT a scadenza breve + `workflow_dispatch`**, mai `on: push` — un run verde
  datato vale più di una pipeline che diventa rossa alla scadenza del token. Piano B: OAuth U2M dalla
  CLI, Actions riservato a `pytest`/`ruff`/`mypy`.
- **Fuori**: MLflow Tracing (l'uscita verso internet è ristretta: il job potrebbe non raggiungere
  l'LLM), Databricks Apps (si spengono dopo 24 ore), dashboard. L'agente LangGraph resta fuori dal
  primo taglio.

## Child tickets

- [01 — Verifica di fattibilità in 45 minuti](issues/01-feasibility-spike.md) — PAT, `from_xml`,
  `mapInPandas`
- [02 — Bundle e job Medallion su serverless](issues/02-bundle-and-job.md)
- [03 — Pack di evidenza del deploy](issues/03-evidence-pack.md)

## Not yet specified

- Quale Volume di Unity Catalog usare per i Parquet: dipende dal ticket 01.
- Se il PAT non fosse disponibile: il piano B (U2M dalla CLI) regge la parola «deploy» ma toglie
  «CI/CD». Da decidere al ticket 01, non prima.
- Se `mapInPandas` funziona, l'ingestione può diventare pura Python e portabile: si saprà al
  ticket 01.

## Out of scope

- Cluster multi-nodo, tuning, benchmark: il serverless non lo permette.
- Kubernetes, Terraform, un secondo provider cloud.
- L'intero corpus (eventualmente GCP Dataproc, in un altro effort).
- Sostituire MinIO nel percorso locale.
- Databricks Apps, dashboard, MLflow.
