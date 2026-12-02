# Ticket: 02 — Bundle e job Medallion su serverless

Type: task
Status: ready-for-agent
Assignee:

Blocked by: 01

## Context

Il deploy vero e proprio. L'obiettivo non è riprocessare i 544.447 post: è dimostrare il passaggio su
una piattaforma gestita con **Delta Lake**, **Unity Catalog** e un **bundle riproducibile**. Un
sottoinsieme basta, purché sia dichiarato.

**Timebox: 6-8 ore.** Se sfora, si chiude con il ramo B e si scrive perché: un deploy dichiarato
onestamente vale più di uno perfetto lasciato a metà.

## Task

### 1. `databricks.yml`

Bundle con target `free_edition` (`mode: development`), un job con **environment serverless**
(`environment_key` + `spec.client: "2"`), nessuna configurazione di cluster. Parametri: `catalog`,
`schema`, `raw-path`. Codice in `databricks/medallion_job.py` invocato con `spark_python_task`.

Niente segreti nelle variabili.

### 2. `databricks/medallion_job.py`

Raw → `bronze_posts` → `silver_posts` + `quarantine_posts` → `gold_subject_stats`. Tutte tabelle
**Delta** in Unity Catalog (`saveAsTable`), schema con `CREATE SCHEMA IF NOT EXISTS`.

Rami di ingestione, in ordine di preferenza deciso dal ticket 01:

- **A — `from_xml`** su `read.text(wholetext=True)`: `F.from_xml("value", schema)`, `source_file` da
  `F.col("_metadata.file_path")`.
- **B — Parquet** già prodotto dal progetto. Piano di riserva: dimostra Delta + Unity Catalog +
  aggregazione anche senza XML.

Vincoli, tutti già pagati da altri progetti:

- niente `.rdd`, niente `sparkContext`, niente `input_file_name()` (Spark Connect);
- niente JAR custom, niente `--jars`, niente tuning di executor: non esistono su serverless;
- **l'invariante `bronze == silver + quarantine` va verificato PRIMA di scrivere Gold.** Se scatta
  dopo, la tabella è già pubblicata e il fallimento arriva a cose fatte;
- stampa finale in JSON con i quattro conteggi: diventa l'evidenza del ticket 03.

### 3. `.github/workflows/databricks-deploy.yml`

Solo `workflow_dispatch` (**mai** `on: push`: un token che scade non deve trasformare la history in
una croce rossa). Step: `databricks/setup-cli`, `bundle validate`, `bundle deploy`, `bundle run` con
`--output json`, upload del JSON come artifact con `retention-days: 90`.

Autenticazione secondo Q1 del ticket 01. Se è OAuth U2M, il workflow contiene solo
`pytest`/`ruff`/`mypy`, si chiama `databricks-ci.yml`, e il README dice che il deploy è manuale.

## Criteri di accettazione

- [ ] `databricks bundle validate` passa
- [ ] Un run completa con codice 0
- [ ] Quattro tabelle visibili in Catalog Explorer
- [ ] `DESCRIBE HISTORY` sulla silver mostra un `WRITE` con `operationMetrics.numOutputRows` coerente
      con il conteggio stampato
- [ ] I quattro conteggi soddisfano l'invariante
- [ ] Se il ramo è B, il motivo è scritto in `docs/databricks.md` senza giri di parole

## Note

- I Parquet di input vanno caricati in un **Volume**: su serverless non esiste un filesystem locale
  condiviso.
- Il job deve poter girare due volte senza rompere niente: `overwrite` atomico è accettabile per un
  corpus chiuso, `MERGE INTO` no (non c'è una chiave naturale stabile).
- L'agente LangGraph resta fuori: con l'uscita verso internet ristretta non è detto che raggiunga
  l'LLM, e non è il punto di questo ticket.
