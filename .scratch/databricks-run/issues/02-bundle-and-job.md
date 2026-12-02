# Ticket: 02 — Bundle e job Medallion su serverless

Type: task
Status: resolved
Assignee: agent (deploy + run, 2026-12-02)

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

Niente segreti nelle variabili. **Non mettere `workspace.host`**: la CLI rifiuta l'interpolazione dei
campi di autenticazione, host e token arrivano da `DATABRICKS_HOST`/`DATABRICKS_TOKEN` nell'ambiente.

### 2. `databricks/medallion_job.py`

Raw → `bronze_posts` → `silver_posts` + `quarantine_posts` → `gold_subject_stats`. Tutte tabelle
**Delta** in Unity Catalog (`saveAsTable`), schema con `CREATE SCHEMA IF NOT EXISTS`.

Rami di ingestione, in ordine di preferenza deciso dal ticket 01:

> **Aggiornamento dal ticket 01 (2026-12-02).** Due premesse di questo ticket sono cambiate. Il
> precedente «nessun JAR, quindi niente `spark-xml`» è **falso**: `spark-xml` è dentro il Databricks
> Runtime e `spark.read.format("xml")` funziona su serverless (verificato, 6 righe da 3 file). Il
> divieto riguarda i JAR *utente*. Di conseguenza il **ramo A è `spark-xml`, come in locale**, e il
> lavoro si riduce a una riga: `input_file_name()` → `F.col("_metadata.file_path")`. Il ramo B
> (Parquet) resta come assicurazione, non come piano principale. `from_xml` funziona solo con schema
> struct/variant, non array: `struct<WRITING:array<struct<…>>>`. Dettagli e comandi:
> [`docs/databricks-feasibility.md`](../../../docs/databricks-feasibility.md).

- **A — `spark-xml`** (`read.format("xml")`, `rowTag`, `wholetext=True`): è ciò che fa già
  `src/lakehouse/bronze.py`. Unica modifica: lineage da `_metadata.file_path`.
- **A-bis — `from_xml`** su `read.text(wholetext=True)`, schema `struct<WRITING:array<struct<…>>>`.
  Funziona, ma non serve più: offerto solo se il reader incluso sparisse.
- **B — Parquet** già prodotto dal progetto. Piano di riserva: dimostra Delta + Unity Catalog +
  aggregazione anche senza XML.

Vincoli, tutti già pagati da altri progetti:

- niente `.rdd` (`NOT_IMPLEMENTED`) e niente `sparkContext` (Spark Connect);
- niente `input_file_name()`: Unity Catalog risponde `UC_COMMAND_NOT_SUPPORTED` e rimanda a
  `_metadata.file_path`;
- niente `spark.conf.get("spark.databricks.clusterUsageTags.*")`: **solleva** `CONFIG_NOT_AVAILABLE`,
  non torna il default;
- niente JAR utente, niente `--jars`, niente tuning di executor: non esistono su serverless (i JAR
  inclusi nel runtime, come spark-xml, sono un'altra cosa);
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

- [x] `databricks bundle validate` passa
- [x] Un run completa con codice 0 (35,7 s totali, 33,0 s di task)
- [x] Quattro tabelle visibili in Catalog Explorer (`MANAGED`, tutte `delta`)
- [x] `DESCRIBE HISTORY` sulla silver mostra `operationMetrics.numOutputRows: 5000` coerente con i
      conteggi stampati e con `DESCRIBE DETAIL` (`numFiles: 6`, `sizeInBytes: 244753`).
      **Deviazione**: l'operazione è `CREATE OR REPLACE TABLE AS SELECT`, non `WRITE`, perché
      `saveAsTable` in overwrite fa una CTAS. La metrica però c'è e coincide.
- [x] I quattro conteggi soddisfano l'invariante: 5004 = 5000 + 4, verificato **prima** di Gold
- [x] Ramo B non usato: il ramo A (spark-xml) funziona

## Risultato (2026-12-02)

Deploy e run verdi su Free Edition, `workspace.medallion`:

| Tabella | Righe | File | Byte |
|---|---|---|---|
| `bronze_posts` | 5 004 | 1 | 218 062 |
| `silver_posts` (partizionata `label`,`year`) | 5 000 | 6 | 244 753 |
| `quarantine_posts` | 4 | 1 | 4 098 |
| `gold_subject_stats` | 100 | 1 | 5 151 |

Quarantena: un esemplare per ciascuno dei quattro difetti piantati dal fixture sintetico
(`missing_subject_id`, `malformed_date`, `null_or_blank_text`, `orphan_subject_id`).

Deviazioni dal piano, tutte deliberate:

- **Il bundle sta in `databricks/`, non nella radice.** Un bundle alla radice farebbe sincronizzare
  `data/` e `processed_data/` verso il workspace: incidente garantito, per un deploy che dimostra
  solo due file.
- **`databricks/medallion_job.py` è autosufficiente**, non importa `src.lakehouse`: su serverless
  installare il pacchetto del repo richiede un wheel, e i giochi di `sys.path` attraverso un Volume
  sono peggio della duplicazione. Nomi di colonna e motivi di quarantena sono identici al codice
  locale; salta solo il passo Pandera, perché i suoi quattro predicati sono già nella catena di
  validazione (quindi non compare mai `contract_violation:`).
- **Gold è `gold_subject_stats`**, non le feature MLlib locali: quelle sarebbero un rischio in più su
  serverless e non aggiungono niente alla dimostrazione.

Tre attriti di piattaforma trovati qui (oltre a quelli del ticket 01): `cache()`/`persist()` non
esistono (`NOT_SUPPORTED_WITH_SERVERLESS`), ANSI mode è attivo e `to_timestamp` **solleva** invece di
tornare NULL (`try_to_timestamp` obbligatorio), `sys.exit()` fa fallire il task perché il runner
esegue il file dentro IPython. Tutti in `docs/databricks.md`.

## Note

- I Parquet di input vanno caricati in un **Volume**: su serverless non esiste un filesystem locale
  condiviso.
- Il job deve poter girare due volte senza rompere niente: `overwrite` atomico è accettabile per un
  corpus chiuso, `MERGE INTO` no (non c'è una chiave naturale stabile).
- L'agente LangGraph resta fuori: con l'uscita verso internet ristretta non è detto che raggiunga
  l'LLM, e non è il punto di questo ticket.
