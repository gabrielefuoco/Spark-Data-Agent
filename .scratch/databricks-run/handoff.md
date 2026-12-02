# Split: cosa fa Gabri solo, cosa fa l'agente

Regola: se la CLI Databricks è autenticata (`~/.databrickscfg`), l'agente esegue tutto — bundle,
upload del Volume, run, `DESCRIBE`, documenti. Il tempo umano si riduce a due azioni una volta sola.

## Parte umana — 2 azioni, ~7 minuti

| # | Azione | Perché non è delegabile | Tempo |
|---|---|---|---|
| A1 | Account **Databricks Free Edition** (se assente) | signup con email | ~5 min |
| A2 | *Settings → Developer → Access tokens → Generate*, poi `databricks configure --token` | è una credenziale: la genera e la incolla l'umano, in un comando, una volta. Scrive `~/.databrickscfg`, fuori dal repo | ~2 min |
| A3 *(opzionale)* | Screenshot del DAG verde + 4 tabelle in Catalog Explorer | solo prova visiva; il ticket 03 lo marca opzionale | ~3 min |

`A2` risolve **Q1 del ticket 01** per costruzione: se il token si genera, i PAT esistono. Le
sotto-domande (scadenza massima, `databricks auth token`) le verifica l'agente appena la CLI risponde.

**Costo di non dare la credenziale**: la parte umana diventa quattro esecuzioni manuali (spike
notebook, `bundle validate`, `bundle deploy` + `run`, copia del JSON) per ~25-30 minuti in tre giri di
attesa. Con la credenziale: 7 minuti, un solo giro.

## Parte agente

| Ticket | Lavoro | Bloccato da A2? |
|---|---|---|
| 01 | Spike kit con le tre domande in un run (`read.text(wholetext=True)` + `from_xml`, `mapInPandas`, `_metadata.file_path`), comandi esatti, `docs/databricks-feasibility.md` preimpaginato da riempire con l'output reale | solo per lanciarlo |
| 02 | `databricks.yml`; `databricks/medallion_job.py` con rami **A/B dietro parametro**; invariante `bronze == silver + quarantine` verificato **prima** di Gold; seam `/Volumes/...` in `src/lakehouse/storage.py` + test sui tre schemi; Volume + upload subset via CLI; `databricks-deploy.yml` **o** `databricks-ci.yml` secondo Q1 | no per il codice |
| 03 | `docs/databricks.md`, `docs/evidence/databricks-run-summary.json`, `docs/adr/0005-databricks-serverless.md`, link in `README.md` e `README.it.md` | sì: serve il run |

## Percorso critico

La parte umana blocca solo due scelte: **quale ramo (A o B) spedire** e **come si chiama il
workflow**. Entrambe si risolvono in un'unica seduta da 7 minuti. Dopo: l'agente arriva fino ai cinque
file committati senza tornare a chiedere niente.

Ordine ottimale:

1. Umano: A1 + A2 (una seduta sola).
2. In parallelo, agente: bundle, job (rami A/B), spike kit, seam storage + test.
3. Agente: lancia lo spike, legge le risposte, chiude il ramo, lancia il run, compila i documenti.
4. Umano (opzionale): A3, screenshot.

## Decisione che spetta all'umano: quale dataset finisce nel Volume

- `data/sample/` è **fuori da git** (`.gitignore` esclude `data/`), 1,3 MB, 102 XML. Dimensione ideale.
- `scripts/generate_dev_sample.py` fa **sia** generazione deterministica sintetica **sia**
  campionamento stratificato dal corpus reale: i 102 file presenti non sono garantiti sintetici.
- Il piano B (`data/lakehouse/bronze/posts/*.parquet`) deriva di sicuro dal corpus eRISK reale
  (`processed_data/`, `chunk/`), che è materiale di persone reali.

Raccomandato: rigenerare il subset con `scripts/generate_dev_sample.py` (un comando, stesso peso,
zero questione di privacy, e nel documento diventa la riga vera «dataset sintetico deterministico»).
Mandare post reali su un cloud terzo è legittimo ma va dichiarato come scelta.
