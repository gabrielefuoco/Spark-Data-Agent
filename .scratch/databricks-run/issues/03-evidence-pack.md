# Ticket: 03 — Pack di evidenza del deploy

Type: task
Status: resolved
Assignee: agent (2026-12-02)

Blocked by: 02

## Context

Il deploy **non resta vivo**, e va bene: il workspace può essere cancellato per inattività, il token
scade, il cluster serverless non c'è più. Quello che resta è ciò che è committato.

**Un deploy non lascia tracce da solo.** Chi apre questo repository non distingue «l'ho fatto girare
su Databricks» da «non l'ho mai fatto». Questo ticket produce la differenza.

## Task

Cinque file, tutti in questo repository:

```
databricks.yml                                (ticket 02)
databricks/medallion_job.py                   (ticket 02)
docs/databricks.md                            questo ticket
docs/evidence/databricks-run-summary.json     questo ticket
docs/adr/0005-databricks-serverless.md        questo ticket
```

### `docs/databricks.md` — massimo una pagina

- **Scheda di esecuzione**: data del run, edizione (`Free Edition Serverless`), versione della CLI,
  dataset usato (quale sottoinsieme, quanti file, quante righe), durata reale.
- **Output Delta / Unity Catalog**: `DESCRIBE DETAIL` (`format: delta`, `numFiles`, `sizeInBytes`) e
  `DESCRIBE HISTORY` (`operation: WRITE`, `operationMetrics.numOutputRows`), coerenti con
  l'invariante. È l'artefatto che nessuno inventa: un modello genera YAML plausibili, non metriche
  Delta consistenti con i log del run.
- **Costo reale**: `0,00 €` sulla Free Edition. Ogni stima per il corpus intero va marcata come
  **ordine di grandezza non misurato**, oppure omessa.
- **Cosa non ha funzionato**: tre o quattro attriti veri, in elenco secco. Candidati: assenza di JAR
  su serverless, `input_file_name()` contro `_metadata.file_path`, assenza di Account Console e OIDC,
  uscita verso internet ristretta.
- **Spegnimento**: «sospeso il GG/MM/AAAA perché …». Questa riga distingue una scelta da un
  fallimento, ed è la risposta pronta a «perché non hai mai usato AWS?».

### `docs/evidence/databricks-run-summary.json`

Output sanitizzato di `bundle run --output json` più i `DESCRIBE` sopra. Nessun token, nessun
identificativo di workspace che non vuoi mostrare.

### `docs/adr/0005-databricks-serverless.md`

Venti righe sul trade-off: perché serverless, cosa si perde (niente JAR, niente RDD, uscita
ristretta), cosa si guadagna (Delta, governance a tre livelli, tabelle gestite).

### README

Un link a `docs/databricks.md` dalla sezione architettura, **in entrambe le lingue**. Il link deve
esistere davvero: è la prima cosa che viene aperta.

## Criteri di accettazione

- [x] I cinque file esistono e sono committati (leggasi: presenti nell'albero; il commit lo fa
      l'utente)
- [x] `docs/databricks.md` sta in una pagina
- [x] I numeri in `databricks.md` coincidono con quelli nel JSON dell'evidenza
- [x] Nessuna stima di costo presentata come misurata (0,00 € misurato; corpus intero «non misurato»)
- [x] README (EN e IT) linka il documento
- [x] C'è una sezione «cosa non ha funzionato» con almeno tre voci vere (ce ne sono sei)

## Risultato (2026-12-02)

| File | Stato |
|---|---|
| `databricks/databricks.yml` | creato (non alla radice: vedi ticket 02) |
| `databricks/medallion_job.py` | creato |
| `docs/databricks.md` | creato, una pagina |
| `docs/evidence/databricks-run-summary.json` | creato, sanitizzato (niente token, niente account id, niente location) |
| `docs/adr/0005-databricks-serverless.md` | creato |
| `README.md` / `README.it.md` | link + storage supportati aggiornati |
| `.github/workflows/databricks-deploy.yml` | creato (ticket 02): `workflow_dispatch` soltanto |

Manca solo ciò che richiede una mano umana: lo screenshot del DAG e delle tabelle (opzionale per
questo ticket) e il bullet nel CV, che resta nel ticket 02 di `.scratch/cloud-gap-and-cv-v3`
dell'altro repository — **dopo**, mai prima.

## Note

- Uno screenshot leggero del DAG verde più la tabella in Catalog Explorer chiude il dubbio visivo in
  tre secondi, ma non sostituisce il codice: se c'è tempo, altrimenti no.
- Il test che conta: un lettore che non ti conosce, in 90 secondi, deve poter dire se il job è girato
  davvero.
- Da qui parte il ticket 02 di `.scratch/cloud-gap-and-cv-v3` nell'altro repository (il bullet nel
  CV): **la riga si scrive solo dopo**, mai prima.
