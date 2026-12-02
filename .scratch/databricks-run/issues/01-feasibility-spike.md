# Ticket: 01 — Verifica di fattibilità in 45 minuti

Type: research
Status: ready-for-agent
Assignee:

Blocked by: none

## Context

Tre domande decidono se il deploy costa una giornata o una settimana. Nessuna delle tre è
documentata in modo affidabile per la **Free Edition**, quindi vanno risposte guardando il workspace,
non leggendo la documentazione.

Timebox: **45 minuti**. Se una risposta non arriva, si annota «non verificato» e si passa al ticket
02: il job ha un piano di riserva (`parquet`) che non dipende da nessuna delle tre.

## Task

### Q1 — Si possono generare Personal Access Token?

*User Settings → Developer → Access tokens*. Si possono generare? Con quale scadenza massima? Il
token funziona con `databricks auth token`?

Se **no**: OAuth U2M dalla CLI (`databricks auth login --host https://<workspace>`), GitHub Actions
ospita solo `pytest`/`ruff`/`mypy`, e la parola «CI/CD» **non** si usa né nel README né nel CV.

### Q2 — `from_xml` funziona su serverless, da una colonna di `read.text`?

Nessun JAR disponibile (serverless, nessun calcolo custom). Percorso candidato:

```python
df = spark.read.option("wholetext", "true").text("/Volumes/<catalog>/<schema>/raw/*.xml")
df.select(F.from_xml("value", schema).alias("x")).display()
```

Da verificare: la funzione esiste, accetta uno schema esplicito, e il Volume si legge. Da provare
anche `F.col("_metadata.file_path")` al posto di `input_file_name()`, deprecato su Unity
Catalog/Connect.

### Q3 — `mapInPandas` è disponibile?

È l'alternativa pura Python: portabile, testabile con `pytest` senza Spark. Su Spark Connect le
trasformazioni arbitrarie hanno storicamente dei buchi. Se non funziona, resta `from_xml` o il
Parquet pre-convertito.

## Output

`docs/databricks-feasibility.md`, **massimo una pagina**, con tre righe di risposta e il comando
esatto usato per ciascuna. Va committato: è il primo pezzo del pack di evidenza del ticket 03, e se
qualcosa non funziona è la prova che il limite è della piattaforma, non del progetto.

Aggiornare il ticket 02 con le risposte.

## Note

- Non aprire un secondo account e non passare al trial a pagamento: se la Free Edition non basta, il
  deploy si fa lo stesso e il limite diventa una riga di `docs/databricks.md`.
- Il workspace può essere cancellato se resta inattivo a lungo: è un argomento a favore del pack di
  evidenza, non contro il deploy.
