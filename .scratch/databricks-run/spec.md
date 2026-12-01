# Spec: eseguire la pipeline Spark su Databricks Free Edition

**Stato**: `needs-triage` · **Data**: 1 dicembre 2026 · **Repo**: `spark-data-agent`

## Destination

Il repository Spark Data Agent gira **anche su Databricks**, non solo nel devcontainer locale: un
notebook (o un job) esegue la pipeline Medallion su un sottoinsieme del corpus e produce tabelle
consultabili, con storage portato da MinIO a **Unity Catalog Volumes**. Il risultato non è una
keyword nel CV: è un documento verificabile (`docs/databricks.md`) che dice cosa ha funzionato, cosa
no, e quanto è costato.

Il valore per il CV è preciso: poter dire *«ho eseguito la pipeline su Databricks»* e saper
rispondere alla domanda successiva — *cosa cambia rispetto a Spark in locale?* Oggi la risposta non
esiste.

## Cosa offre Databricks nel 2026 (verificato, non ricordato)

**La Community Edition non esiste più.** Al suo posto c'è la **Free Edition**, e questo cambia il
lavoro: non è "affitto un cluster gratis", è "eseguo su un ambiente serverless con vincoli".

| Vincolo | Conseguenza sul nostro codice |
|---|---|
| **Solo serverless** — nessuna configurazione di compute personalizzata | niente tuning del cluster, niente `spark_master`, niente partizionamento controllato a mano |
| **Serverless = solo Spark Connect**, niente API RDD | verificare che il codice non usi RDD (oggi non ne usa: `grep '\.rdd'` è vuoto) |
| **JAR non supportati nei notebook** | `spark-xml` **non si può usare**: l'ingestione XML va riscritta in Python |
| Quota giornaliera, max 5 task concorrenti, 1 SQL warehouse 2X-Small | il job deve essere piccolo e ripetibile, non "facciamo girare tutto" |
| Rete in uscita limitata a domini fidati | il notebook non chiama OpenRouter: l'agente resta fuori o usa il gateway disponibile |
| Uso non commerciale, account cancellabili se inattivi | il repository deve restare la fonte di verità: il workspace è una vetrina, non un servizio |

Fonti: [limiti Free Edition](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations) ·
[limiti serverless](https://docs.databricks.com/aws/en/compute/serverless/limitations) ·
[JAR su serverless](https://docs.databricks.com/aws/en/jobs/how-to/use-jars-in-workflows).

## Decisions so far

- **Databricks Free Edition, non un provider alternativo.** È il nome che i recruiter cercano, ed è
  gratis. GCP Dataproc resta l'alternativa se un giorno servisse un cluster vero.
- **Sottoinsieme del corpus, non i 544.447 record.** Il punto è il porting, non il volume: un mese di
  post (o i ~5.000 del fixture sintetico già esistente) bastano a dimostrare il passaggio.
- **Storage su Unity Catalog Volumes**, non su S3/MinIO: è lo storage nativo dell'ambiente, e il
  codice ha già un seam (`src/lakehouse/storage.py`, `is_s3a_uri`, `resolve_s3_connection`) da
  estendere con uno schema `dbfs:`/`/Volumes/...`.
- **L'ingestione XML si riscrive in Python.** `spark-xml` non è caricabile nei notebook serverless,
  quindi `src/lakehouse/bronze.py` deve saper leggere gli XML con `lxml`/`ElementTree` e produrre un
  DataFrame, oppure accettare un Parquet già normalizzato. È il lavoro più grosso della spec, ed è
  anche la parte più interessante da raccontare.
- **L'agente LangGraph resta fuori dal primo taglio.** Farlo girare su Databricks Apps (max 3, si
  spengono dopo 24 ore) è un secondo passo: prima la pipeline.

## Requirements

1. **Notebook Databricks** (`notebooks/databricks_medallion.py` o `.ipynb`, deciso dai ticket) che
   esegue Bronze → Silver → Gold su un sottoinsieme, con parametri espliciti (percorso corpus in
   ingresso, Volume di destinazione, numero di file).
2. **Ingestione XML senza JAR**: una funzione che legge i file dal Volume e restituisce un DataFrame
   tipizzato, con la stessa semantica di quarantena del codice locale (un documento invalido non
   sparisce: finisce in dead-letter con il motivo).
3. **Storage astratto**: `storage.py` deve accettare anche i percorsi `/Volumes/<catalog>/<schema>/<volume>/...`
   senza rompere il percorso locale e `s3a://` esistente. Test unitari per i tre schemi.
4. **Documento `docs/databricks.md`** con: come caricare il corpus, il comando, i tempi reali, le
   righe prodotte per layer, **cosa non ha funzionato** e i limiti incontrati (quota, JAR, Spark
   Connect).
5. **Nessuna regressione locale**: la suite Pytest continua a passare nel devcontainer e la pipeline
   locale non cambia comportamento.
6. **Un ADR** (`docs/adr/`) che registri la decisione "serverless impone un ingest Python al posto di
   spark-xml": è esattamente il tipo di compromesso che un CTO vuole leggere.

## Not yet specified

- Se il notebook debba essere un `.ipynb` versionato o uno script importabile con `%run`. Da
  decidere quando si vede quanto codice serve.
- Se serva un job schedulato (max 5 task) o basti l'esecuzione manuale. Per il CV basta la manuale.
- Se Databricks Apps per l'agente LangGraph valga la pena: richiede di sostituire OpenRouter con un
  endpoint raggiungibile e di convivere con lo spegnimento dopo 24 ore.
- Quale sottoinsieme del corpus: un mese, N file, o il fixture sintetico. Dipende da quanti MB
  regge l'upload su Volume.

## Out of scope

- Cluster multi-nodo, tuning, benchmark di performance: il serverless non lo permette.
- Kubernetes, Terraform, CI/CD verso Databricks.
- Far girare l'intero corpus: se serve, è un'altra spec con GCP Dataproc e un budget.
- Sostituire MinIO nel percorso locale: MinIO resta, Databricks è un secondo target.

## ⚠️ Alla fine, prima di chiudere questa spec

Tre cose che si dimenticano sempre, e che rendono inutile tutto il lavoro se saltano:

1. **`README.md` e `README.it.md`**: aggiungere la sezione "Run on Databricks" con il link a
   `docs/databricks.md`, e aggiornare l'elenco degli storage supportati (locale, `s3a://`, Unity
   Catalog Volumes). Il README è la copia unica dei fatti: se non lo aggiorni, il lavoro non esiste
   per chi legge.
2. **CV** (`C:\Users\gabri\APP\Lavoro\cv\Gabriele_Fuoco_CV_v2.yaml`, bullet del progetto Spark Data
   Agent): aggiungere la menzione a Databricks. **Il CV è a una pagina esatta**, quindi la keyword va
   inserita sostituendo parole esistenti nel bullet, non aggiungendo una riga. Dopo la modifica:
   ricompilare e verificare che resti di **una pagina**.
3. **`master_profile.yaml`** (`C:\Users\gabri\APP\Lavoro\.agents\career-data\master_profile.yaml`,
   voce `spark_data_agent`): aggiornare lo stack con Databricks e il link a `docs/databricks.md`,
   altrimenti la scheda del profilo resta indietro rispetto al repository — lo stesso errore che ha
   prodotto il bullet falso su Mistral/YACA.
