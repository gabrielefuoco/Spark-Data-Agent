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
- **Ingestione XML: verificata il 2026-12-02 (ticket 01).** `spark.read.format("xml")` **funziona** su
  serverless: `spark-xml` è dentro il Databricks Runtime, il divieto di JAR riguarda i JAR utente. Il
  codice locale è portabile con una riga cambiata (`input_file_name()` → `_metadata.file_path`).
  `from_xml` esiste ma accetta solo schema struct/variant, non array. `mapInPandas` funziona, quindi il
  ramo Python puro resta disponibile come scelta. Prove: `docs/databricks-feasibility.md`.
- **PAT: verificato.** Si generano e la CLI autentica; «CI/CD» è una parola utilizzabile. Il PAT usato
  per lo spike è `all-apis` e va revocato a fine lavoro.
- **Autenticazione: PAT a scadenza breve + `workflow_dispatch`**, mai `on: push` — un run verde
  datato vale più di una pipeline che diventa rossa alla scadenza del token. Piano B: OAuth U2M dalla
  CLI, Actions riservato a `pytest`/`ruff`/`mypy`.
- **Fuori**: MLflow Tracing (l'uscita verso internet è ristretta: il job potrebbe non raggiungere
  l'LLM), Databricks Apps (si spengono dopo 24 ore), dashboard. L'agente LangGraph resta fuori dal
  primo taglio.

## Child tickets

- [01 — Verifica di fattibilità in 45 minuti](issues/01-feasibility-spike.md) — PAT, `from_xml`,
  `mapInPandas` · **resolved 2026-12-02**
- [02 — Bundle e job Medallion su serverless](issues/02-bundle-and-job.md) · **resolved 2026-12-02**
- [03 — Pack di evidenza del deploy](issues/03-evidence-pack.md) · **resolved 2026-12-02**

## Not yet specified

- Quanti file caricare: `data/sample` è risultato **sintetico** (vocabolario di
  `scripts/generate_dev_sample.py`), 102 XML → 5.004 post, 100 soggetti etichettati. Un corpus
  più grande non cambierebbe il racconto.
- Scadenza massima del PAT: non sondata, non serve alla decisione.
- Se caricare un sottoinsieme reale del corpus su un cloud terzo: **non fatto**, e non necessario al
  demo. Se un giorno si facesse, è una decisione di privacy da scrivere nell'ADR.

## Chiusura

Tre ticket su tre chiusi il 2026-12-02, con il deploy che gira davvero: 5.004 righe bronze,
5.000 silver, 4 in quarantena, 100 soggetti nel Gold, invariant verificato, 35,7 secondi. Tutto
l'artefatto verificabile è committato: `databricks/`, `docs/databricks.md`,
`docs/evidence/databricks-run-summary.json`, `docs/adr/0005-databricks-serverless.md`.

La premessa più costosa del piano ("serverless non ha JAR, quindi l'ingestione XML va riscritta in
Python") si è rivelata falsa: `spark-xml` è dentro il Databricks Runtime. Il lavoro risparmiato è
andato nei sei attriti veri che sono ora la parte più interessante del documento.

## Out of scope

- Cluster multi-nodo, tuning, benchmark: il serverless non lo permette.
- Kubernetes, Terraform, un secondo provider cloud.
- L'intero corpus (eventualmente GCP Dataproc, in un altro effort).
- Sostituire MinIO nel percorso locale.
- Databricks Apps, dashboard, MLflow.
