# Overzicht week10 — NLP: word embeddings & RAG

Dit overzicht beschrijft welke oefeningen in deze map zitten en in welke
**volgorde** je ze best afwerkt. Het is bedoeld als wegwijzer.

Per oefening is er steeds een **opgave** (`*_opgave.ipynb`) voor de student en
een volledig uitgewerkte **oplossing** (`*_oplossing.ipynb`).
De opgaven zijn bewust open: het plan, de dataset en de beoordelingscriteria
staan in het notebook, de concrete uitwerking doe je zelf (een LLM vrij
gebruiken mag, zolang je elke stap kunt uitleggen).

---

## 1. Overzicht van de map

### Basis (verplichte opstap)

| bestand | onderwerp |
|---|---|
| `nlp-oefeningen-word2vec.ipynb` | Basismodule **word embeddings**: Word2Vec trainen, nearest neighbours, analogieën (inleiding) |
| `nlp-oefeningen-RAG-opgave.ipynb` | Basismodule **RAG**: document retrieval, chunking, embeddings, `enrich_prompt`, LLM-koppeling (TBD) |

### Blok A — `nlp-oefeningen-word2vec-uitbreiding` *(semantische ruimte)*

| stap | bestand | onderwerp | slide-koppeling |
|---|---|---|---|
| 1 | `nlp-oefeningen-word2vec-uitbreiding_…` | **PPMI / count-based embeddings** (zelf co-occurrence matrix, PMI/PPMI, neighbours vergelijken met je eigen Word2Vec) | "Count-based methode", "PPMI", "Cosinus similariteit" |
| 2 | `nlp-oefeningen-word2vec-analogieen_…` | **Analogieën** (King − Man + Woman ≈ Queen) op de Google analogy benchmark | "Semantic space / lineariteit" |
| 3 | `nlp-oefeningen-word2vec-pretrained_…` | **Pretrained embeddings**: GloVe + fastText, inclusief OOV-gedrag | "GloVe", "fastText: subwoorden", "Overzicht embeddingmethoden" |
| 4 | `nlp-oefeningen-word2vec-contextueel_…` | **Contextuele embeddings / polysemie** (Transformer, bv. all-MiniLM/BERT) | "Transformer embeddings (BERT)" |

### Blok B — `nlp-oefeningen-RAG-uitbreiding` *(retrieval op echte data + evaluatie)*

| stap | bestand | onderwerp | slide-koppeling |
|---|---|---|---|
| 5 | `nlp-oefeningen-RAG-uitbreiding_…` | **Semantic search op echte documenten**: TF-IDF vs SBERT op jouw corpus (Wikipedia of Stack Exchange) | "Semantic search", "TF-IDF", "Van woorden naar documenten" |
| 6 | `nlp-oefeningen-RAG-evaluatie_…` | **Retrieval evalueren**: BM25, dense (SBERT) en hybride met recall@k / precision@k / MRR | "BM25", "top-k", "hybride zoeken" |
| 7 | `nlp-oefeningen-RAG-eigen-corpus_…` | **Volwaardig RAG op eigen corpus + groundedness-check** (Ollama/TBD-endpoint, weigering, mini-verslag) | "RAG", "LangChain" |

> Elk `_…_`-bestand bestaat dus tweemaal: `…_opgave.ipynb` en `…_oplossing.ipynb`.

---



### Alternatieven

- **Geen eigen corpus nodig?** Stap 7 kan ook met eigen PDF's (workflow van
  RAG-Oef. 4) — dan is stap 5 niet strikt nodig, maar stap 5 geeft wel handige
  herbruikbare chunking- en index-code.
- **Weinig tijd?** Stappen 2 en 4 kun je als compacte losstaande oefeningen
  nemen; stap 1 en 3 veronderstellen wel een getraind eigen model.

---

## 3. Opgaves

| volgorde | oefening 
|---|---
| 1 | `nlp-oefeningen-word2vec` (basis) 
| 2 | Stap 1 — PPMI / count-based 
| 3 | Stap 2 — Analogieën 
| 4 | Stap 3 — GloVe + fastText 
| 5 | Stap 4 — Contextuele embeddings 
| 6 | `nlp-oefeningen-RAG-opgave` (basis) 
| 7 | Stap 5 — Semantic search 
| 8 | Stap 6 — Retrieval evaluatie 
| 9 | Stap 7 — Volledige RAG + groundedness 

---


## Praktische zaken

- **Downloads tijdens het draaien** (niets staat in de repo): 20 Newsgroups
  (stap 1 en 6), `questions-words.txt` (stap 2), `glove-wiki-gigaword-50`
  ± 63 MB (stap 3), Wikipedia/Stack Exchange via API (stap 5 en 7).
- **Zware modellen**: `fasttext-wiki-news-subwords-300` (± 1 GB, stap 3) en
  `bert-base-uncased` (stap 4) zijn **optioneel**; `all-MiniLM-L6-v2`
  (± 80 MB, stappen 4-7) is de standaardkeuze en volstaat voor al het RAG-werk.
- **`rank_bm25`** (stap 6) staat in `requirements-nlp.txt` of installeer het
  on-demand met `pip install rank_bm25`.
- **Stap 7 heeft een lokale LLM nodig**: `ollama serve` + `ollama pull
  llama3.2` (of een TBD-endpoint). Geen LLM? De oplossingsnotebook demonstreert
  een automatische extractieve fallback, maar de echte ervaring krijg je pas
  mét een lokaal draaiende Ollama.
- **Opgave vs oplossing**: werk met de `_opgave.ipynb`-notebooks; de
  `_oplossing.ipynb`-notebooks zijn volledig uitgewerkt.
