# Overzicht week11 — NLP: retrieval & RAG

Dit overzicht beschrijft de oefeningen in deze map en in welke **volgorde** je ze
best afwerkt. De RAG-oefeningen zijn **verplaatst uit week10**: ze horen bij
les 11 (semantic search & RAG). De word-embedding-opstap blijft in week10.

Per oefening is er steeds een **opgave** (`*_opgave.ipynb`) voor de student en een
volledig uitgewerkte **oplossing** (`*_oplossing.ipynb`).

---

## Overzicht van de map

### Basis (verplichte opstap)

| bestand | onderwerp |
|---|---|
| `nlp-oefeningen-RAG-opgave.ipynb` | Basismodule **RAG**: document retrieval, chunking, embeddings, `enrich_prompt`, LLM-koppeling (TBD) |

### Blok B — RAG-uitbreiding *(retrieval op echte data + evaluatie + RAG)*

| stap | bestand | onderwerp | slide-koppeling |
|---|---|---|---|
| 5 | `nlp-oefeningen-RAG-uitbreiding_…` | **Semantic search op echte documenten**: TF-IDF vs SBERT op jouw corpus (Wikipedia of Stack Exchange) | "Semantic search", "TF-IDF", "Van woorden naar documenten" |
| 6 | `nlp-oefeningen-RAG-evaluatie_…` | **Retrieval evalueren**: BM25, dense (SBERT) en hybride met recall@k / precision@k / MRR | "BM25", "top-k", "hybride zoeken" |
| 7 | `nlp-oefeningen-RAG-eigen-corpus_…` | **Volwaardig RAG op eigen corpus + groundedness-check** (Ollama/TBD-endpoint, weigering, mini-verslag) | "RAG", "LangChain" |

> Elke `_…_`-bestand bestaat dus tweemaal: `…_opgave.ipynb` en `…_oplossing.ipynb`.

---

## Opgaves (aanbevolen volgorde)

1. `nlp-oefeningen-word2vec` (basis, in week10) — opstap voor embeddings
2. `nlp-oefeningen-RAG` (basis)
3. Stap 5 — Semantic search (TF-IDF vs SBERT)
4. Stap 6 — Retrieval evaluatie (BM25/dense/hybride)
5. Stap 7 — Volledige RAG + groundedness

---

## Praktische zaken

- **Downloads tijdens het draaien** (niets staat in de repo): 20 Newsgroups
  (stap 6), Wikipedia/Stack Exchange via API (stap 5 en 7).
- **Zware modellen**: `all-MiniLM-L6-v2` (± 80 MB) is de standaardkeuze en
  volstaat voor al het RAG-werk.
- **`rank_bm25`** (stap 6) staat in `requirements-nlp.txt` of installeer het
  on-demand met `pip install rank_bm25`.
- **Stap 7 heeft een lokale LLM nodig**: `ollama serve` + `ollama pull llama3.2`
  (of een TBD-endpoint). Geen LLM? De oplossing demonstreert een automatische
  extractieve fallback.
- **Opgave vs oplossing**: werk met de `_opgave.ipynb`-notebooks; de
  `_oplossing.ipynb`-notebooks zijn volledig uitgewerkt. De word2vec-opstap uit
  week10 gebruik je als basiskennis.