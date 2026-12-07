# Overzicht week10 — NLP: word embeddings

Dit overzicht beschrijft welke oefeningen in deze map zitten en in welke
**volgorde** je ze best afwerkt. Het is bedoeld als wegwijzer.

Per oefening is er steeds een **opgave** (`*_opgave.ipynb`) voor de student en
een volledig uitgewerkte **oplossing** (`*_oplossing.ipynb`).

> **Let op:** de **RAG-oefeningen** (document retrieval, semantic search,
> BM25/hybride en de volwaardige RAG-pijplijn) staan sinds deze week in
> `exercises_with_checks/week11/` — ze horen bij les 11 (semantic search & RAG).
> Week10 bevat enkel de **word-embeddings** (les 10). Zie ook
> `exercises_with_checks/week11/overzicht.md`.

---

## 1. Overzicht van de map

### Basis (verplichte opstap)

| bestand | onderwerp |
|---|---|
| `nlp-oefeningen-word2vec.ipynb` | Basismodule **word embeddings**: Word2Vec trainen, nearest neighbours, analogieën (inleiding) |

### Blok A — `nlp-oefeningen-word2vec-uitbreiding` *(semantische ruimte)*

| stap | bestand | onderwerp | slide-koppeling |
|---|---|---|---|
| 1 | `nlp-oefeningen-word2vec-uitbreiding_…` | **PPMI / count-based embeddings** (zelf co-occurrence matrix, PMI/PPMI, neighbours vergelijken met je eigen Word2Vec) | "Count-based methode", "PPMI", "Cosinus similariteit" |
| 2 | `nlp-oefeningen-word2vec-analogieen_…` | **Analogieën** (King − Man + Woman ≈ Queen) op de Google analogy benchmark | "Semantic space / lineariteit" |
| 3 | `nlp-oefeningen-word2vec-pretrained_…` | **Pretrained embeddings**: GloVe + fastText, inclusief OOV-gedrag | "GloVe", "fastText: subwoorden", "Overzicht embeddingmethoden" |
| 4 | `nlp-oefeningen-word2vec-contextueel_…` | **Contextuele embeddings / polysemie** (Transformer, bv. all-MiniLM/BERT) | "Transformer embeddings (BERT)" |

> Elk `_…_`-bestand bestaat dus tweemaal: `…_opgave.ipynb` en `…_oplossing.ipynb`.

---

## 3. Opgaves

| volgorde | oefening |
|---|---|
| 1 | `nlp-oefeningen-word2vec` (basis) |
| 2 | Stap 1 — PPMI / count-based |
| 3 | Stap 2 — Analogieën |
| 4 | Stap 3 — GloVe + fastText |
| 5 | Stap 4 — Contextuele embeddings |

> De RAG-oefeningen (voorheen stap 5, 6 en 7 in deze map) verhuizen naar
> `week11/` en zijn daar als aparte reeks opgenomen.

---

## Praktische zaken

- **Downloads tijdens het draaien** (niets staat in de repo): 20 Newsgroups
  (stap 1), `questions-words.txt` (stap 2), `glove-wiki-gigaword-50`
  ± 63 MB (stap 3).
- **Zware modellen**: `fasttext-wiki-news-subwords-300` (± 1 GB, stap 3) en
  `bert-base-uncased` (stap 4) zijn **optioneel**.
- **Opgave vs oplossing**: werk met de `_opgave.ipynb`-notebooks; de
  `_oplossing.ipynb`-notebooks zijn volledig uitgewerkt.
- **Na deze week**: ga over naar de RAG-oefeningen in `week11/` (semantic search
  en retrieval-augmented generation).