---
marp: true
theme: ap-theme
paginate: true
---

<!-- _class: title-slide -->

# Week 11
## Semantic search & RAG

---

<!-- _class: red-bg -->
# Herhaling week 10

---

## Woorden worden vectoren

- NLP-pipeline: tokenisatie → vectorisatie → word embedding
- **Word2Vec**: elke woord een dense vector via context (skip-gram)
- Count-based methoden en **PPMI**: een sparse contextmatrix
- **TF-IDF**: weegt termen op zeldzaamheid, basis voor BM25
- Dense embeddings leggen **betekenis** vast: gelijkaardige woorden liggen dicht bij elkaar

---

## Van woord naar document

- Week 10: één **vector per woord**
- Vandaag: één **vector per document of chunk**
- Document-embedding modellen (SBERT) leunen op dezelfde ideeën
- Klassieke embeddings zijn **statisch**, transformer-embeddings **contextueel**

> 💡 De overstap van woord- naar document-vectoren is de kern van deze les

---

<!-- _class: red-bg -->
# Van embeddings naar RAG

---

## Van woorden naar documenten

- Tot nu toe kregen **woorden** een vector
- Voor RAG krijgen hele **documenten** (of tekst-chunks) een vector
- Eenvoudig: het **gemiddelde** van de woordvectoren

$$d = \frac{1}{N} \sum_{i=1}^{N} \text{embedding}(w_i)$$

- Beter: een gespecialiseerd **document-embedding model** (bv. SBERT via `sentence-transformers`)

```mermaid
flowchart LR
    Z[Zin/document] --> T[Tokens]
    T --> W[Woord-embeddings]
    W --> G[Gemiddelde]
    G --> D[Document-vector]
```

---

## Gemiddelde van woorden: voorbeeld

- Document: 'de kat jaagt de muis'

| woord | d1 | d2 | d3 |
|---|---|---|---|
| de | 1 | 0 | 1 |
| kat | 0 | 1 | -1 |
| jaagt | 1 | -1 | 0 |
| muis | -1 | 0 | 1 |
| **gemiddeld** | 0.25 | 0 | 0.25 |

- Het gemiddelde is **snel en simpel**, maar vervaagt per woord de specifieke betekenis
- Voor betere frase-, zin- en document-betekenissen gebruiken we een document-embedding model

---

## Document-embedding model (SBERT)

- Een gespecialiseerd model leert **per document of chunk** één dense vector
- Woord2Vec-vectoren zijn **statisch**, SBERT-embeddings zijn **contextueel**
- SBERT is getraind met tekstparen die qua betekenis dicht moeten liggen

| methode | niveau | vector |
|---|---|---|
| word2vec gemiddeld | woorden → document | som / gemiddelde |
| SBERT | document / chunk | direct geleerd |

- In de demo bekijk je hoe beide zich verhouden

[DEMO] Notebook: `notebooks/week11_semantic_search_RAG.ipynb`

---

<!-- _class: red-bg -->
# Semantic search

---

## Semantic search

- Embed **alle documenten** én de **query** met dezelfde functie
- Cosinus similariteit zoekt de documenten die **qua betekenis** het dichtst liggen
- Geen keyword matching, wel zoeken op **betekenis**
- Top-k = de **meest relevante documenten**

```mermaid
flowchart LR
    D[Documenten] --> DE[Embed documenten]
    Q[Query] --> QE[Embed query]
    DE --> CS[Cosinus similariteit]
    QE --> CS
    CS --> K[Top-k documenten]
```

[DEMO] Notebook: `notebooks/week11_semantic_search_RAG.ipynb`

---

## Scores sorteren en top-k nemen

- Cosinus geeft voor elke document-chunk **één score**
- Sorteer de scores **aflopend**
- Neem de **top-k** documenten als resultaat

```mermaid
flowchart LR
    S[Scores] --> R[Sorteer aflopend]
    R --> K[Top-k]
```

- Bij k=3 tellen alleen de **drie hoogste scores**
- De demo toont dit als een **gesorteerde score-plot**

---

<!-- _class: red-bg -->
# BM25: klassieke retrieval

---

## BM25: klassieke retrieval

- **BM25** sorteert documenten op relevantie voor de **zoektermen**
- Bouwt voort op het **TF-IDF**-idee, met twee aanpassingen
- **lengtenormalisatie**: korte documenten scoren hoger dan lange
- **saturatie**: hoe vaker een term voorkomt, hoe minder extra gewicht
- In de praktijk: **hybride zoeken** = BM25 (keywords) + embeddings (betekenis)

---

## Van TF-IDF naar BM25

- TF-IDF weegt een term op **zeldzaamheid** (zie les 10)
- BM25 houdt ook rekening met de **lengte** van het document en **saturatie**

$$score(D,Q) = \sum_{t \in Q} IDF(t) \cdot \frac{f(t,D)\,(k_1+1)}{f(t,D) + k_1\,(1-b+b\,\frac{|D|}{avgdl})}$$

- $f(t,D)$ = hoe vaak term $t$ in document $D$ voorkomt
- $k_1$ en $b$ = parameters voor **saturatie** en **lengtenormalisatie**

---

## Saturatie: extra frequentie geeft minder gewicht

- De curve van de termfrequentie wordt na een punt **vlak**
- Het eerste voorkomen telt het meest, het tiende bijna niet meer
- Daardoor wint een document niet door een term eindeloos te herhalen

```mermaid
flowchart LR
    T1["term komt 1x voor"] --> T5["komt 5x voor"] --> T10["komt 10x voor"]
    T1 -.- T5
    T5 -.- T10
```

- Elke extra vinkje geeft **steeds minder** extra gewicht

---

## Hybride zoeken

- BM25 pakt **eigennamen, codes en exacte termen**
- Embeddings pakt **synoniemen en parafrases**
- Samen scoren ze vaak beter dan elk apart

```mermaid
flowchart LR
    Q[Query] --> B[BM25 keywords]
    Q --> E[Embeddings betekenis]
    B --> C[Combineer scores]
    E --> C
    C --> K[Top-k resultaten]
```

- In de evaluatie-oefening vergelijk je recall en precision van de drie retrievers

---

<!-- _class: red-bg -->
# RAG: retrieval-augmented generation

---

## RAG: retrieval-augmented generation

- **Retrieval**: semantic search haalt de top-k **context** op bij de vraag
- **Generation**: die context gaat in de **prompt** van een LLM
- De LLM antwoordt **op basis van de opgehaalde documenten**

```mermaid
flowchart TD
    Q[Vraag] --> SR[Semantic search]
    DB[(Documenten)] --> SR
    SR --> CTX[Top-k context]
    CTX --> PR[Prompt + context]
    PR --> LLM[LLM]
    LLM --> A[Antwoord]
```

> 💡 Zo kan een LLM antwoorden over **jouw documenten**, zonder (her)trainen

---

## RAG: hoe werkt dat in de praktijk

1. **Retrieval**: embed de vraag, haal de top-k chunks op
2. **Context**: plak de opgehaalde chunks in de prompt
3. **Grounded**: het antwoord moet gestaafd zijn door die context
4. **Weigeren**: zonder relevante context weigert het model te antwoorden

```mermaid
flowchart LR
    Q[Vraag] --> R[Retriever]
    R --> C[Top-k context]
    C --> P[Prompt]
    P --> L[LLM]
    L --> A[Antwoord]
```

- De chunkgrootte en top-k bepalen hoe goed de context aansluit

---

<!-- _class: red-bg -->
# LangChain: framework voor LLM-apps

---

## LangChain: framework voor LLM-apps

- **LangChain** biedt herbruikbare bouwstenen voor RAG-pijplijnen
- **loaders**: documenten inlezen en splitsen
- **embedding modellen**: vectoren maken van tekst
- **vector stores**: index van embeddings voor semantic search
- **retrievers**: de top-k context ophalen
- **chains**: prompt + LLM koppelen

---

## LangChain: dezelfde stappen, als componenten

```mermaid
flowchart LR
    L[Loader] --> S[Splitter]
    S --> E[Embedding model]
    E --> S2[(Vector store)]
    S2 --> R[Retriever]
    R --> C[Chain: prompt + LLM]
    C --> A[Antwoord]
```

- De stappen zijn **dezelfde** als in de notebook, verpakt in componenten

---

## LangChain in code

```python
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

loader = TextLoader("documenten.txt")
docs = loader.load_and_split()

embedder = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = FAISS.from_documents(docs, embedder)

context = db.similarity_search("Hoe werkt word2vec?", k=3)
```

- Laden, inbedden en doorzoeken in **drie blokken**

[DEMO] Notebook: `notebooks/week11_semantic_search_RAG.ipynb`

---

## LangChain versus handmatige code

| | handmatig in de notebook | LangChain |
|---|---|---|
| inlezen / splitsen | functie `chunk_text` | `TextLoader` + splitters |
| embedden | `SentenceTransformer.encode` | `HuggingFaceEmbeddings` |
| index + retriever | cosinus top-k | `FAISS` + `similarity_search` |
| prompt + LLM | `enrich_prompt` | chain |

- LangChain **verpakt** wat je handmatig al deed
- Manual versus framework vergelijken kan in de uitbreiding-oefening

---

<!-- _class: red-bg -->
# Samenvatten

---

## Kernpunten

- Van woorden naar **documenten**: gemiddelde van woordvectoren of een **document-embedding model** (SBERT)
- **Semantic search** zoekt op betekenis via cosinus en top-k
- **BM25** zoekt op keywords, met lengtenormalisatie en saturatie; **hybride** combineert beide
- **RAG** = retrieval (top-k context) + generation (prompt + LLM)
- **LangChain** verpakt de pijplijn in herbruikbare componenten

---

## Best practices

- Gebruik een **document-embedding model** (SBERT) in plaats van enkel het gemiddelde van woorden
- Kies de juiste **chunkgrootte** en **overlap** (zie de week10-oefeningen)
- Combineer **BM25 + embeddings** voor betere retrieval (hybride)
- Controleer dat het LLM-antwoord **gestaafd** is door de context; weiger bij geen antwoord

---

## Vragen?
