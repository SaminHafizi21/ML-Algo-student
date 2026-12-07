# Week 11 — NLP: Word Embeddings

> Notebooks: `nlp/word2vec_RAG/Word_embeddings.ipynb`, `nlp-oefeningen-word2vec_oplossing.ipynb`

## Stappen in natural language processing

1. Tokenisatie
2. Vectorisatie
3. Word embedding (woordverankering)
4. Transformer model (deep learning) trainen
5. Transformer model voorspellen
6. Output terug omzetten naar tekst

- We beschouwen eenvoudige tokenisatie waarbij een token exact 1 woord is.
- In deze lessen beperken we ons tot stappen 1, 2 en 3; in plaats van een deep learning model bekijken we enkele klassiekere modellen ter vervanging van stap 4. (GPT = generative pre-trained Transformer; een deeplearning model dat onder chatGPT en andere zit.)

## Preprocessing met NLTK

- NLTK (`pip install nltk`) biedt de toolkits voor de eerste stap van de pipeline.
- **Tokenisatie**: `word_tokenize` voor woorden en `sent_tokenize` voor zinnen; data: `punkt`.
- **Stopwoorden** (de, en, een, ...) verwijderen; data: `stopwords`.
- **Normalisatie**: lowercasing, lemmatisatie en stemming; data: `wordnet`.
- **POS tagging**: labels toekennen zoals werkwoord of zelfstandig naamwoord.
- Tokenmodellen laad je eenmalig: `nltk.download("punkt")`, `nltk.download("stopwords")`, ...

```python
import nltk
nltk.download("punkt")
nltk.download("stopwords")

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

tokens = word_tokenize("In onze tuin jaagt de kat op een muis".lower())
woorden = [w for w in tokens if w not in stopwords.words("dutch")]
```

## Woorden zijn nog geen vectoren

- Computers en algoritmes kunnen niet overweg met woorden; ze hebben een systeem nodig om woorden om te zetten naar vectoren in een (hoogdimensionale) vectorruimte.
- Dit is nodig vóór je je data aan een ander model (typisch een neural net) geeft.
- Bv. "Ik heb een kat" → elk woord krijgt een vector over de dimensies van de embedding.

### Makkelijkste optie: one-hot encoding

- One-hot encoding gebruiken we al om categorische variabelen naar numerieke waarden om te zetten.
- Werkt in theorie, maar niet in de praktijk:
  - de dimensie van de embedding moet exact even groot zijn als het aantal woorden in de dictionary → **dit schaalt niet!**
  - er is geen enkel verband tussen de vectoren — geen manier om te leren dat Rome zich tot Italië verhoudt zoals Parijs tot Frankrijk. Het model kan **geen betekenis capteren**.

## Betekenis aan vectoren geven

- Wat betekent het woord *tezgüino*? Via context: "Er staat een fles ___ op tafel", "Iedereen houdt van ___", "___ maakt je dronken", "___ wordt gemaakt van graan" → conclusie: een alcoholische drank gemaakt uit graan.
- Welke woorden passen in deze contexten? Woorden die in **veel dezelfde contexten** voorkomen zijn qua betekenis 'gelijkaardig'.
- Conclusie: we moeten **informatie over context** kunnen opslaan in de vector.

### Count-based methode

- Geef een grote voorbeeldtekst (een **corpus**) en stel de hele matrix op; pas dan **dimensionaliteitsreductie** toe op deze gigantische, heel ijle (sparse) matrix.
- Similariteit tussen woorden: **cosinus similariteit** (zie ook les recommender systemen):

$$S_c(\boldsymbol{x}, \boldsymbol{y}) = \frac{\sum_i x_i y_i}{|\boldsymbol{x}|\,|\boldsymbol{y}|}$$

- Vooral in sparse matrices is de berekening erg efficiënt dankzij de vele nullen. De naam komt van het feit dat dit de cosinus is van de hoek tussen de 2 vectoren: hoe dichter de vectoren in dezelfde richting, hoe dichter dit getal bij 1 ligt.

### Wat is context?

- De woorden vóór en ná een bepaald woord in een zin: "In onze tuin jaagt de **kat** op een muis" → een 2-sized window context rond "kat"; ook 3-context, 5-context, ...
- Tel voor elke context hoevaak een woord in die context voorkomt in het corpus.
- Levert een embedding op waarbij woorden met 'gelijkaardige betekenis' volgens cosine similarity 'dicht bij elkaar liggen'.

### PPMI (positive pointwise mutual information)

- Context op dezelfde manier als bij count-based:

$$PMI(\text{woord}, \text{context}) = \log \frac{P(\text{woord} \mid \text{context})}{P(\text{woord})}$$

- **PPMI** zet alle negatieve getallen op 0 (PPMI is dus nooit negatief); $P$ staat voor kans.
- Dit is de huidige state-of-the-art voor embeddings vóór ze naar een neural net gestuurd worden.

## Vectorisatie met TF-IDF

- **TF** (term frequency): hoe vaak een term in een document voorkomt.
- **IDF** (inverse document frequency): hoe zeldzaam de term is over het hele corpus.

$$TFIDF(t, d) = TF(t, d) \cdot \log\frac{N}{DF(t)}$$

- Zeldzame, betekenisvolle woorden krijgen een groot gewicht; veelvoorkomende woorden (de, en, van) weinig.
- Resultaat: een sparse gewogen matrix per document, ideaal als input voor cosinus similariteit of BM25.

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer()
doc_vectors = vectorizer.fit_transform(documents)
```

## Word2Vec

- Informatie over context willen we in een woord-vector krijgen; in Word2Vec worden woorden 'geleerd' om te 'weten' in welke context ze voorkomen — via een **iteratief (stapsgewijs) proces**:
  1. Neem een groot corpus tekst
  2. Ga over de tekst, woord per woord, met een sliding window van contextwoorden
  3. Voor het centrale woord: bereken de kansen op de contextwoorden
  4. Pas de vector van dat woord aan

### Objective function

- Likelihood: $L(\theta) = \prod_{t=1}^{T} \prod_{j} P(w_{t+j} \mid w_t, \theta)$
  - $T$ = lengte corpus, $m$ = grootte sliding window, $\theta$ = te optimaliseren parameters (de word embeddings)
- Cost functie die Word2Vec wil minimaliseren:

$$J(\theta) = -\frac{1}{T} \log L(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \sum_{j} \log\big(P(w_{t+j} \mid w_t, \theta)\big)$$

- "ga over alle tekst" × "met een sliding window van grootte m" × "bereken de kans op het contextwoord, gegeven het centrale woord".

### De kans berekenen: softmax

- Voor elk woord zijn er 2 vectoren in de embedding: als **centraal woord** $v_w$, als **context woord** $u_w$.

$$P(w_{t+j} \mid w_t) = \frac{\exp(u_{w_{t+j}}^{\mathsf T} \cdot v_{w_t})}{\sum_{w \in V} \exp(u_w^{\mathsf T} \cdot v_{w_t})}$$

- Dot product van de vectoren: "hoe gelijkaardig zijn ze"; normalisatie over heel het woordenboek. Dit is een **softmax** functie — komt vaak terug in NLP (en deep learning).
- Bv. "In onze tuin jaagt de kat op een muis": $P(\text{tuin} \mid \boldsymbol{jaagt}) = \frac{\exp(u_{tuin}^{\mathsf T}\cdot \boldsymbol{v_{jaagt}})}{\sum_{w\in V}\exp(u_w^{\mathsf T}\cdot \boldsymbol{v_{jaagt}})}$, met $u_{tuin}$ = context vector, $v_{jaagt}$ = 'centrale' vector.

### Training met Gradient Descent

- Trainen = een zo goed mogelijke word embedding vinden (de parameters $u_{word}$ = context vector, $v_{word}$ = centrale vector); de likelihood cost functie zo laag mogelijk over een heel corpus.
- Gradient descent geeft per stap nieuwe vectoren: $\theta^{nieuw} = \theta^{oud} - \alpha \nabla_\theta J(\theta)$, woord per woord.
- Voor 'tuin jaagt': $J_{t,j}(\theta) = -\big(u_{tuin}^{\mathsf T}\cdot \boldsymbol{v_{jaagt}}\big) + \log \sum_{w \in V} \exp(u_w^{\mathsf T}\cdot \boldsymbol{v_{jaagt}})$
  - hangt enkel af van alle contextvectoren (In, onze, tuin, ...) en 1 centrale woordvector (jaagt) → effect: $u_{tuin}^{\mathsf T}\cdot\boldsymbol{v_{jaagt}}$ zo dicht mogelijk bij elkaar, alle andere woorden verder weg.

### Negative sampling

- De procedure werkt, maar is inefficiënt: je moet telkens bij elke stap alle contextvectoren updaten — dat is héél het vocabularium.
- In plaats van de contextwoorden van heel het vocabularium: neem een willekeurige **deelselectie** voor de 'negatieve updates' → vandaar **negative sampling**.
- Steunt op het feit dat een willekeurig woord bijna altijd niks te maken heeft met het centrale woord, dus dit is vaak een 'juiste gok'.

### Standaard hyperparameters en code

- Skip-Gram met negative sampling:
  - Aantal negative samples: kleine datasets 15–20; grote datasets meestal 2 tot 5
  - Embedding dimensionaliteit: 300 wordt vaak gebruikt; varianten zoals 100 of 50 zijn ook mogelijk
  - Sliding window (context) grootte: 5–10 (kleine windows geven inwisselbare woorden, grotere windows verwante woorden)

```python
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize

tokenized_corpus = [word_tokenize(sentence.lower()) for sentence in corpus]
model = Word2Vec(sentences=tokenized_corpus, vector_size=100,
                 window=5, min_count=1, workers=4)  # wordt ineens gefit!
```

### Verdieping

- Aanrader: **'The Illustrated Word2Vec'** van Jay Alammar: https://jalammar.github.io/illustrated-word2vec/
- De visualisaties leggen het verband tussen centrale woorden, context en negative sampling uit.

## Andere embeddings: GloVe en fastText

- **GloVe** (global vectors for word representation) leert vectoren uit **wereldwijde co-occurrence statistieken**: het bouwt een matrix met hoe vaak woorden samen voorkomen en herleidt die met dimensionaliteitsreductie tot vectoren.
- **fastText** leert naast elk woord ook **subwoorden** (char n-grams); een woord wordt de som van zijn subwoorden. Zo kunnen ook onbekende woorden (OOV) een vector krijgen, handig voor talen met veel vervoegingen en verbuigingen.
- Beide leveren dense embeddings, vergelijkbaar met Word2Vec, maar met een andere trainingsaanpak.

## Transformer embeddings

- Klassieke embeddings geven **1 vaste vector per woord**.
- **Transformer embeddings** (bv. BERT) zijn **contextueel**: hetzelfde woord krijgt een andere vector naargelang de zin. Bv. *bank* in 'de leuning van de bank' versus 'het geld op de bank'.
- Ze zijn **pre-trained** op gigantische corpora; het model zelf train je niet. Dit is stap 4 (deep learning) uit de pipeline, hier enkel ter kennisname.
- Klassieke embeddings zoals Word2Vec zitten als **eerste laag** in transformer modellen.

## Semantic Space

- **Nearest Neighbours** en **lineariteit**: 'King' – 'Man' + 'Woman' ≈ 'Queen' — dit is eigenlijk een bijna ongelooflijk resultaat.

## Semantic search, RAG en LangChain

> Deel "Van embeddings naar RAG" in `nlp/word2vec_RAG/Word_embeddings.ipynb`

### Van woorden naar documenten

- Tot nu toe kregen enkel **woorden** een vector; in RAG krijgen hele **documenten** (of tekst-chunks) een vector.
- Eenvoudige methode: het **gemiddelde** van de woordvectoren:

$$d = \frac{1}{N} \sum_{i=1}^{N} \text{embedding}(w_i)$$

- Betere methode: een gespecialiseerd **document-embedding model** (bv. SBERT via `sentence-transformers`).

### Semantic search

- Embed alle documenten van een corpus en bewaar ze in een vector index.
- Embed een nieuwe **query** met **dezelfde** embedding functie.
- Bereken de **cosinus similariteit** tussen query en alle documenten en neem de **top-k**.
- Resultaat: de documenten die qua **betekenis** het dichtst liggen, ook als ze andere woorden gebruiken (geen keyword matching).
- Visualiseren kan via PCA-reductie of een heatmap van de scores.

### BM25: klassieke retrieval

- **BM25** sorteert documenten op relevantie voor de **zoektermen**, voortbouwend op het TF-IDF-idee.
- Twee toevoegingen: **lengtenormalisatie** (korte documenten scoren hoger) en **saturatie** (een term levert steeds minder extra gewicht op).
- In de praktijk combineer je BM25 (keywords) met dense embeddings (betekenis): **hybride zoeken**.

### RAG: retrieval-augmented generation

- Combineer **semantic search** met een LLM:
  1. **Retrieval**: haal de top-k documenten (of chunks) op bij de vraag.
  2. **Generation**: stop die context in de prompt van een LLM.
  3. De LLM antwoordt **op basis van de opgehaalde context**.
- Voordeel: antwoorden op basis van **eigen documenten** zonder het model te hertrainen.

### LangChain

- **LangChain** is een framework om LLM-toepassingen (zoals RAG) te bouwen met **herbruikbare bouwstenen**:
  - **loaders**: documenten inlezen en splitsen in chunks
  - **embedding modellen**: vectoren maken van tekst
  - **vector stores**: index van embeddings voor **semantic search**
  - **retrievers**: top-k context ophalen
  - **chains**: prompt en LLM koppelen
- De stappen zijn dezelfde als bij het manuele RAG-voorbeeld in de notebook, alleen verpakt in componenten.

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

Installatie: `pip install langchain langchain-community langchain-huggingface`

## Beste praktijken (Week 11)

- Gebruik **nooit one-hot encoding** als word embedding: het schaalt niet en capteert geen betekenis.
- PPMI is de state-of-the-art count-methode vóór een neural net; TF-IDF weegt woorden op zeldzaamheid en is ideaal voor documentretrieval.
- Cosine similarity is de natuurlijke similariteitsmaat voor sparse én dense embeddings.
- Kies de hyperparameters bewust: window 5-10, embedding-dimensie 300 (of 100/50), negative samples 2-5 (grote data) tot 15-20 (kleine data).
- Lowercase/tokeniseer je corpus consistent vóór het trainen van Word2Vec; verwijder eventueel stopwords.
- Test je embedding semantisch: nearest neighbours en analogieën (King − Man + Woman ≈ Queen).
- Voor RAG: embed query en documenten met dezelfde functie; combineer dense embeddings met BM25 voor hybride zoeken.

## Kernpunten

- NLP-pipeline: preprocessing → tokenisatie → vectorisatie → embedding; hier beperken we ons tot klassieke embeddings.
- Count-based / PPMI / TF-IDF bouwen statistische vectoren; Word2Vec leert embeddings iteratief via softmax-kansen en minimaliseert de negative log-likelihood.
- Training: gradient descent per woord, of efficiënter met negative sampling.
- GloVe en fastText leveren dense embeddings met een andere aanpak; fastText kent ook onbekende woorden.
- Transformer embeddings zijn contextueel en horen bij stap 4 (deep learning).
- Semantic search zoekt op betekenis (embedding + cosinus, top-k); BM25 is de klassieke keyword-retrieval.
- LangChain verpakt de RAG-stappen in herbruikbare bouwstenen (loaders, vector stores, retrievers, chains).
