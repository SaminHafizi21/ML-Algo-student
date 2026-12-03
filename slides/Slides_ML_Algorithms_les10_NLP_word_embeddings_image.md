---
marp: true
theme: ap-theme
paginate: true
---

<!-- _class: title-slide -->

# Week 11
## NLP: word embeddings

---

<!-- _class: red-bg -->
# Introductie

---

## Stappen in natural language processing

1. Tokenisatie
2. Vectorisatie
3. Word embedding (woordverankering)
4. Transformer model (deep learning) trainen
5. Transformer model, voorspellen
6. Output terug omzetten naar tekst

---

## Stappen: focus van deze les

- **Eenvoudige tokenisatie**: een token is exact 1 woord
- We beperken ons tot **stappen 1, 2 en 3**
- In plaats van een deep learning model (stap 4) bekijken we **klassiekere modellen**

> 💡 GPT = generative pre-trained Transformer, een deep learning model dat onder chatGPT en andere zit

---

## De NLP-pijplijn in beeld

```mermaid
flowchart LR
    T[Tokenisatie] --> V[Vectorisatie]
    V --> E[Word embedding]
    E --> M[Transformer trainen]
    M --> P[Voorspellen]
    P --> O[Terug naar tekst]
```

- Deze les behandelt de **eerste drie stappen**

---

<!-- _class: red-bg -->
# Preprocessing met NLTK

---

## NLTK toolkits voor tekstpreprocessing

- **Tokenisatie**: tekst splitsen in zinnen en woorden, data uit NLTK: `punkt`
- **Stopwoorden**: woorden zonder eigen betekenis (de, en, een) verwijderen, data: `stopwords`
- **Normalisatie**: lowercasing, lemmatisatie en stemming, data: `wordnet`
- **POS tagging**: een label toekennen zoals werkwoord of zelfstandig naamwoord
- Tokenmodellen laad je eenmalig met `nltk.download(...)`

---

## NLTK in code

```python
import nltk
nltk.download("punkt")       # tokenisatiemodellen
nltk.download("stopwords")  # stopwoordenlijsten

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

zin = "In onze tuin jaagt de kat op een muis"
tokens = word_tokenize(zin.lower())
woorden = [w for w in tokens if w not in stopwords.words("dutch")]
```

- Dezelfde NLTK-tokenizer gebruiken we straks vóór Word2Vec

[DEMO] Notebook: `notebooks/week10_NLP_Word_embeddings.ipynb`

---

<!-- _class: red-bg -->
# Woorden worden vectoren

---

## Woorden zijn nog geen vectoren

- Computers en algoritmes kunnen **niet overweg met woorden**
- Ze hebben een systeem nodig om woorden om te zetten naar **vectoren** in een hoogdimensionale vectorruimte
- Dit heb je nodig **vóór** je de data aan een ander model (typisch een neural net) geeft

---

## Voorbeeld: 'Ik heb een kat'

- Elk woord krijgt een vector met **evenveel dimensies** als de embedding

| woord | d1 | d2 | d3 |
|---|---|---|---|
| Ik | -1 | 0 | 1 |
| heb | 0 | 1 | 0 |
| een | 2 | -1 | 0 |
| kat | 0 | 0 | -1.9 |

*Dimensie van de embedding = lengte van de vector*

---

## Makkelijkste optie: one-hot encoding

- One-hot encoding kennen we al van **categorische variabelen**
- Werkt **in theorie**, maar niet in de praktijk
- De dimensie van de embedding moet **even groot** zijn als het aantal woorden in de dictionary

| woord | d1 | d2 | d3 |
|---|---|---|---|
| kat | 1 | 0 | 0 |
| hond | 0 | 1 | 0 |
| muis | 0 | 0 | 1 |

> 📌 Dat **schaalt niet**: bij een groot woordenboek wordt elke vector enorm lang

---

## One-hot encoding capteert geen betekenis

- Er is **geen enkel verband** tussen de vectoren
- De computer kan niet leren dat *Rome* zich tot *Italië* verhoudt zoals *Parijs* tot *Frankrijk*
- We zeggen dat het model **geen betekenis kan capteren**

---

<!-- _class: red-bg -->
# Betekenis via context

---

## Betekenis aan vectoren geven

- Hoe kunnen we spreken van 'de betekenis' van een vector?
- Wat betekent het woord *tezgüino*?
- Zonder context kunnen we dat **niet** zeggen

---

## Betekenis via context: voorbeelden

- 'Er staat een fles ___ op tafel'
- 'Iedereen houdt van ___'
- '___ maakt je dronken'
- '___ wordt gemaakt van graan'

> 💡 Op basis van deze info is *tezgüino* een **alcoholische drank** gemaakt uit graan

---

## Welke woorden passen in deze context?

| woord | zin 1 | zin 2 | zin 3 | zin 4 |
|---|---|---|---|---|
| tezgüino | 1 | 1 | 1 | 1 |
| wijn | 1 | 1 | 1 | 0 |
| tortillas | 1 | 0 | 1 | 0 |
| motorolie | 1 | 0 | 0 | 1 |
| luid | 0 | 0 | 0 | 0 |

---

## Conclusie: sla context op

- Woorden die in **veel dezelfde contexten** voorkomen, zijn qua betekenis **gelijkaardig**
- De vector van een woord moet dus **informatie over context** bevatten
- Dat is het doel van de **rest van deze les**

---

<!-- _class: red-bg -->
# Count-based methoden

---

## Count-based methode

- Geef een **grote voorbeeldtekst** (een corpus) en stel de hele matrix op
- Vervolgens **dimensionaliteitsreductie** toepassen op deze matrix
- De matrix is **énorm** en **heel ijl** (sparse)
- Similariteit tussen woorden via **cosinus similariteit**

```mermaid
flowchart LR
    C[Corpus] --> M[Contextmatrix]
    M --> R[Dimensionale reductie]
    R --> S[Embeddings]
    S --> CS[Cosinus similariteit]
```

---

## Cosinus similariteit

- Similariteit tussen 2 datapunten x, y met n features:

$$S_c(\boldsymbol{x}, \boldsymbol{y}) = \frac{\sum_i x_i y_i}{|\boldsymbol{x}| \, |\boldsymbol{y}|}$$

- **Efficiënt** in sparse matrices dankzij de vele nullen
- Dit is de **cosinus van de hoek** tussen de 2 vectoren
- Hoe dichter de richtingen, hoe **dichter dit getal bij 1** ligt

> 💡 Vergelijk met de les over recommender systemen

---

## Wat is context?

- Context = de woorden **vóór en ná** een bepaald woord in een zin
- Bv. 'In onze tuin jaagt de **kat** op een muis'
- Dat is een **2-sized window** rond *kat*
- Groter venster? **3-context**, **5-context**, ...

---

## Wat is context? (vervolg)

- Tel voor elke context **hoe vaak** een woord daarin voorkomt in het corpus
- Dat levert een embedding op
- Woorden met 'gelijkaardige betekenis' liggen **dicht bij elkaar** volgens cosinus similariteit

---

## PMI: pointwise mutual information

- Afkorting: **PMI** = **P**ointwise **M**utual **I**nformation (puntgewijze wederzijdse informatie)
- Context op dezelfde manier als bij de count-based methode

$$PMI(\text{woord}, \text{context}) = \log \frac{P(\text{woord} \mid \text{context})}{P(\text{woord})}$$

- In de formule staat **P** voor *probability* (kans)
- **Positieve PMI**: woord en context komen **vaker** samen voor dan verwacht
- **Negatieve PMI**: **minder vaak** dan verwacht

---

## PMI: voorbeeld

- PMI-waarden per koppel (woord, context), uit een klein corpus
- Hoe positiever, hoe **sterker de samenhang**

| woord | drinken | geld | gemaakt |
|---|---|---|---|
| wijn | 2.2 | -3.1 | 0.4 |
| tezgüino | 1.5 | -1.0 | 1.0 |
| bank | -1.2 | 2.0 | 0.3 |
| motorolie | -0.9 | -2.0 | -1.1 |

- *wijn* en *tezgüino* horen bij *drinken* en *gemaakt*
- *bank* hoort enkel bij *geld*; *motorolie* bij geen enkele context

---

## PPMI: positive PMI

- Afkorting: **PPMI** = **P**ositive **P**ointwise **M**utual **I**nformation
- Zet alle **negatieve getallen op 0** → de matrix wordt nooit negatief

| woord | drinken | geld | gemaakt |
|---|---|---|---|
| wijn | 2.2 | 0 | 0.4 |
| tezgüino | 1.5 | 0 | 1.0 |
| bank | 0 | 2.0 | 0.3 |
| motorolie | 0 | 0 | 0 |

- Enkel de **positieve samenhangen** blijven over
- Dit is de huidige **state-of-the-art** voor embeddings vóór een neural net

---

<!-- _class: red-bg -->
# Bag-of-words

---

## Bag-of-words: het simpelste model

- Een document wordt een **onordelijke zak** (bag) van woorden
- Enkel **hoe vaak** een woord voorkomt telt, de **volgorde** doet er niet toe
- Elk document krijgt zo een **telvector** over het hele woordenboek
- Het is de **eenvoudigste vorm van vectorisatie** (stap 2 van de pijplijn)

---

## Bag-of-words: voorbeeld

- doc 1: 'de kat jaagt op de muis'
- doc 2: 'de hond jaagt de kat'

| term | doc 1 | doc 2 |
|---|---|---|
| de | 2 | 2 |
| kat | 1 | 1 |
| jaagt | 1 | 1 |
| op | 1 | 0 |
| muis | 1 | 0 |
| hond | 0 | 1 |

- doc 1 → vector (2, 1, 1, 1, 1, 0) · doc 2 → vector (2, 1, 1, 0, 0, 1)

---

## Bag-of-words in code

```python
from sklearn.feature_extraction.text import CountVectorizer

vectorizer = CountVectorizer()
bow_matrix = vectorizer.fit_transform(zinnen)
```

- Resultaat: een **sparse matrix**, één rij per zin/document
- Dat is een **document-term matrix**: het aantal per term
- Het is ook de **basis van TF-IDF** (volgende sectie)

---

## Beperkingen van bag-of-words

- **Geen volgorde**: 'de hond jaagt de kat' en 'de kat jaagt de hond' zien er identiek uit
- **Geen betekenis**: *wijn* en *drank* zijn twee volledig onafhankelijke kolommen
- **Sparse en lang**: elke vector is even lang als het hele woordenboek
- De vector hoort bij een **document**, niet bij een woord

> 💡 Word2Vec (volgende sectie) leert per **woord** een **dense** vector die wél context en betekenis vasthoudt

---

## Bag-of-words versus Word2Vec

| | bag-of-words | Word2Vec |
|---|---|---|
| niveau | document | woord |
| vector | tellen van termen | iteratief leren |
| vorm | sparse & lang | dense & kort |
| betekenis | geen | via context |
| volgorde | verloren | bewaard via window |

- Bag-of-words is **eenvoudig** en snel, een prima baseline
- Word2Vec is krachtiger, maar vraagt **meer data en tuning**

---

<!-- _class: red-bg -->
# Vectorisatie met TF-IDF

---

## TF-IDF: een gewogen vectorisatie

- Afkorting: **TF-IDF** = **T**erm **F**requency – **I**nverse **D**ocument **F**requency (termfrequentie – inverse documentfrequentie)
- **TF** (term frequency): hoe vaak een term in een document voorkomt
- **IDF** (inverse document frequency): hoe zeldzaam de term is over het hele corpus

$$TFIDF(t, d) = TF(t, d) \cdot \log\frac{N}{DF(t)}$$

- In de formule: $N$ = aantal documenten, $DF(t)$ = aantal documenten waarin term $t$ voorkomt
- Zeldzame, betekenisvolle woorden krijgen een **groot gewicht**
- Veelvoorkomende woorden (de, en, van) krijgen **weinig gewicht**

---

## TF-IDF in code

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer()
doc_vectors = vectorizer.fit_transform(documents)
```

- Resultaat: een **sparse gewogen matrix** per document
- Ideaal als input voor cosinus similariteit of BM25

[DEMO] Notebook: `notebooks/week10_NLP_Word_embeddings.ipynb`

---

<!-- _class: red-bg -->
# Word2Vec

---

## Word2Vec: het idee

- Informatie over context **willen we in de woord-vector** krijgen
- Woorden worden 'geleerd' om te 'weten' **in welke context** ze voorkomen
- Dat gebeurt via een **iteratief (stapsgewijs) proces**

---

## Word2Vec: het algoritme

1. Neem een **groot corpus** tekst
2. Ga over de tekst, **woord per woord**, met een sliding window van contextwoorden
3. Bereken voor het centrale woord de **kansen op de contextwoorden**
4. Pas de **vector van dat woord** aan

---

## Word2Vec: iteratief proces

```mermaid
flowchart TD
    C[Groot corpus] --> W[Sliding window]
    W --> P[Kansen contextwoorden]
    P --> V[Vector aanpassen]
    V -. volgende stap .-> W
```

- Elke stap verschuift het venster één woord verder

---

## Voorbeeld: sliding window

- 'In onze tuin jaagt de kat op een muis'
- Centraal woord: *jaagt* ($w_t$)
- Context (2-sized window): *tuin*, *de*, *kat*, *op*
- Voor elk contextwoord berekenen we de kans $P(w_{t+j} \mid w_t)$

---

## Skip-Gram: centrale woord voorspelt context

- Word2Vec kent **twee modellen**
- **Skip-Gram** (de focus van deze les): geef het **centrale woord**, voorspel de **contextwoorden**
- Hiervoor berekenen we voor elke context de kans $P(w_{t+j} \mid w_t)$
- Het andere model, **CBOW** (continuous bag-of-words), doet het **omgekeerde**: contextwoorden → centraal woord

```mermaid
flowchart LR
    C["centraal woord: jaagt"] --> T["context: tuin"]
    C --> D["context: de"]
    C --> K["context: kat"]
    C --> O["context: op"]
```

---

## Skip-Gram: één trainingspaar per contextwoord

- Zin: 'In onze tuin jaagt de kat op een muis', 2-sized window rond *jaagt*

| centraal woord $w_t$ | contextwoord $w_{t+j}$ |
|---|---|
| jaagt | tuin |
| jaagt | de |
| jaagt | kat |
| jaagt | op |

- Elk rijtje is **1 trainingsvoorbeeld** van Skip-Gram
- Doel per paar: de kans $P(w_{t+j} \mid w_t)$ zo **hoog mogelijk**, de cost zo **laag mogelijk**

---

## Skip-Gram versus CBOW

| | Skip-Gram | CBOW |
|---|---|---|
| input | centraal woord | contextwoorden |
| target | contextwoorden | centraal woord |
| tempo | trager (update per paar) | sneller |
| zeldzame woorden | beter | zwakker |
| frequente woorden | goed | erg goed |

> 💡 In Gensim kies je Skip-Gram met `sg=1`; zonder `sg` wordt **CBOW** getraind

---

## Objective function: likelihood

$$L(\theta) = \prod_{t=1}^{T} \prod_{-m \le j \le m,\ j \neq 0} P(w_{t+j} \mid w_t, \theta)$$

- $T$ = lengte van het corpus
- $m$ = grootte van het sliding window
- $\theta$ = te optimaliseren parameters, dat zijn **de word embeddings**

---

## Objective function: cost functie

$$J(\theta) = -\frac{1}{T} \log L(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \sum_{j} \log\big(P(w_{t+j} \mid w_t, \theta)\big)$$

- Deze **cost functie** wil Word2Vec minimaliseren
- Leeswijzer: 'ga over alle tekst', 'met een sliding window van grootte m', 'bereken de kans op het contextwoord gegeven het centrale woord'

---

## De kans berekenen: softmax

- Elk woord heeft **2 vectoren** in de embedding
- Als **centraal woord**: $v_w$; als **context woord**: $u_w$

$$P(w_{t+j} \mid w_t) = \frac{\exp\big(u_{w_{t+j}}^{\mathsf T} \cdot v_{w_t}\big)}{\sum_{w \in V} \exp\big(u_w^{\mathsf T} \cdot v_{w_t}\big)}$$

- Dot product van de vectoren: **hoe gelijkaardig zijn ze**
- Normalisatie over **heel het woordenboek**

> 💡 Dit is een softmax functie, die komt vaak terug in NLP (en in deep learning)

---

## Berekening: 'tuin jaagt'

$$P(\text{tuin} \mid \text{jaagt}) = \frac{\exp\big(u_{\text{tuin}}^{\mathsf T} \cdot v_{\text{jaagt}}\big)}{\sum_{w \in V} \exp\big(u_w^{\mathsf T} \cdot v_{\text{jaagt}}\big)}$$

- $u_{\text{tuin}}$ = de **context vector**
- $v_{\text{jaagt}}$ = de **'centrale' vector**

---

## Word2Vec: training

- Trainen = een **zo goed mogelijke word embedding** vinden (de parameters)
- De cost functie zo **laag mogelijk** krijgen over een heel corpus
- Kan **woord per woord** met gradient descent
- Efficiënter alternatief: **negative sampling**

---

## Word2Vec: gradient descent

$$\theta^{\text{nieuw}} = \theta^{\text{oud}} - \alpha \nabla_\theta J(\theta)$$

- $\alpha$ = de leerratio
- Per paar 'centraal woord + contextwoord' worden de vectoren aangepast

---

## Gradient descent: het paar 'tuin jaagt'

$$J_{t,j}(\theta) = -\big(u_{\text{tuin}}^{\mathsf T} \cdot v_{\text{jaagt}}\big) + \log \sum_{w \in V} \exp\big(u_w^{\mathsf T} \cdot v_{\text{jaagt}}\big)$$

- Hangt enkel af van **alle contextvectoren** en **1 centrale woordvector** (*jaagt*)
- Effect: *tuin* en *jaagt* komen **dichter** bij elkaar, alle andere woorden **verder weg**

---

## Word2Vec: inefficiënt

- De procedure **werkt**, maar is **inefficiënt**
- Bij elke stap moet **heel het vocabularium** geüpdatet worden

---

## Negative sampling

- Neem een **willekeurige deelselectie** van de contextwoorden
- Beperk de 'negatieve updates' tot die **subset**, vandaar de naam
- Steunt op: een willekeurig woord heeft **bijna nooit iets** te maken met het centrale woord

---

## Hyperparameters

- **Skip-Gram** (centraal woord → contextwoorden) met negative sampling
- Negative samples: kleine datasets **15-20**, grote datasets **2-5**
- Embedding dimensionaliteit: **300**, varianten zoals 100 of 50
- Sliding window (context): **5-10**
- Kleine windows geven **inwisselbare** woorden, grote windows **verwante** woorden

---

## Word2Vec in code

```python
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize

tokenized_corpus = [word_tokenize(sentence.lower()) for sentence in corpus]
model = Word2Vec(sentences=tokenized_corpus, vector_size=100,
                 window=5, min_count=1, workers=4, sg=1)
```

- `vector_size` en `window` zijn de hyperparameters van hierboven
- `sg=1` selecteert **Skip-Gram**; zonder `sg` traint Gensim **CBOW**
- Corpus eerst **lowercase en tokeniseren** met NLTK

[DEMO] Notebook: `notebooks/week10_NLP_Word_embeddings.ipynb`

---

## Verdieping: The Illustrated Word2Vec

- Aanrader: **'The Illustrated Word2Vec'** van Jay Alammar (2019)
- Legt het algoritme uit met **heldere visualisaties**
- https://jalammar.github.io/illustrated-word2vec/

---

<!-- _class: red-bg -->
# Andere embeddings

---

## GloVe: global vectors

- **GloVe** leert vectoren uit **wereldwijde co-occurrence statistieken**
- Bouwt een matrix met **hoe vaak woorden samen voorkomen** in het corpus
- Dimensionaliteitsreductie op die matrix levert de vectoren
- Vergelijkbaar resultaat als Word2Vec, met een **andere trainingsaanpak**

---

## fastText: subwoorden

- Leert naast elk woord ook **deelwoorden**: subwoorden (char n-grams)
- Een woord wordt voorgesteld door de **som van zijn subwoorden**
- Kan **onbekende woorden** (OOV) toch een vector geven
- Handig voor talen met veel **vervoegingen en verbuigingen**

---

## Overzicht van embedding methoden

| methode | aanpak | pluspunt |
|---|---|---|
| bag-of-words | telvector per document | eenvoudig en snel |
| count-based / PPMI | contextmatrix | betekenis via context |
| TF-IDF | gewogen telling | relevantie per document |
| Word2Vec | neurale context | dense en semantische relaties |
| GloVe | globale co-occurrence | snel en goed bij groot corpus |
| fastText | subwoorden | kan onbekende woorden aan |

---

<!-- _class: red-bg -->
# Transformer embeddings

---

<!-- _class: interest-slide -->

## Contextuele embeddings

- Klassieke embeddings geven **1 vaste vector per woord**
- **Transformer embeddings** (bv. BERT) geven een vector **per context**
- Bv. *bank* in 'de leuning van de bank' en in 'het geld op de bank' krijgt een **andere vector**
- **Pre-trained** op gigantische corpora, het model zelf train je niet
- Dit is **stap 4** in de NLP-pijplijn (deep learning), hier ter kennisname
- De transformerarchitectuur komt uit de **baanbrekende paper 'Attention Is All You Need'** (Vaswani et al., 2017): https://arxiv.org/abs/1706.03762

> 📌 Klassieke embeddings zitten óók als **eerste laag** in transformer modellen

---

<!-- _class: red-bg -->
# Semantic space

---

## Semantic space

- **Nearest neighbours**: woorden met gelijkaardige betekenis liggen dicht bij elkaar
- **Lineariteit** van de vectorruimte:

$$\text{King} - \text{Man} + \text{Woman} \approx \text{Queen}$$

- Een eigenlijk **bijna ongelooflijk resultaat**

[DEMO] Notebook: `nlp/word2vec_RAG/Word_embeddings.ipynb`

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

[DEMO] Notebook: `nlp/word2vec_RAG/Word_embeddings.ipynb`

---

## BM25: klassieke retrieval

- **BM25** sorteert documenten op relevantie voor de **zoektermen**
- Bouwt voort op het **TF-IDF**-idee, met twee aanpassingen
- **lengtenormalisatie**: korte documenten scoren hoger dan lange
- **saturatie**: hoe vaker een term voorkomt, hoe minder extra gewicht
- In de praktijk: **hybride zoeken** = BM25 (keywords) + embeddings (betekenis)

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

[DEMO] Notebook: `nlp/word2vec_RAG/Word_embeddings.ipynb`

---

<!-- _class: red-bg -->
# Samenvatten

---

## Best practices (Week 11)

- Gebruik **nooit one-hot encoding** als word embedding
- Count-based, **PPMI** en **TF-IDF** leveren sparse vectoren; TF-IDF weegt op zeldzaamheid
- Word2Vec: kies **Skip-Gram** (`sg=1`) en hyperparameters bewust, **window 5-10**, dimensie **300**, negative samples **2-5** tot **15-20**
- Lowercase en tokeniseer het corpus **consequent** vóór het trainen (NLTK)
- Test de embedding **semantisch**: nearest neighbours en analogieën
- Voor RAG: embed query en documenten met **dezelfde** functie; combineer met **BM25**

---

## Kernpunten

- NLP-pipeline: **preprocessing → tokenisatie → vectorisatie → embedding**
- Bag-of-words / count-based / PPMI / TF-IDF: **statistische** vectoren; Word2Vec leert **iteratief** via softmax-kansen
- **GloVe** en **fastText**: andere manieren om dense embeddings te leren, fastText kent ook onbekende woorden
- **Transformer embeddings** zijn contextueel en passen in stap 4 (deep learning)
- **Semantic search**: query en documenten in dezelfde ruimte, top-k via cosinus; **BM25** voor keywords
- **LangChain** verpakt de RAG-pijplijn in bouwstenen (loaders, vector stores, retrievers, chains)

---

## Vragen?
