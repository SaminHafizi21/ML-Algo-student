# Week 12 — NLP: Text Classification / Sentiment Analysis

> Notebooks: `nlp/sentiment_analysis/sentiment_analysis.ipynb`

## Sentiment analyse

- De taak om, gegeven een tekst, in te schatten waar deze tekst over gaat, bv. door er labels op te kleven: positief of negatief, …
- Typevoorbeeld: reviews van Amazon, waar een model getraind is om aan te geven of het een positieve of negatieve review is.

## Soorten classificatie van tekst

- **Binary class**: 2 klasses, elke tekst valt in 1 van de 2 — spam/ham is het meest gekende voorbeeld.
- **Multiclass**: meer dan 2 klasses, elke tekst heeft exact 1 klasse.
- **Multilabel**: meer dan 2 labels, elk item kan meerdere labels hebben (denk aan 'tags' op sociale media).
- Wij focussen op **single-label classification**: exact 1 label per tekst.
- Voorbeeld: de DBPedia Dataset 2014 classificeert encyclopedie-entries met 1 label (bv. 'city' op de Cambridge-entry).

## Werking

- Een classifier neemt een document $(x_1, \dots, x_n)$ waarbij $x_i$ een token is; de output is een label $k$.
- De classifier zet de tokens om in een vector en rekent daarmee. Twee soorten modellen:
  - **Generatieve modellen**: zoeken het label $k$ met de grootste kans
  - **Discriminatieve modellen**: leren enkel de decision surface
- Drie klassieke tekst classifiers: **Naive Bayes** (herhaling), **Maximum Entropy Classifier** (= logistic regression), **SVM** voor tekst.

## Naive Bayes (herhaling)

- Conditionele kans: $P(A|B) = \frac{P(A \& B)}{P(B)}$; regel van Bayes: $P(A|B) = \frac{P(B|A)P(A)}{P(B)}$.
- In ML: B = data/feiten, A = het label → we willen $P(\text{label} \mid \text{data})$ berekenen.
- Spamvoorbeeld: $P(\text{mt}\mid\text{spam})=0.4$, $P(\text{mt}\mid\neg\text{spam})=0.0001$, $P(\text{spam})=0.45$ → Bayes → de classifier kiest het label met de grootste kans (spam).
- Meerdere woorden: product van de kansen per token; kies het label met de grootste teller.
- **Bag of Words (BOW)**: de plaats waar een woord voorkomt doet er niet toe; je kan wel tellen hoe vaak elk woord voorkomt om labels te plakken. In het vorige stuk over word embeddings deed de volgorde er wél toe — dit is een keuze afhankelijk van het model. BOW kan je bekijken als een soort embedding, eenvoudiger dan de cosine-similarity embedding.
- **Wat als je de kansen nog niet kent?** Bereken ze zelf op basis van vorige emails en hun labels:
  - $P(y=k)$: verhouding van documenten met label $k$
  - $P(x_i \mid y=k) = \frac{\#(x_i, y=k)}{\sum_j \#(x_j, y=k)}$ met $\#(x_i, y=k)$ = aantal keer dat token $x_i$ opduikt in documenten met label $k$
  - **Probleem**: als $P(x_i \mid y=k) = 0$ wordt het hele product 0 → **oplossing**: tel een klein getal $\delta$ op:
    $$P(x_i \mid y=k) = \frac{\delta + \#(x_i, y=k)}{\sum_j (\delta + \#(x_j, y=k))}$$
    De grootte van $\delta$ wordt bepaald in functie van de documentgrootte; beschouw het als parameter en schat het met cross-validatie.
- **Waarom 'naief'?** De kansen van woorden samen en apart zijn niet onafhankelijk; in de praktijk werkt de classifier vrij goed, dus we negeren dit.

```python
from nltk.classify import NaiveBayesClassifier

## Maximum Entropy Classifier (= logistic regression)

- Verkrijg $h = (f_0, f_1, \dots, f_n)$, een feature representatie van de input (BOW is een optie, andere dingen kunnen ook); per conventie is $f_0 = 1$.
- Neem gewichten $w_0^{(i)}, \dots, w_n^{(i)}$ voor elk van deze features, per klasse $i$; neem het inproduct $w_i h = w_0^{(i)} + w_1^{(i)} f_1 + \cdots + w_n^{(i)} f_n$.
- Kansen:

$$P(y=k \mid h) = \frac{\exp(w_k h)}{\sum_{i=1} \exp(w_i h)}$$

  → opnieuw een **softmax** functie.

### Training

- Kies de gewichten zodanig dat de trainingdata optimaal is in die kansverdeling:

$$w^* = \arg\max_w \sum_i \log\big(P(y = y_i \mid x_i)\big)$$

  - $y_i$ is het JUISTE, gekende label van tekst $x_i$.
- **Waarom de log?** $\frac{d}{dx}\log f(x) = \frac{1}{f(x)} \cdot \frac{df}{dx}$ — als $f(x)$ klein is, wordt de factor van de afgeleide vergroot; dit versnelt gradient descent. Bovendien verandert het logaritme een product in een som, wat numeriek stabieler is.
- Achterliggend wordt gradient descent gebruikt om de tegengestelde functie te minimaliseren — hetzelfde als het minimaliseren van **cross-entropy loss** (vandaar de naam).

## Naive Bayes vs Maximum Entropy

| Naive Bayes | Maximum Entropy |
|---|---|
| **Voordeel**: heel simpel, heel snel, makkelijk interpreteerbaar | **Voordeel**: nog steeds redelijk simpel, makkelijk interpreteerbaar, niet 'naief'! |
| **Nadeel**: 'naief', BOW kan een te simpele veronderstelling zijn | **Nadeel**: een stuk langzamer om te trainen; representatie/vectorisatie van de tekst nog zelf te doen/laten doen/leren |

## SVM voor sentiment analysis

- Een SVM kan ook voor multiclass classification (niet voor multilabel) — zie de les over SVM in week 2.
- De basis features kunnen zijn:
  - **Bag Of Words**
  - **Bag Of n-grams**: n woorden worden samengenomen als 1 token

## Beste praktijken (Week 12)

- Kies single-label classificatie als elk document exact één label heeft; gebruik multilabel-technieken alleen voor tagging.
- Gebruik BOW (of bag-of-n-grams) als feature representatie; onthoud dat BOW de woordvolgorde negeert — kies dit bewust.
- Voeg smoothing ($\delta$) toe bij Naive Bayes om nulkansen te vermijden; schat $\delta$ via cross-validatie.
- Maximum Entropy traint via softmax + cross-entropy (gradient descent): het log versnelt gradient descent en maakt de berekening numeriek stabieler.
- Heel simpele/snelle baseline? Naive Bayes. Betere kwaliteit en tijd om te trainen? Maximum Entropy of SVM (met n-grams voor context).

## Kernpunten

- Text classificatie: binary / multiclass / multilabel; hier single-label.
- Naive Bayes: generatief, BOW, product van kansen met Laplace-smoothing $\delta$; "naief" maar snel en effectief.
- Maximum Entropy = logistic regression: softmax over gewogen features, getraind door log-likelihood te maximaliseren (cross-entropy te minimaliseren).
- SVM met BOW of bag-of-n-grams als derde klassieke optie voor tekst.
naive_bayes_classifier = NaiveBayesClassifier.train(train_set)
# de library verwacht als trainingset tupels: (featureset, label)
```