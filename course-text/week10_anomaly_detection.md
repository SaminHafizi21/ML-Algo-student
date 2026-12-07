# Week 10 — Anomaly Detection

> Notebooks: `anomaly_detection/anomaly_detection.ipynb`, `data_drift_oplossing.ipynb`, `anomaly_detection_oefening.ipynb`

## Waarom outliers detecteren?

- In veel problemen is outlier-detectie belangrijker dan de courante zaken:
  - Fraudedetectie
  - Menselijke fouten
  - Data corruptie
  - Of het is nodig om de datastroom erna te verbeteren
- Historisch voorbeeld: de **tulpenmanie** (Nederland, 1634–1637) — de prijs van een tulpenbol nam belachelijke proporties aan (tot het 10-jarig loon van een vakman). Vaak aangehaald als de eerste echte beursbubbel; bubbels komen nog altijd voor (.com-crisis rond 2000, financiële crisis 2007 met de val van Lehman Brothers).
- Beurskoersen voorspellen is zéér moeilijk — maar je kan wel vaststellen of de omstandigheden uitzonderlijk zijn; er zijn algoritmes die bij zulke omstandigheden beslissen om te (ver)kopen.

## Soorten anomalieën

1. **Losse outliers** — de meest gekende vorm
2. **Plotse events** — beurscrashes, COVID, stukgaan van een machine, …
3. **Data drift** — langzaam wijzigen van het gedrag van de data (bv. meer mensen nemen de fiets → het patroon van weggebruikers verandert langzaam)

## Technieken voor losse outliers

- **Unsupervised**: Isolation Forest, Local Outlier Factor, Robust Covariance
- **Supervised**: One-class SVM

### Isolation Forest (unsupervised)

- Werkt onderliggend op basis van een soort random forest; geen nood aan bepaalde structuur van de dataset — werkt zeer algemeen.

```python
from sklearn.ensemble import IsolationForest
clf = IsolationForest(contamination=0.05, random_state=42)
y_pred = clf.fit_predict(X)
```

- **Voordelen**: efficiënt (heel snel, grote datasets), schaalbaar (ook meerdimensionaal), simpel, geen voorwaarden over de verdeling van de data.
- **Nadelen**: hyperparameter tuning nodig — de `contamination`-parameter (je moet op voorhand weten hoeveel anomalieën je typisch verwacht); werkt goed voor geïsoleerde gevallen, niet voor groepjes data die zich vreemd gedragen; niet makkelijk te interpreteren waarom iets als anomalie gelabeld is.

### Local Outlier Factor (LOF) — unsupervised

- Kijkt naar de lokale buren en berekent daarop een **lokale dichtheid**; punten met lage lokale dichtheid worden als outliers aangeduid.

```python
from sklearn.neighbors import LocalOutlierFactor
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05)
y_pred = lof.fit_predict(X)
```

- **Voordelen**: gevoelig voor lokale anomalieën; ongevoelig voor ruis; schaalbaar (tot op zekere hoogte); interpretabel (per punt de LOF-score opvragen — zelf kijken of het heel duidelijk of nipt is).
- **Nadelen**: niet bruikbaar voor heel grote datasets (computationeel duur); gevoelig aan hyperparameters die moeilijk in te schatten zijn (`n_neighbors`, `contamination`); bij multimodale data is het niet zeker of het algoritme sommige modi als anomalieën labelt; geen globale context — het lokale karakter is meteen het grote nadeel.

### Robust Covariance / Elliptic Envelope — unsupervised

- Werkt **enkel voor multinormaal verdeelde datasets** (alle features normaal verdeeld, geen onderlinge correlatie).
- Meet punten die volgens de **Mahalanobis-afstand** te ver van het centrum liggen en labelt die (visuele interpretatie mogelijk).

```python

### One-class SVM — supervised

- SVM waarbij we classificatie doen tussen normale (1) en abnormale (−1) data als labels.
- Bij supervised kan je hyperparameter tuning doen!

```python
from sklearn.svm import OneClassSVM
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer, f1_score
param_grid = {'nu': np.linspace(0.01, 0.5, 20)}
svm = OneClassSVM(kernel='rbf')
scorer = make_scorer(f1_score, pos_label=-1)   # zelf aangeven hoe we meten
grid_search = GridSearchCV(svm, param_grid, cv=5, scoring=scorer)
grid_search.fit(X, y)
best_svm = OneClassSVM(nu=grid_search.best_params_['nu'], kernel='rbf')
y_pred = best_svm.fit(X).predict(X)
```

- **Voordelen**: voor de hand liggende keuze als data gelabeld is; zeer performant (een SVM is zeer performant); geen eisen qua vorm van de dataset.
- **Nadelen**: data moet gelabeld zijn.

## Statistische testen (herhaling p-waarde)

- Om bepaalde detectors te gebruiken moet je checken of de data aan voorwaarden voldoet → statistische tests. Een statistische test heeft altijd:
  - een **null-hypothese $H_0$** en een alternatieve hypothese (het tegengestelde van $H_0$)
  - de test berekent een **teststatistiek** en kijkt hoe waarschijnlijk die is als de data aan $H_0$ voldoet → de **p-waarde**
- Interpretatie: $p > 0.05$: de null-hypothese kan best waar zijn; $p < 0.05$: het is té toevallig dat de data aan $H_0$ zou voldoen → de alternatieve hypothese is waar.
- Je moet goed weten wat de null-hypothese is om de test te kunnen gebruiken; het berekenen van de p-waarde kan een library doen.

### Testen

- **Normaliteit 1 variabele — Shapiro-Wilk** (null-hypothese: data komt uit een normale verdeling):
  ```python
  from scipy.stats import shapiro
  statistic, p_value = shapiro(sample_data)
  ```
- **Normaliteit >1 variabelen — Anderson-Darling**:
  ```python
  from scipy.stats import anderson
  result = anderson(sample_data_2d.flatten())
  # result.statistic, result.critical_values, result.significance_level
  ```
- **2 datasets vergelijken — Kolmogorov-Smirnov** (null-hypothese: de samples komen uit dezelfde verdeling):
  ```python
  from scipy.stats import ks_2samp
  statistic, p_value = ks_2samp(sample1, sample2)
  ```

## Data drift

- De wereld verandert elke dag (een klein beetje) — data dus ook. Op termijn kunnen aannames van modellen plots niet meer geldig zijn (bv. men dacht vroeger dat IPv4 voldoende zou zijn voor alle IP-adressen).
- **Monitoren**:
  - Summary statistics van inkomende data in het oog houden (gemiddelde, variantie over de tijd; kijk ook af en toe naar een histogram)
  - Model performantie in de gaten houden (accuracy mag na verloop van tijd niet te veel dalen; ook de confusion matrix voor classificatieproblemen)
  - Statistische tests: check of nieuwe data nog uit dezelfde verdeling lijkt te komen als de oude — **Kullback-Leibler Divergence**, **K-Sample Anderson-Darling Test**

### Feature drift vs concept drift

- **Feature drift**: de inputdata wijzigt, maar niet de relatie tussen input en output. Bv. (regenmodel België): het klimaat wijzigt — overstromingen Vesdervallei juli 2021, Ijzerbekken nov. 2023, droogte zomer 2018 / lente 2011, …
- **Concept drift**: de relatie tussen input en output wijzigt. Bv. Blue deal: we willen in België anders omspringen met regenval, dijken (niet) verhogen — fundamentele wijzigingen in wat we van een regenmodel willen.

## Beste praktijken (Week 10)

- Kies je detector op basis van je data: multinormaal verdeeld → Elliptic Envelope; lokale anomalieën → LOF; grote datasets/snelheid → Isolation Forest; gelabelde data → One-class SVM met tuning.
- Schat de `contamination`-parameter vooraf in (hoeveel anomalieën verwacht je typisch?).
- Check de verdelingsvoorwaarden eerst met statistische tests (Shapiro-Wilk, Anderson-Darling) — ken je null-hypothese!
- Monitor data drift continu: summary statistics, model performantie en statistische tests (KL-divergence, K-sample Anderson-Darling).
- Onderscheid feature drift (inputdata wijzigt) van concept drift (de relatie input→output wijzigt) — ze vragen een andere reactie.

## Kernpunten

- 3 soorten anomalieën: losse outliers, plotse events, data drift.
- Unsupervised detectors: Isolation Forest (snel, schaalbaar), LOF (lokaal), Elliptic Envelope (enkel Gaussisch); supervised: One-class SVM.
- Statistische tests (p-waarde, $H_0$) valideren de voorwaarden; drift wordt gemonitord via statistics, performantie en tests.
from sklearn.covariance import EllipticEnvelope
robust_cov = EllipticEnvelope(contamination=0.05)
y_pred = robust_cov.fit(X).predict(X)
```

- **Voordelen**: robuust voor outliers (werkt ook bij sterk gecontamineerde datasets); visueel interpreteerbaar; tamelijk goed schaalbaar.
- **Nadelen**: enkel goed als de onderliggende data Gaussisch verdeeld is (belangrijke, beperkende voorwaarde); de contaminatie-parameter moet ongeveer gekend zijn.