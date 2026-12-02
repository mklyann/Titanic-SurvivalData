# Titanic

Projet de data science sur le dataset du Titanic : essayer de prédire si un passager a survécu ou non au naufrage à partir des infos qu'on a sur lui (classe, sexe, âge, prix du billet, famille à bord...).

C'est un classique, mais c'est un bon terrain pour faire tout le chemin d'un projet : exploration, nettoyage, création de variables, comparaison de modèles et évaluation.

## Les données

Le fichier `data/titanic.csv` correspond au jeu "train" de Kaggle : 891 passagers, 12 colonnes.

| Colonne | Description |
|---|---|
| PassengerId | identifiant |
| Survived | 0 = décédé, 1 = survivant (la cible) |
| Pclass | classe du billet (1, 2, 3) |
| Name | nom complet, avec le titre (Mr, Mrs, Miss...) |
| Sex | sexe |
| Age | âge |
| SibSp | nb de frères/soeurs/conjoint à bord |
| Parch | nb de parents/enfants à bord |
| Ticket | numéro de billet |
| Fare | prix payé |
| Cabin | numéro de cabine |
| Embarked | port d'embarquement (C = Cherbourg, Q = Queenstown, S = Southampton) |

Valeurs manquantes : `Age` (177, soit ~20 %), `Cabin` (687, soit 77 %) et `Embarked` (2).

## Organisation

```
titanic/
├── data/
│   └── titanic.csv
├── explore.py       analyse exploratoire (sortie console)
├── features.py      nettoyage + feature engineering
├── train.py         entraînement, validation croisée, tuning, évaluation
├── resultats.txt    sortie de train.py
├── requirements.txt
└── README.md
```

## Lancer le projet

```
pip install -r requirements.txt
python explore.py
python train.py
```

`train.py` met environ 1 min 30 à tourner à cause des GridSearch. Il réécrit `resultats.txt` à chaque exécution.

## Exploration

Quelques chiffres qui ressortent de `explore.py` :

- Seulement **38,4 %** des passagers ont survécu, donc un modèle qui répond "décédé" à tout le monde fait déjà ~62 %. C'est la baseline à battre.
- Le sexe est de loin le facteur le plus marqué : **74,2 %** de survie chez les femmes contre **18,9 %** chez les hommes.
- La classe compte beaucoup aussi : 63 % en 1re, 47,3 % en 2e, 24,2 % en 3e.
- En croisant les deux, ça devient très net : 96,8 % des femmes de 1re classe ont survécu, contre 13,5 % des hommes de 3e.
- Les enfants de moins de 12 ans s'en sortent mieux (58 %) que les autres tranches d'âge. Les plus de 60 ans sont les moins bien lotis (22,7 %).
- Pour la taille de famille, c'est pas linéaire : voyager seul donne 30,4 %, une famille de 2 à 4 personnes entre 55 et 72 %, et au delà de 5 ça chute fortement (0 % pour les familles de 8 et 11).
- Avoir un numéro de cabine renseigné est lié à une survie bien plus haute (66,7 % contre 30 %). C'est surtout un effet de la classe, les cabines connues sont majoritairement en 1re.
- Les passagers embarqués à Cherbourg survivent plus (55,4 %), là aussi en partie parce qu'il y avait plus de 1re classe parmi eux.

## Préparation des données

Tout est dans `features.py`.

- **Titre** : extrait du nom ("Braund, Mr. Owen Harris" donne "Mr"). Mlle et Ms sont regroupés avec Miss, Mme avec Mrs, et les titres rares (Dr, Rev, Col, Countess...) dans une catégorie "Rare". Le titre est intéressant parce qu'il mélange sexe, âge et statut social (Master = jeune garçon).
- **Age** : les valeurs manquantes sont remplacées par la médiane du groupe (titre, classe). C'est plus fin qu'une médiane globale, par exemple un "Master" de 3e classe n'a pas le même âge qu'un "Mr" de 1re.
- **FamilySize** = SibSp + Parch + 1, et **IsAlone** si la famille vaut 1.
- **HasCabin** (cabine renseignée ou pas) et **Deck** à partir de la première lettre de la cabine, regroupée en ABC / DE / FG / U (inconnu) vu le peu de données par pont.
- **Fare_log** : log(1 + prix) car la distribution est très asymétrique (de 0 à 512).
- **Child** : âge < 14.
- **Embarked** : les 2 valeurs manquantes sont mises à "S", le port le plus fréquent.
- Encodage one-hot pour Title, Embarked et Deck. Sex est passé en 0/1.

Point important : les médianes (âge, prix) sont calculées **uniquement sur le jeu d'entraînement** puis appliquées au jeu de test, pour ne pas faire fuiter d'info du test dans le train.

Au final on a 20 variables.

## Modélisation

Découpage 80/20 stratifié (712 passagers en train, 179 en test), avec `random_state=42` pour que ce soit reproductible.

### Validation croisée (5 folds sur le train)

| Modèle | Accuracy moyenne | Écart-type |
|---|---|---|
| Baseline (classe majoritaire) | 0,6166 | 0,0027 |
| Régression logistique | 0,8301 | 0,0279 |
| KNN (k=9) | 0,8020 | 0,0410 |
| Arbre de décision (profondeur 5) | 0,8203 | 0,0373 |
| Random Forest | 0,8259 | 0,0333 |
| Gradient Boosting | 0,8216 | 0,0226 |
| SVM (RBF) | 0,8259 | 0,0382 |

Tous les modèles battent largement la baseline. Ils sont aussi tous assez proches les uns des autres (entre 80 et 83 %), ce qui est assez logique vu la taille du dataset.

### Optimisation des hyperparamètres

J'ai fait un GridSearch sur les trois modèles qui me semblaient avoir le plus de marge :

| Modèle | Accuracy CV | Meilleurs paramètres |
|---|---|---|
| Random Forest | 0,8385 | max_depth=8, max_features=0.5, min_samples_leaf=1, n_estimators=200 |
| Gradient Boosting | 0,8427 | learning_rate=0.03, max_depth=4, n_estimators=200, subsample=0.8 |
| SVM | 0,8441 | C=3, gamma=scale |

### Résultats sur le jeu de test

| Modèle | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| **Régression logistique** | **0,8436** | 0,8060 | **0,7826** | **0,7941** | **0,8667** |
| Random Forest (tuné) | 0,8045 | 0,8036 | 0,6522 | 0,7200 | 0,8464 |
| Gradient Boosting (tuné) | 0,8268 | **0,8167** | 0,7101 | 0,7597 | 0,8503 |
| SVM (tuné) | 0,7933 | 0,7857 | 0,6377 | 0,7040 | 0,8398 |

Matrice de confusion de la régression logistique (179 passagers) :

| | Prédit décédé | Prédit survivant |
|---|---|---|
| Réellement décédé | 97 | 13 |
| Réellement survivant | 15 | 54 |

Ce qui est intéressant ici, c'est que **le modèle le plus simple est celui qui généralise le mieux**. Les modèles tunés gagnaient 1 à 2 points en validation croisée, mais sur le test ils font moins bien que la régression logistique. Le GridSearch a sûrement un peu sur-ajusté les paramètres aux folds du train. Avec seulement 179 passagers en test, un point d'accuracy correspond à moins de 2 personnes, donc il faut aussi rester prudent sur les écarts.

On voit aussi que les modèles à base d'arbres et le SVM ont un recall plus faible : ils ratent plus de survivants (20 à 25 faux négatifs contre 15 pour la régression logistique).

### Variables les plus importantes

Importance dans le Random Forest :

| Variable | Importance |
|---|---|
| Title_Mr | 0,190 |
| Sex | 0,189 |
| Fare_log | 0,161 |
| Age | 0,136 |
| Pclass | 0,076 |
| FamilySize | 0,071 |
| Deck_U | 0,033 |
| HasCabin | 0,023 |

Coefficients de la régression logistique (variables standardisées, donc comparables entre elles) :

- ce qui augmente les chances de survie : être une femme (+0,82), le prix du billet (+0,44), le titre Mrs (+0,42), le pont D ou E (+0,36), le titre Master (+0,30)
- ce qui les diminue : la taille de la famille (-0,82), la classe (-0,47, donc plus on descend en classe plus c'est mauvais), l'âge (-0,47), le titre Mr (-0,44), cabine inconnue (-0,28)

Les deux modèles racontent la même histoire que l'exploration : le "les femmes et les enfants d'abord" se retrouve très clairement, et le niveau social (classe, prix du billet, cabine) joue beaucoup.

## Conclusion

Le modèle retenu est la **régression logistique**, avec **84,4 % d'accuracy** sur le jeu de test et une AUC de 0,867, contre 61,6 % pour la baseline. En plus d'être le meilleur sur le test, il est simple, rapide et facile à interpréter, ce qui n'est pas négligeable.

## Limites et pistes

- Le dataset est petit (891 lignes), les résultats bougent de quelques points selon le découpage train/test. Une validation croisée répétée donnerait une estimation plus stable.
- Je n'ai pas utilisé la colonne `Ticket`. Des passagers avec le même ticket voyageaient ensemble (amis, domestiques), ça pourrait servir à construire des groupes plus précis que FamilySize.
- On pourrait tester un modèle de vote ou de stacking entre la régression logistique et le gradient boosting.
- Le seuil de décision est à 0,5 par défaut. Selon ce qu'on veut privilégier (rater moins de survivants par exemple), on pourrait l'ajuster.
- L'imputation de l'âge reste approximative, un modèle de régression dédié pourrait faire mieux.
