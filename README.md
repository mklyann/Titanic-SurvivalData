# Titanic - prédiction de survie

Le but : à partir des infos sur un passager du Titanic (classe, sexe, âge, prix du billet, famille à bord...), prédire s'il a survécu ou non.

Je sais que c'est un peu le "hello world" de la data science, mais justement je voulais un dataset que je connaissais pour me concentrer sur la démarche complète, de l'exploration jusqu'à l'évaluation des modèles, sans me perdre dans la récupération des données.

## Données

J'ai utilisé le fichier train de la compétition Kaggle (`data/titanic.csv`) : 891 passagers et 12 colonnes.

| Colonne | Signification |
|---|---|
| PassengerId | identifiant |
| Survived | 0 = décédé, 1 = survivant, c'est ce qu'on cherche à prédire |
| Pclass | classe du billet (1, 2 ou 3) |
| Name | nom complet, titre compris (Mr, Mrs, Miss...) |
| Sex | sexe |
| Age | âge |
| SibSp | frères/soeurs/conjoint à bord |
| Parch | parents/enfants à bord |
| Ticket | numéro du billet |
| Fare | prix payé |
| Cabin | numéro de cabine |
| Embarked | port d'embarquement (C = Cherbourg, Q = Queenstown, S = Southampton) |

Il manque des valeurs sur 3 colonnes : l'âge (177 passagers, à peu près 20 %), la cabine (687, donc 77 % du dataset, presque inutilisable telle quelle) et le port d'embarquement (juste 2).

## Contenu du repo

- `data/titanic.csv` : les données
- `explore.py` : l'analyse exploratoire, tout s'affiche dans la console
- `features.py` : nettoyage et création des variables
- `train.py` : entraînement des modèles, validation croisée, GridSearch et évaluation finale
- `resultats.txt` : ce que sort `train.py`
- `requirements.txt`

Pour lancer :

```
pip install -r requirements.txt
python explore.py
python train.py
```

`train.py` prend un peu plus d'une minute chez moi, c'est surtout les GridSearch qui sont longs. Il réécrit `resultats.txt` à chaque fois.

## Ce que montre l'exploration

Premier truc à avoir en tête : seulement 38,4 % des passagers ont survécu. Du coup un modèle qui dit "décédé" pour tout le monde a déjà environ 62 % de bonnes réponses, et c'est ce score là qu'il faut battre, pas 50 %.

Sans surprise, le sexe est ce qui joue le plus. 74,2 % des femmes ont survécu contre 18,9 % des hommes. La classe compte aussi beaucoup (63 % en 1re, 47,3 % en 2e, 24,2 % en 3e), et quand on croise les deux l'écart devient énorme : 96,8 % de survie pour les femmes en 1re classe, 13,5 % pour les hommes en 3e.

Pour l'âge, les moins de 12 ans s'en sortent mieux (58 %) et les plus de 60 ans sont ceux qui s'en sortent le moins bien (22,7 %). Entre les deux ça varie assez peu.

La taille de la famille m'a un peu surpris parce que l'effet n'est pas linéaire. Les gens seuls ont 30,4 % de survie, les familles de 2 à 4 personnes entre 55 et 72 %, et après 5 ça s'effondre. Aucun survivant dans les familles de 8 et de 11.

Les passagers dont on connaît la cabine ont survécu à 66,7 %, contre 30 % pour les autres. Mais je pense que c'est surtout lié à la classe, vu que les cabines renseignées sont en grande majorité celles de 1re. Même chose pour Cherbourg (55,4 % de survie) : il y avait proportionnellement plus de passagers de 1re classe qui embarquaient là bas.

## Préparation des données

Tout se passe dans `features.py`.

J'ai d'abord extrait le titre de chaque nom ("Braund, Mr. Owen Harris" donne "Mr"). J'ai regroupé Mlle et Ms avec Miss, Mme avec Mrs, et tous les titres rares (Dr, Rev, Col, Countess, etc.) dans une catégorie "Rare". Je trouve que c'est une des variables les plus utiles parce qu'elle donne à la fois le sexe, une idée de l'âge (Master = jeune garçon) et parfois le statut social.

Pour les âges manquants, plutôt que de mettre la médiane de tout le monde, je prends la médiane du groupe titre + classe. Un "Master" en 3e classe n'a clairement pas le même âge qu'un "Mr" en 1re, donc ça me paraissait plus logique.

Les autres variables que j'ai créées :
- FamilySize = SibSp + Parch + 1, et IsAlone quand FamilySize vaut 1
- HasCabin (cabine connue ou non) et Deck, la première lettre de la cabine. Comme il y a très peu de passagers par pont j'ai regroupé en ABC, DE, FG et U pour inconnu
- Fare_log, le log du prix (log(1 + prix)), parce que les prix vont de 0 à 512 et que la distribution est très étalée
- Child pour les moins de 14 ans

Pour les 2 ports manquants j'ai mis "S", c'est de loin le plus fréquent. Title, Embarked et Deck sont passés en one-hot, Sex en 0/1. Ça fait 20 variables au total.

Une chose à laquelle j'ai fait attention : les médianes d'âge et de prix sont calculées seulement sur le jeu d'entraînement, puis réutilisées telles quelles sur le test. Sinon le test influence la préparation du train et les scores sont un peu faussés.

## Modèles

J'ai coupé les données en 80/20 avec stratification (712 passagers pour l'entraînement, 179 pour le test), avec random_state=42 pour pouvoir retrouver les mêmes résultats.

### Validation croisée

Première comparaison en validation croisée à 5 folds sur le train, avec les paramètres par défaut ou presque :

| Modèle | Accuracy moyenne | Écart-type |
|---|---|---|
| Baseline (classe majoritaire) | 0,6166 | 0,0027 |
| Régression logistique | 0,8301 | 0,0279 |
| KNN (k=9) | 0,8020 | 0,0410 |
| Arbre de décision (profondeur 5) | 0,8203 | 0,0373 |
| Random Forest | 0,8259 | 0,0333 |
| Gradient Boosting | 0,8216 | 0,0226 |
| SVM (RBF) | 0,8259 | 0,0382 |

Ils battent tous la baseline de loin, et ils sont tous dans un mouchoir de poche entre 80 et 83 %. Avec aussi peu de lignes, ça ne m'étonne pas trop.

### GridSearch

J'ai ensuite optimisé les trois modèles qui me paraissaient avoir le plus de marge de progression :

| Modèle | Accuracy CV | Meilleurs paramètres |
|---|---|---|
| Random Forest | 0,8385 | max_depth=8, max_features=0.5, min_samples_leaf=1, n_estimators=200 |
| Gradient Boosting | 0,8427 | learning_rate=0.03, max_depth=4, n_estimators=200, subsample=0.8 |
| SVM | 0,8441 | C=3, gamma=scale |

### Sur le jeu de test

| Modèle | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Régression logistique | 0,8436 | 0,8060 | 0,7826 | 0,7941 | 0,8667 |
| Random Forest (tuné) | 0,8045 | 0,8036 | 0,6522 | 0,7200 | 0,8464 |
| Gradient Boosting (tuné) | 0,8268 | 0,8167 | 0,7101 | 0,7597 | 0,8503 |
| SVM (tuné) | 0,7933 | 0,7857 | 0,6377 | 0,7040 | 0,8398 |

Matrice de confusion de la régression logistique sur les 179 passagers du test :

| | Prédit décédé | Prédit survivant |
|---|---|---|
| Décédé en réalité | 97 | 13 |
| Survivant en réalité | 15 | 54 |

Bon, c'est pas ce à quoi je m'attendais. Les modèles optimisés gagnaient 1 ou 2 points en validation croisée, et au final c'est la régression logistique sans aucun réglage qui fait le meilleur score sur le test. Mon hypothèse c'est que le GridSearch a fini par trop coller aux folds du train. Après, il faut relativiser : 179 passagers en test, ça veut dire qu'un point d'accuracy c'est moins de 2 personnes. Les écarts sont donc à prendre avec des pincettes.

Autre chose que je remarque : les arbres et le SVM ont un recall plus bas. Ils passent à côté de plus de survivants, entre 20 et 25 faux négatifs, contre 15 pour la régression logistique.

### Quelles variables comptent

Importance des variables dans le Random Forest (les 8 premières) :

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

Côté régression logistique, comme les variables sont standardisées on peut comparer les coefficients entre eux. Ceux qui augmentent les chances de survie : être une femme (+0,82), le prix du billet (+0,44), le titre Mrs (+0,42), les ponts D/E (+0,36) et le titre Master (+0,30). Ceux qui les font baisser : la taille de la famille (-0,82), la classe (-0,47, plus le numéro de classe est élevé moins on survit), l'âge (-0,47), le titre Mr (-0,44) et le fait de ne pas connaître la cabine (-0,28).

Les deux modèles retombent sur ce qu'on voyait déjà dans l'exploration. Le fameux "les femmes et les enfants d'abord" se voit très bien dans les données, et tout ce qui touche au niveau social (classe, prix, cabine) pèse lourd.

## Conclusion

Je garde la régression logistique : 84,4 % d'accuracy sur le test et 0,867 d'AUC, contre 61,6 % pour la baseline. En plus d'avoir le meilleur score, c'est le modèle le plus simple, le plus rapide et le plus facile à expliquer, donc le choix n'était pas très compliqué.

## Ce que je ferais avec plus de temps

- Le dataset est petit et les scores bougent de quelques points selon comment on découpe train et test. Une validation croisée répétée donnerait des chiffres plus fiables.
- Je n'ai pas exploité la colonne Ticket. Les gens qui partagent le même numéro voyageaient ensemble (amis, domestiques...), ça permettrait sûrement de faire des groupes plus justes que FamilySize.
- Tester un vote ou du stacking entre la régression logistique et le gradient boosting.
- Jouer sur le seuil de décision, qui est à 0,5 par défaut. Si on veut rater moins de survivants par exemple, on peut le baisser.
- L'imputation de l'âge reste assez grossière, un petit modèle de régression juste pour prédire l'âge ferait sûrement mieux.