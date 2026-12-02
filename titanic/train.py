import warnings

import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

from features import load_data, prepare

warnings.filterwarnings("ignore")

SEED = 42


def modeles():
    return {
        "Baseline (classe majoritaire)": DummyClassifier(strategy="most_frequent"),
        "Regression logistique": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=9)),
        "Arbre de decision": DecisionTreeClassifier(max_depth=5, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
        "SVM": make_pipeline(StandardScaler(), SVC(probability=True, random_state=SEED)),
    }


def evaluer(nom, model, X, y, out):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()

    lignes = [
        nom,
        "  accuracy  : {:.4f}".format(accuracy_score(y, pred)),
        "  precision : {:.4f}".format(precision_score(y, pred)),
        "  recall    : {:.4f}".format(recall_score(y, pred)),
        "  f1        : {:.4f}".format(f1_score(y, pred)),
        "  roc auc   : {:.4f}".format(roc_auc_score(y, proba)),
        "  matrice de confusion : TN={} FP={} FN={} TP={}".format(tn, fp, fn, tp),
        "",
    ]
    for l in lignes:
        print(l)
        out.append(l)


def main():
    df = load_data()
    y = df["Survived"]
    train_df, test_df, y_train, y_test = train_test_split(
        df, y, test_size=0.2, stratify=y, random_state=SEED
    )

    X_train, X_test = prepare(train_df, test_df)
    print("Train :", X_train.shape, " Test :", X_test.shape)
    print()

    out = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    print("Validation croisee 5 folds (accuracy sur le train)")
    out.append("Validation croisee 5 folds (accuracy sur le train)")
    scores = {}
    for nom, m in modeles().items():
        s = cross_val_score(m, X_train, y_train, cv=cv, scoring="accuracy")
        scores[nom] = s.mean()
        l = "  {:<30} {:.4f} (+/- {:.4f})".format(nom, s.mean(), s.std())
        print(l)
        out.append(l)
    print()
    out.append("")

    grille_rf = {
        "n_estimators": [200, 400],
        "max_depth": [4, 6, 8, None],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", 0.5],
    }
    gs_rf = GridSearchCV(RandomForestClassifier(random_state=SEED), grille_rf, cv=cv, scoring="accuracy", n_jobs=-1)
    gs_rf.fit(X_train, y_train)

    grille_gb = {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.03, 0.05, 0.1],
        "max_depth": [2, 3, 4],
        "subsample": [0.8, 1.0],
    }
    gs_gb = GridSearchCV(GradientBoostingClassifier(random_state=SEED), grille_gb, cv=cv, scoring="accuracy", n_jobs=-1)
    gs_gb.fit(X_train, y_train)

    grille_svm = {
        "svc__C": [0.3, 1, 3, 10],
        "svc__gamma": ["scale", 0.01, 0.05, 0.1],
    }
    svm = make_pipeline(StandardScaler(), SVC(probability=True, random_state=SEED))
    gs_svm = GridSearchCV(svm, grille_svm, cv=cv, scoring="accuracy", n_jobs=-1)
    gs_svm.fit(X_train, y_train)

    for nom, gs in [("Random Forest", gs_rf), ("Gradient Boosting", gs_gb), ("SVM", gs_svm)]:
        l = "GridSearch {} -> {:.4f} avec {}".format(nom, gs.best_score_, gs.best_params_)
        print(l)
        out.append(l)
    print()
    out.append("")

    print("Resultats sur le jeu de test (20 %)")
    out.append("Resultats sur le jeu de test (20 %)")
    out.append("")

    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
    evaluer("Regression logistique", logreg, X_test, y_test, out)
    evaluer("Random Forest (tune)", gs_rf.best_estimator_, X_test, y_test, out)
    evaluer("Gradient Boosting (tune)", gs_gb.best_estimator_, X_test, y_test, out)
    evaluer("SVM (tune)", gs_svm.best_estimator_, X_test, y_test, out)

    rf = gs_rf.best_estimator_
    imp = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    print("Importance des variables (Random Forest)")
    out.append("Importance des variables (Random Forest)")
    for k, v in imp.head(10).items():
        l = "  {:<14} {:.4f}".format(k, v)
        print(l)
        out.append(l)
    print()
    out.append("")

    coefs = pd.Series(logreg[-1].coef_[0], index=X_train.columns).sort_values()
    print("Coefficients regression logistique (variables standardisees)")
    out.append("Coefficients regression logistique (variables standardisees)")
    for k, v in coefs.items():
        l = "  {:<14} {:+.3f}".format(k, v)
        print(l)
        out.append(l)

    with open("resultats.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
