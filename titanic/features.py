import numpy as np
import pandas as pd


TITRES = {
    "Mr": "Mr",
    "Miss": "Miss",
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mrs": "Mrs",
    "Mme": "Mrs",
    "Master": "Master",
}

COLONNES = [
    "Pclass", "Sex", "Age", "Fare_log", "FamilySize", "IsAlone",
    "HasCabin", "Child", "Title_Master", "Title_Miss", "Title_Mr",
    "Title_Mrs", "Title_Rare", "Emb_C", "Emb_Q", "Emb_S",
    "Deck_ABC", "Deck_DE", "Deck_FG", "Deck_U",
]


def load_data(path="data/titanic.csv"):
    return pd.read_csv(path)


def get_title(name):
    t = name.split(",")[1].split(".")[0].strip()
    return TITRES.get(t, "Rare")


def get_deck(cabin):
    if pd.isna(cabin):
        return "U"
    d = cabin[0]
    if d in "ABC":
        return "ABC"
    if d in "DE":
        return "DE"
    if d in "FG":
        return "FG"
    return "U"


def clean(df):
    df = df.copy()
    df["Title"] = df["Name"].apply(get_title)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["HasCabin"] = df["Cabin"].notna().astype(int)
    df["Deck"] = df["Cabin"].apply(get_deck)
    df["Embarked"] = df["Embarked"].fillna("S")
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    return df


def age_medians(df):
    return df.groupby(["Title", "Pclass"])["Age"].median()


def fill_age(df, medianes, mediane_globale):
    df = df.copy()
    manquants = df["Age"].isna()
    for i in df[manquants].index:
        cle = (df.at[i, "Title"], df.at[i, "Pclass"])
        if cle in medianes.index and not np.isnan(medianes[cle]):
            df.at[i, "Age"] = medianes[cle]
        else:
            df.at[i, "Age"] = mediane_globale
    return df


def finalize(df, fare_median):
    df = df.copy()
    df["Fare"] = df["Fare"].fillna(fare_median)
    df["Fare_log"] = np.log1p(df["Fare"])
    df["Child"] = (df["Age"] < 14).astype(int)

    dummies = pd.get_dummies(df[["Title", "Embarked", "Deck"]],
                             prefix=["Title", "Emb", "Deck"]).astype(int)
    df = pd.concat([df, dummies], axis=1)

    for c in COLONNES:
        if c not in df.columns:
            df[c] = 0

    return df[COLONNES]


def prepare(train, test):
    train = clean(train)
    test = clean(test)

    med = age_medians(train)
    med_all = train["Age"].median()
    fare_med = train["Fare"].median()

    train = fill_age(train, med, med_all)
    test = fill_age(test, med, med_all)

    X_train = finalize(train, fare_med)
    X_test = finalize(test, fare_med)
    return X_train, X_test
