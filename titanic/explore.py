import pandas as pd

from features import load_data, clean


def taux(df, col):
    res = df.groupby(col)["Survived"].agg(["count", "mean"])
    res.columns = ["nb", "taux_survie"]
    res["taux_survie"] = (res["taux_survie"] * 100).round(1)
    return res


def main():
    df = load_data()

    print("Dimensions :", df.shape)
    print()
    print("Valeurs manquantes")
    manq = df.isna().sum()
    manq = manq[manq > 0]
    print(pd.DataFrame({"nb": manq, "%": (manq / len(df) * 100).round(1)}))
    print()

    print("Survie globale : {:.1f} %".format(df["Survived"].mean() * 100))
    print()

    d = clean(df)
    d["Sexe"] = d["Sex"].map({0: "homme", 1: "femme"})
    d["Tranche_age"] = pd.cut(d["Age"], bins=[0, 12, 18, 30, 45, 60, 80],
                              labels=["0-12", "13-18", "19-30", "31-45", "46-60", "60+"])

    for col in ["Sexe", "Pclass", "Embarked", "Title", "FamilySize", "HasCabin", "Deck", "Tranche_age"]:
        print("--", col)
        print(taux(d, col))
        print()

    print("-- Sexe x Classe")
    print((d.pivot_table(index="Sexe", columns="Pclass", values="Survived") * 100).round(1))
    print()

    print("Tarif moyen par classe")
    print(d.groupby("Pclass")["Fare"].describe()[["mean", "50%", "max"]].round(2))
    print()

    num = d[["Survived", "Pclass", "Sex", "Age", "Fare", "FamilySize", "HasCabin"]]
    print("Correlation avec Survived")
    print(num.corr()["Survived"].drop("Survived").sort_values().round(3))


if __name__ == "__main__":
    main()
