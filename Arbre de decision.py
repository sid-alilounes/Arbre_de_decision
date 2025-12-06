import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# Création du dataset
data = [
    ["Banlieue", "Unifamiliale", "Élevé", "Non", "Insatisfait"],
    ["Banlieue", "Unifamiliale", "Élevé", "Oui", "Insatisfait"],
    ["Rural", "Unifamiliale", "Élevé", "Non", "Satisfait"],
    ["Ville", "Jumelée", "Élevé", "Non", "Satisfait"],
    ["Ville", "Jumelée", "Bas", "Non", "Satisfait"],
    ["Ville", "Jumelée", "Bas", "Oui", "Insatisfait"],
    ["Rural", "Jumelée", "Bas", "Oui", "Satisfait"],
    ["Banlieue", "Rangée", "Élevé", "Non", "Insatisfait"],
    ["Banlieue", "Jumelée", "Bas", "Non", "Satisfait"],
    ["Ville", "Rangée", "Bas", "Non", "Satisfait"],
    ["Banlieue", "Rangée", "Bas", "Oui", "Satisfait"],
    ["Rural", "Rangée", "Élevé", "Oui", "Satisfait"],
    ["Rural", "Unifamiliale", "Bas", "Non", "Satisfait"],
    ["Ville", "Rangée", "Élevé", "Oui", "Insatisfait"]
]

# Conversion en DataFrame
df = pd.DataFrame(data, columns=["Emplacement", "Type de maison", "Revenu", "Client antérieur", "Résultat"])

# Encodage des variables catégorielles
df_encoded = df.apply(lambda x: pd.factorize(x)[0])

# Séparation des variables explicatives et de la cible
X = df_encoded.iloc[:, :-1]
y = df_encoded.iloc[:, -1]

# Création et entraînement du modèle
clf = DecisionTreeClassifier(criterion="entropy", random_state=0)
clf.fit(X, y)

# Affichage graphique de l'arbre de décision
plt.figure(figsize=(12, 8))
plot_tree(clf, 
          feature_names=list(X.columns),
          class_names=["Insatisfait", "Satisfait"],  # Noms des classes selon l'encodage
          filled=True,
          rounded=True,
          fontsize=10)
plt.show()