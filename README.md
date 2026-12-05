# Prédiction des absences aux rendez-vous

## Description du projet

Ce projet de machine learning vise à prédire si un rendez-vous sera
manqué à partir de ses caractéristiques. Le travail utilise un jeu de
données synthétique de 10 000 observations et 11 colonnes.

## Travail réalisé

-   Exploration et analyse des données.
-   Préparation des variables et construction d'un pipeline de
    prétraitement.
-   Entraînement et comparaison de deux modèles : régression logistique
    et Random Forest.
-   Évaluation des modèles et interprétation des résultats.
-   Développement d'une interface Streamlit pour présenter le projet et
    tester des prédictions.

## Technologies et bibliothèques utilisées

-   **Python** : langage principal.
-   **Jupyter Notebook** : développement et analyse.
-   **Pandas, NumPy** : manipulation et traitement des données.
-   **Matplotlib, Seaborn** : visualisation.
-   **Scikit-learn** : prétraitement, entraînement et évaluation des
    modèles.
-   **Joblib** : sauvegarde et chargement du modèle.
-   **Streamlit** : interface interactive.

## Résultats obtenus

La **régression logistique** a été retenue comme modèle final. Sur
l'ensemble de test, elle obtient : - **ROC-AUC :** 0,732 - **PR-AUC :**
0,463 - **Accuracy :** 0,672 - **Rappel :** 0,670

Un seuil de décision de 0,48 a également été testé afin d'obtenir un
rappel d'environ 70 %.

## Répartition du travail

  -----------------------------------------------------------------------
  Membre                              Travail réalisé
  ----------------------------------- -----------------------------------
  **Chahd Jlassi**                    Prise en main du jeu de données,
                                      inspection initiale, statistiques
                                      descriptives et premières analyses
                                      exploratoires.

  **Ahmed Yassine Rabaaoui**          Préparation de la modélisation,
                                      séparation des données,
                                      entraînement et comparaison des
                                      modèles, évaluation, interprétation
                                      et développement/adaptation de
                                      l'application Streamlit.
  -----------------------------------------------------------------------

## Limites

Le jeu de données étant synthétique, les performances obtenues ne
garantissent pas les mêmes résultats sur des données réelles.
