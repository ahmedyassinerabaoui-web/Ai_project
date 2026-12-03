from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------
# 1. PAGE CONFIGURATION AND GENERAL SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="Appointment No-Show Prediction",
    page_icon="",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "appointments.csv"
MODEL_PATH = BASE_DIR / "best_model.joblib"
ASSET_DIR = BASE_DIR / "app_assets"
THRESHOLD = 0.48

sns.set_theme(style="whitegrid")


# --------------------------------------------------
# 2. LOAD THE DATA AND THE SAVED MODEL
# --------------------------------------------------

@st.cache_data

def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource

def load_model():
    return joblib.load(MODEL_PATH)


df = None
model = None

if DATA_PATH.exists():
    try:
        df = load_data()
    except Exception as error:
        st.sidebar.error(f"Impossible de lire appointments.csv : {error}")

if MODEL_PATH.exists():
    try:
        model = load_model()
    except Exception as error:
        st.sidebar.error(f"Impossible de charger le modèle : {error}")


# --------------------------------------------------
# 3. SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("Sujet 15")
st.sidebar.caption("Prédiction des rendez-vous manqués")

page = st.sidebar.radio(
    "Navigation",
    [
        "Présentation",
        "Données et exploration",
        "Méthodologie et technologies",
        "Résultats des modèles",
        "Interprétation",
        "Démonstration",
        "Défis et conclusion"
    ]
)



# --------------------------------------------------
# 4. HELPER FUNCTIONS FOR CHARTS
# --------------------------------------------------

def show_no_data_message():
    st.warning(
        "Le fichier appointments.csv est introuvable. "
        "Placez-le dans le même dossier que app.py pour afficher cette partie."
    )


def show_no_model_message():
    st.warning(
        "Le fichier best_model.joblib est introuvable. "
        "Placez-le dans le même dossier que app.py pour activer les prédictions."
    )


def make_plot():
    fig, ax = plt.subplots(figsize=(8, 4))
    return fig, ax


# --------------------------------------------------
# PAGE 1 — PROJECT PRESENTATION
# --------------------------------------------------

if page == "Présentation":
    st.title("Prédiction des rendez-vous administratifs manqués")
    st.write(
        "Un projet de classification binaire qui estime la probabilité qu'un citoyen ne se présente pas à son rendez-vous administratif."
    )

    st.info(
        "Objectif : fournir une aide à l'anticipation des absences. "
    )

    st.subheader("Le projet en quelques chiffres")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rendez-vous", "10 000")
    col2.metric("Variables explicatives", "10")
    col3.metric("Présences", "79,98 %")
    col4.metric("Absences", "20,02 %")

    st.divider()
    st.subheader("Pourquoi ce projet ?")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Le problème")
        st.write(
            "Les rendez-vous manqués peuvent entraîner une perte de temps, des créneaux inutilisés et une organisation moins efficace des services administratifs."
        )
    with right:
        st.markdown("#### Notre approche")
        st.write(
            "Nous analysons les informations disponibles avant le rendez-vous, entraînons deux modèles de classification, comparons leurs résultats et intégrons le modèle retenu dans une interface Streamlit."
        )

    st.subheader("Chaîne de traitement")
    steps = [
        "1. Dataset CSV",
        "2. Exploration et préparation",
        "3. Entraînement des modèles",
        "4. Évaluation et sélection",
        "5. Sauvegarde du pipeline",
        "6. Prédiction avec Streamlit"
    ]
    cols = st.columns(5)
    for index, step in enumerate(steps):
        cols[index % 1].success(step)

# --------------------------------------------------
# PAGE 2 — DATASET AND EXPLORATORY ANALYSIS
# --------------------------------------------------

elif page == "Données et exploration":
    st.title("Données et analyse exploratoire")
    st.write(
        "Cette partie présente la structure du dataset, sa qualité et les "
        "relations explorées avant la modélisation."
    )

    if df is None:
        show_no_data_message()
    else:
        total_rows = len(df)
        missing_distance = int(df["distance_km"].isna().sum())
        duplicate_rows = int(df.duplicated().sum())
        no_show_rate = float(df["no_show"].mean())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Lignes", f"{total_rows:,}".replace(",", " "))
        c2.metric("Colonnes", str(df.shape[1]))
        c3.metric("Distances manquantes", str(missing_distance))
        c4.metric("Doublons", str(duplicate_rows))

        st.subheader("Aperçu des données")
        st.dataframe(df.head(10), use_container_width=True)

        with st.expander("Voir les statistiques descriptives"):
            st.dataframe(df.describe().T, use_container_width=True)

        with st.expander("Voir les valeurs manquantes par colonne"):
            missing_table = pd.DataFrame({
                "Valeurs manquantes": df.isna().sum(),
                "Pourcentage (%)": (df.isna().mean() * 100).round(2)
            })
            st.dataframe(missing_table, use_container_width=True)

        st.divider()
        st.subheader("1. Comprendre la variable cible")
        col1, col2 = st.columns([1, 1.3])

        with col1:
            target_counts = df["no_show"].value_counts().sort_index()
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.pie(
                target_counts.values,
                labels=["Présent (0)", "Absent (1)"],
                autopct="%1.1f%%",
                startangle=90,
                wedgeprops={"width": 0.42, "edgecolor": "white"}
            )
            ax.set_title("Répartition de la variable cible")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with col2:
            st.markdown("#### Ce que nous observons")
            st.metric("Taux d'absence", f"{no_show_rate:.1%}")
            st.write(
                "La classe majoritaire est la présence. Un modèle qui prédirait "
                "toujours « présent » obtiendrait déjà environ 80 % d'accuracy. "
                "C'est pourquoi nous ne pouvons pas évaluer le modèle avec "
                "l'accuracy seule."
            )
            st.caption("Ce graphique de répartition reprend l'analyse de la cellule 7 du notebook.")

        st.divider()
        st.subheader("2. Distribution des variables numériques")
        numeric_columns = [
            column for column in ["age", "distance_km", "hour", "lead_time_days", "past_no_shows"]
            if column in df.columns
        ]
        selected_numeric = st.selectbox(
            "Choisir une variable numérique",
            numeric_columns
        )

        fig, ax = make_plot()
        sns.histplot(
            data=df,
            x=selected_numeric,
            bins=25,
            kde=True,
            ax=ax,
            color="#3977A8"
        )
        ax.set_title(f"Distribution de {selected_numeric}")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption(
            "Analyse complémentaire affichée dans l'application : cet histogramme "
            "permet d'observer la forme de la distribution. Il ne s'agit pas "
            "d'un graphique exécuté dans le notebook initial."
        )

        st.subheader("Distribution de plusieurs variables")
        hist_columns = st.columns(3)
        for container, column_name in zip(hist_columns, ["age", "distance_km", "lead_time_days"]):
            with container:
                fig, ax = plt.subplots(figsize=(5, 3))
                sns.histplot(df[column_name].dropna(), bins=20, kde=True, ax=ax, color="#3977A8")
                ax.set_title(column_name)
                ax.set_ylabel("Nombre de rendez-vous")
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

        st.divider()
        st.subheader("3. Taux d'absence selon les catégories")
        chart_left, chart_right = st.columns(2)

        with chart_left:
            service_rate = df.groupby("service_type")["no_show"].mean().sort_values()
            fig, ax = plt.subplots(figsize=(7, 4))
            service_rate.plot(kind="barh", ax=ax, color="#3977A8")
            ax.set_title("Taux d'absence par type de service")
            ax.set_xlabel("Taux d'absence")
            ax.set_ylabel("")
            ax.set_xlim(0, max(0.3, service_rate.max() * 1.15))
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.caption("Graphique présent dans la cellule 9 du notebook, présenté ici horizontalement.")

        with chart_right:
            reminder_rate = df.groupby("reminder_sent")["no_show"].mean()
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(
                ["Sans rappel", "Avec rappel"],
                [reminder_rate.get(0, np.nan), reminder_rate.get(1, np.nan)],
                marker="o",
                markersize=9,
                linewidth=2,
                color="#D17A32"
            )
            ax.set_title("Taux d'absence et rappel")
            ax.set_ylabel("Taux d'absence")
            ax.set_ylim(0, max(0.3, reminder_rate.max() * 1.2))
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.caption("Même comparaison que dans la cellule 11, avec une représentation en ligne.")

        st.divider()
        st.subheader("4. Délai de réservation et historique")
        left, right = st.columns(2)

        with left:
            bins = [-1, 3, 7, 14, 21, 30, 90]
            labels = ["0–3", "4–7", "8–14", "15–21", "22–30", "31–90"]
            temp = df.copy()
            temp["lead_time_group"] = pd.cut(
                temp["lead_time_days"], bins=bins, labels=labels
            )
            lead_rate = temp.groupby("lead_time_group", observed=True)["no_show"].mean()
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(lead_rate.index.astype(str), lead_rate.values, marker="o", linewidth=2)
            ax.set_title("Taux d'absence selon le délai de réservation")
            ax.set_xlabel("Jours entre réservation et rendez-vous")
            ax.set_ylabel("Taux d'absence")
            ax.tick_params(axis="x", rotation=25)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with right:
            history_rate = df.groupby("past_no_shows")["no_show"].mean()
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(history_rate.index, history_rate.values, marker="o", linewidth=2, color="#25866D")
            ax.set_title("Taux d'absence selon les absences précédentes")
            ax.set_xlabel("Nombre d'absences précédentes")
            ax.set_ylabel("Taux d'absence")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        st.caption(
            "Les courbes facilitent la lecture des tendances. Ces relations sont "
            "des associations observées dans le dataset et ne prouvent pas une causalité."
        )

        st.subheader("Autre relation : distance et délai de réservation")
        scatter_data = df[["distance_km", "lead_time_days", "no_show"]].dropna()
        if len(scatter_data) > 2000:
            scatter_data = scatter_data.sample(2000, random_state=42)
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.scatterplot(
            data=scatter_data,
            x="lead_time_days",
            y="distance_km",
            hue="no_show",
            alpha=0.55,
            palette={0: "#3977A8", 1: "#D17A32"},
            ax=ax
        )
        ax.set_title("Distance et délai de réservation selon le résultat")
        ax.set_xlabel("Jours entre réservation et rendez-vous")
        ax.set_ylabel("Distance (km)")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption("Nuage de points complémentaire pour observer les deux variables simultanément.")

        st.divider()
        st.subheader("5. Comparer les distributions selon la présence")
        selected_box = st.selectbox(
            "Variable à comparer",
            ["age", "distance_km", "lead_time_days", "hour", "past_no_shows"],
            key="box_variable"
        )
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.boxplot(
            data=df,
            x="no_show",
            y=selected_box,
            ax=ax,
            color="#6A9FC5"
        )
        ax.set_xticks([0, 1], ["Présent", "Absent"])
        ax.set_xlabel("Résultat du rendez-vous")
        ax.set_title(f"Distribution de {selected_box} selon le résultat")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption("Analyse complémentaire : le boxplot compare les médianes et la dispersion des deux groupes.")

        st.divider()
        st.subheader("6. Corrélations entre variables numériques")
        corr_columns = [
            column for column in ["age", "distance_km", "hour", "lead_time_days", "past_no_shows", "reminder_sent", "has_email", "no_show"]
            if column in df.columns
        ]
        correlation = df[corr_columns].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(9, 6))
        sns.heatmap(correlation, annot=True, cmap="coolwarm", center=0, fmt=".2f", ax=ax)
        ax.set_title("Matrice de corrélation")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption("Analyse complémentaire à l'EDA exécutée dans le notebook.")


# --------------------------------------------------
# PAGE 3 — TECHNOLOGIES AND METHODOLOGY
# --------------------------------------------------

elif page == "Méthodologie et technologies":
    st.title("Technologies et méthodologie")

    st.subheader("Technologies utilisées")
    technologies = pd.DataFrame({
        "Technologie": [
            "Python", "Pandas", "NumPy", "Matplotlib", "Seaborn",
            "Scikit-learn", "Joblib", "Streamlit"
        ],
        "Rôle dans le projet": [
            "Langage principal", "Lecture et manipulation du CSV",
            "Calculs numériques", "Création des graphiques",
            "Visualisations statistiques complémentaires",
            "Prétraitement, entraînement et évaluation des modèles",
            "Sauvegarde et chargement du pipeline", "Création de l'interface web"
        ],
        "Justification": [
            "Écosystème adapté à la data science",
            "Manipulation simple des tableaux de données",
            "Opérations numériques efficaces",
            "Contrôle des figures et des axes",
            "Fonctions pratiques pour les distributions et corrélations",
            "Outils intégrés pour construire des pipelines ML",
            "Sauvegarde simple des objets Python entraînés",
            "Interface interactive directement en Python"
        ]
    })
    st.dataframe(technologies, use_container_width=True, hide_index=True)

    st.caption(
        "Seaborn est importée dans le notebook. Les graphiques initiaux utilisent "
        "principalement les fonctions de tracé de Pandas et Matplotlib ; "
        "l'application utilise aussi Seaborn pour les graphiques complémentaires."
    )

    st.divider()
    st.subheader("Préparation des données")
    c1, c2, c3 = st.columns(3)
    c1.metric("Entraînement", "8 000 lignes")
    c2.metric("Test", "2 000 lignes")
    c3.metric("Variables après encodage", "21")

    st.markdown("#### Pourquoi séparer les données ?")
    st.write(
        "Les données d'entraînement servent à ajuster le prétraitement et les modèles. "
        "Les données de test servent à évaluer leur comportement sur des observations "
        "qui n'ont pas servi à l'entraînement. La séparation est stratifiée pour "
        "conserver une proportion similaire de no-shows dans les deux ensembles."
    )

    st.markdown("#### Prétraitement")
    prep_data = pd.DataFrame({
        "Type de variable": ["Numérique", "Catégorielle"],
        "Colonnes": [
            "age, distance_km, hour, lead_time_days, past_no_shows, reminder_sent, has_email",
            "service_type, day_of_week, employment_status"
        ],
        "Traitement": [
            "Imputation par la médiane puis StandardScaler",
            "Imputation par la modalité la plus fréquente puis OneHotEncoder"
        ]
    })
    st.dataframe(prep_data, use_container_width=True, hide_index=True)

    st.info(
        "Le prétraitement est intégré dans un Pipeline Scikit-learn. Il est donc "
        "réappliqué de la même manière lorsque l'application reçoit un nouveau rendez-vous."
    )

    st.divider()
    st.subheader("Les deux algorithmes comparés")
    left, right = st.columns(2)
    with left:
        st.markdown("### Logistic Regression")
        st.write(
            "Un modèle de classification qui estime la probabilité d'appartenir "
            "à la classe no-show. Il constitue une approche relativement simple "
            "et ses coefficients peuvent être interprétés."
        )
        st.write("Paramètre important : `class_weight='balanced'` pour tenir compte du déséquilibre des classes.")
    with right:
        st.markdown("### Random Forest")
        st.write(
            "Un ensemble de plusieurs arbres de décision. Il peut capturer des "
            "relations non linéaires et des interactions, mais il est aussi plus "
            "flexible et peut davantage surapprendre."
        )
        st.write("Paramètres principaux : 300 arbres et `min_samples_leaf=10`.")

    st.divider()
    st.subheader("Validation croisée")
    st.write(
        "Les deux modèles sont évalués avec une validation croisée stratifiée "
        "à 5 plis sur les données d'entraînement, en utilisant le ROC-AUC."
    )
    cv_data = pd.DataFrame({
        "Modèle": ["Logistic Regression", "Random Forest"],
        "Moyenne ROC-AUC": [0.734, 0.719],
        "Écart-type": [0.023, 0.023]
    })
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.errorbar(
        cv_data["Moyenne ROC-AUC"],
        cv_data["Modèle"],
        xerr=cv_data["Écart-type"],
        fmt="o",
        capsize=6,
        markersize=9,
        color="#3977A8"
    )
    ax.set_xlim(0.65, 0.80)
    ax.set_xlabel("ROC-AUC moyen ± écart-type")
    ax.set_title("Validation croisée à 5 plis")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# --------------------------------------------------
# PAGE 4 — MODEL RESULTS
# --------------------------------------------------

elif page == "Résultats des modèles":
    st.title("Résultats et comparaison des modèles")
    st.write("Les résultats ci-dessous proviennent de l'évaluation du notebook sur l'ensemble de test.")

    results = pd.DataFrame({
        "Accuracy": [0.672, 0.686],
        "ROC-AUC": [0.732, 0.709],
        "PR-AUC": [0.463, 0.417],
        "Precision": [0.338, 0.339],
        "Recall": [0.670, 0.598],
        "F1": [0.449, 0.432]
    }, index=["Logistic Regression", "Random Forest"])

    st.dataframe(results.style.format("{:.3f}"), use_container_width=True)

    st.subheader("Comparer les métriques")
    selected_metric = st.selectbox("Métrique à comparer", results.columns, index=2)
    fig, ax = plt.subplots(figsize=(8, 4))
    results[selected_metric].plot(kind="bar", ax=ax, color=["#3977A8", "#D17A32"])
    ax.set_ylim(0, 1)
    ax.set_ylabel(selected_metric)
    ax.set_title(f"Comparaison selon {selected_metric}")
    ax.tick_params(axis="x", rotation=0)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.divider()
    st.subheader("Precision et Recall : le compromis")
    fig, ax = plt.subplots(figsize=(7, 5))
    for model_name, row in results.iterrows():
        ax.scatter(row["Recall"], row["Precision"], s=150)
        ax.annotate(model_name, (row["Recall"], row["Precision"]), xytext=(8, 8), textcoords="offset points")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Compromis entre détection des absences et alertes correctes")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.write(
        "Le recall mesure la part des absences réelles détectées. La precision "
        "mesure la part des rendez-vous signalés comme absents qui sont réellement "
        "des absences. Augmenter le recall peut entraîner davantage de faux positifs."
    )

    st.divider()
    st.subheader("Courbes ROC et Precision-Recall")
    curve_image = ASSET_DIR / "roc_pr_curves.png"
    if curve_image.exists():
        st.image(str(curve_image), use_container_width=True)
        st.caption("Courbes générées dans la cellule 19 du notebook à partir des prédictions des deux modèles.")
    else:
        st.info("Pour afficher les courbes originales, conservez le dossier app_assets à côté de app.py.")

    st.divider()
    st.subheader("Matrices de confusion au seuil 0,50")
    cm_left, cm_right = st.columns(2)
    confusion_matrices = {
        "Logistic Regression": np.array([[1075, 525], [132, 268]]),
        "Random Forest": np.array([[1133, 467], [161, 239]])
    }
    for container, name in zip([cm_left, cm_right], confusion_matrices):
        with container:
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(
                confusion_matrices[name],
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                xticklabels=["Prédit présent", "Prédit absent"],
                yticklabels=["Réel présent", "Réel absent"],
                ax=ax
            )
            ax.set_title(name)
            ax.set_xlabel("Prédiction")
            ax.set_ylabel("Valeur réelle")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    st.divider()
    st.subheader("Généralisation : train contre test")
    auc_data = pd.DataFrame({
        "Modèle": ["Logistic Regression", "Random Forest"],
        "Train": [0.739, 0.887],
        "Test": [0.732, 0.709]
    }).set_index("Modèle")
    fig, ax = plt.subplots(figsize=(8, 4))
    auc_data.plot(kind="line", marker="o", linewidth=2, ax=ax)
    ax.set_ylim(0.65, 0.95)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("ROC-AUC sur entraînement et test")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.write(
        "La différence entre train et test est faible pour Logistic Regression "
        "(0,008), mais plus importante pour Random Forest (0,178). Cela suggère "
        "un surapprentissage plus marqué pour Random Forest dans cette expérience."
    )

    st.divider()
    st.subheader("Choix du seuil de décision")
    c1, c2, c3 = st.columns(3)
    c1.metric("Modèle sélectionné", "Logistic Regression")
    c2.metric("Seuil retenu", "0,48")
    c3.metric("Recall / Precision", "0,70 / 0,33")
    st.write(
        "Le seuil 0,48 a été choisi dans le notebook pour atteindre au moins "
        "70 % de recall. À ce seuil, la matrice de confusion est : "
        "[[1022, 578], [120, 280]]."
    )
    st.warning(
        "Limite méthodologique : le même ensemble de test a servi à sélectionner "
        "le modèle selon PR-AUC puis à choisir le seuil. Une validation indépendante "
        "serait préférable pour obtenir une estimation finale moins biaisée."
    )


# --------------------------------------------------
# PAGE 5 — MODEL INTERPRETATION
# --------------------------------------------------

elif page == "Interprétation":
    st.title("Comprendre les prédictions du modèle")
    st.write(
        "Cette section explique quelles informations influencent les sorties du "
        "modèle. Une importance ou un coefficient décrit le comportement du modèle ; "
        "cela ne démontre pas une relation de cause à effet."
    )

    coefficient_image = ASSET_DIR / "logistic_coefficients.png"
    importance_image = ASSET_DIR / "permutation_importance.png"

    st.subheader("Coefficients de Logistic Regression")
    if coefficient_image.exists():
        st.image(str(coefficient_image), use_container_width=True)
        st.write(
            "Un coefficient positif va dans le sens d'un score no-show plus élevé ; "
            "un coefficient négatif va dans le sens opposé. Les variables numériques "
            "ont été standardisées et les variables catégorielles encodées avant "
            "le calcul des coefficients."
        )
    else:
        st.info("Image absente : conservez le dossier app_assets à côté de app.py.")

    st.divider()
    st.subheader("Importance des variables par permutation")
    if importance_image.exists():
        st.image(str(importance_image), use_container_width=True)
        st.write(
            "La permutation mélange une variable à la fois puis mesure la baisse "
            "du ROC-AUC. Une baisse plus importante indique que le modèle s'appuie "
            "davantage sur cette variable pour classer les observations."
        )
    else:
        st.info("Image absente : conservez le dossier app_assets à côté de app.py.")

    st.caption(
        "Ces deux graphiques sont les sorties originales des cellules 21 et 22 "
        "du notebook. Ils décrivent le modèle et l'expérience exécutés."
    )

# --------------------------------------------------
# PAGE 6 — INTERACTIVE PREDICTION DEMONSTRATION
# --------------------------------------------------

elif page == "Démonstration":
    st.title("Démonstration interactive")
    st.write(
        "Modifiez les informations du rendez-vous puis demandez au modèle "
        "d'estimer le score associé à un no-show."
    )

    if model is None:
        show_no_model_message()
    else:
        st.info(
            "Le profil initial reprend l'exemple du notebook : 22 ans, 25 km, "
            "civil_registry, lundi à 08 h, réservation 45 jours à l'avance, "
            "aucun rappel, 3 absences précédentes, étudiant, sans email."
        )

        left, right = st.columns(2)
        with left:
            st.subheader("Informations du rendez-vous")
            service = st.selectbox(
                "Type de service",
                ["passport", "id_card", "civil_registry", "driving_license", "tax_office"],
                index=2
            )
            day = st.selectbox("Jour", ["Mon", "Tue", "Wed", "Thu", "Fri"], index=0)
            hour = st.slider("Heure du rendez-vous", 8, 16, 8)
            lead = st.slider("Jours entre réservation et rendez-vous", 0, 90, 45)
            reminder = st.checkbox("Un rappel a été envoyé", value=False)

        with right:
            st.subheader("Informations du citoyen")
            age = st.slider("Âge", 18, 90, 22)
            distance = st.number_input("Distance au bureau (km)", 0.5, 80.0, 25.0, 0.5)
            employment = st.selectbox(
                "Situation professionnelle",
                ["employed", "unemployed", "student", "retired"],
                index=2
            )
            past = st.slider("Absences précédentes", 0, 4, 3)
            email = st.checkbox("Possède une adresse email", value=False)

        input_data = pd.DataFrame([{
            "age": age,
            "distance_km": distance,
            "service_type": service,
            "day_of_week": day,
            "hour": hour,
            "lead_time_days": lead,
            "reminder_sent": int(reminder),
            "past_no_shows": past,
            "employment_status": employment,
            "has_email": int(email)
        }])

        with st.expander("Voir les données envoyées au modèle"):
            st.dataframe(input_data, use_container_width=True)

        if st.button("Calculer la prédiction", type="primary", use_container_width=True):
            try:
                probability = float(model.predict_proba(input_data)[0, 1])
                predicted_class = int(probability >= THRESHOLD)

                st.divider()
                st.subheader("Résultat de la prédiction")
                result_left, result_right = st.columns([1, 2])
                with result_left:
                    st.metric("Score estimé de no-show", f"{probability:.1%}")
                    st.progress(probability)
                with result_right:
                    if predicted_class == 1:
                        st.error(f"Au-dessus du seuil de {THRESHOLD:.0%} : classé no-show par le modèle.")
                    else:
                        st.success(f"En dessous du seuil de {THRESHOLD:.0%} : classé présent par le modèle.")
                    st.write(
                        "Le seuil transforme le score en classe prédite. "
                        "Il ne transforme pas le score en certitude."
                    )

                st.caption(
                    "Attention : predict_proba produit ici un score non calibré. "
                    "Les données sont fictives ; ce résultat ne doit pas être "
                    "utilisé pour prendre une décision réelle concernant une personne."
                )
            except Exception as error:
                st.error(f"La prédiction a échoué : {error}")


# --------------------------------------------------
# PAGE 7 — CHALLENGES, LIMITATIONS AND CONCLUSION
# --------------------------------------------------

elif page == "Défis et conclusion":
    st.title("Défis rencontrés, limites et conclusion")

    st.subheader("Difficultés techniques et réponses apportées")
    challenges = pd.DataFrame({
        "Défi": [
            "Valeurs manquantes",
            "Classes déséquilibrées",
            "Surapprentissage possible",
            "Choix du seuil",
            "Déploiement du modèle"
        ],
        "Constat dans le projet": [
            "150 valeurs manquantes dans distance_km",
            "Environ 80 % de présences et 20 % d'absences",
            "Écart train-test de 0,178 pour Random Forest",
            "Le seuil 0,50 ne répond pas exactement à l'objectif de recall",
            "L'application doit utiliser le même prétraitement que l'entraînement"
        ],
        "Réponse ou précaution": [
            "Imputation par la médiane dans le pipeline numérique",
            "class_weight='balanced' et métriques adaptées",
            "Comparer train et test et privilégier le modèle qui généralise mieux",
            "Seuil expérimental de 0,48 pour viser 70 % de recall",
            "Sauvegarder et charger le pipeline complet avec Joblib"
        ]
    })
    st.dataframe(challenges, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Limites à reconnaître")
    st.markdown(
        "- **Données fictives :** les résultats ne prouvent pas les performances sur des rendez-vous réels.\n"
        "- **Probabilités non calibrées :** le score affiché ne doit pas être interprété comme une probabilité réelle garantie.\n"
        "- **Sélection sur le test :** le modèle et le seuil ont été choisis en utilisant le même ensemble de test.\n"
        "- **Analyse limitée :** aucune étude de biais ou de performance par sous-groupe n'a été réalisée.\n"
        "- **Causalité :** les relations observées dans les graphiques ne démontrent pas qu'une variable provoque une absence."
    )

    st.divider()
    st.subheader("Conclusion")
    st.success(
        "Nous avons construit une chaîne complète de machine learning : "
        "exploration des données, préparation, comparaison de deux modèles, "
        "évaluation, interprétation, sauvegarde et intégration dans une interface Streamlit."
    )
    st.write(
        "La régression logistique a obtenu le meilleur PR-AUC sur notre expérience "
        "et a été retenue pour la démonstration. Une prochaine étape serait de "
        "valider le modèle sur des données réelles et un jeu de validation indépendant."
    )
    st.title("Merci pour votre attention — Questions ?")