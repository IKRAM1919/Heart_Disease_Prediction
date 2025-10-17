
# 🩺 Projet : Prédiction du Risque Cardiovasculaire avec PySpark MLlib

##  Contexte
Les **maladies cardiovasculaires** représentent l’une des principales causes de mortalité dans le monde.  
Grâce aux données médicales issues d’examens de routine (âge, pression artérielle, cholestérol, etc.), il est possible d’anticiper les risques et d’aider au **diagnostic précoce** à l’aide de modèles d’apprentissage automatique.

Ce projet vise à construire un **pipeline complet de Machine Learning avec PySpark** pour prédire la présence d’une maladie cardiovasculaire à partir de données patients.

---

##  Objectifs du projet
- Nettoyer et préparer les données médicales.  
- Réaliser une analyse exploratoire (EDA) pour identifier les tendances clés.  
- Effectuer un encodage et une normalisation des variables.  
- Construire un **pipeline ML PySpark** intégrant le prétraitement et le modèle.  
- Entraîner plusieurs modèles : **Régression Logistique**, **Random Forest**, **Gradient Boosted Trees**.  
- Évaluer et comparer les modèles via des métriques (Accuracy, F1, Recall, AUC).  
- Interpréter les résultats et identifier les **facteurs influents**.  
- Sauvegarder le pipeline complet pour de futures prédictions.

---

##  User Stories
- **Analyste santé** : comprendre les facteurs de risque les plus influents.  
- **Médecin / chercheur** : disposer d’un outil prédictif pour estimer le risque patient.  
- **Data Scientist** : tester et comparer plusieurs algorithmes pour obtenir le meilleur modèle.

---

##  Architecture du Pipeline ML

```text
1️⃣ Chargement & Nettoyage des données
   └─ Suppression valeurs manquantes, codage des catégories

2️⃣ Analyse exploratoire (EDA)
   └─ Statistiques descriptives & visualisations (histogrammes, boxplots)

3️⃣ Prétraitement
   ├─ Encodage des variables catégorielles (StringIndexer, OneHotEncoder)
   ├─ Normalisation des variables numériques (StandardScaler)
   └─ Assemblage final des features (VectorAssembler)

4️⃣ Modélisation
   ├─ Logistic Regression
   ├─ Random Forest
   └─ Gradient Boosted Trees

5️⃣ Évaluation
   ├─ Accuracy, Precision, Recall, F1-score, AUC
   └─ Matrice de confusion

6️⃣ Interprétation
   └─ Importance des features et analyse par sous-groupes (sexe, âge)

7️⃣ Sauvegarde du modèle
   └─ Pipeline complet enregistré (PipelineModel.save)
````

---

##  Technologies & Outils

| Outil                             | Utilisation                            |
| --------------------------------- | -------------------------------------- |
| **PySpark MLlib**                 | Prétraitement, pipeline, modélisation  |
| **Pandas / Matplotlib / Seaborn** | Analyse exploratoire et visualisations |
| **Google Colab**                  | Exécution du notebook                  |
| **GitHub**                        | Hébergement du code et des livrables   |

---

##  Installation & Exécution (Google Colab)

### Étape 1 : Installation de Spark

Exécuter la cellule suivante au début du notebook :

```bash
!apt-get install openjdk-11-jdk-headless -qq
!wget -q https://archive.apache.org/dist/spark/spark-3.3.2/spark-3.3.2-bin-hadoop3.tgz
!tar xf spark-3.3.2-bin-hadoop3.tgz
!pip install -q findspark
```

### Étape 2 : Configuration de l’environnement

```python
import os, findspark
os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-11-openjdk-amd64"
os.environ["SPARK_HOME"] = "/content/spark-3.3.2-bin-hadoop3"
findspark.init()
```

### Étape 3 : Exécuter le notebook

1. Ouvrir `notebooks/script1.ipynb`
2. Lancer les cellules dans l’ordre :

   * Chargement & nettoyage
   * EDA
   * Prétraitement & pipeline
   * Entraînement & évaluation
   * Sauvegarde du modèle
3. Visualiser les résultats et métriques dans les sorties du notebook.

---

##  Résultats principaux (exemple)

| Modèle                 | Accuracy | F1-score | Precision|
| ---------------------- | -------- | -------- | -------- |
| Logistic Regression    | 0.88     | 0.83     | 0.88     |
| Random Forest          | 0.87     | 0.87     | 0.91     |
| Gradient Boosted Trees | **0.71** | **0.89** | **0.93** |

 **Variables les plus influentes** :

1. Âge
2. Cholestérol
3. Pression artérielle
4. Fréquence cardiaque maximale
5. ST Depression (Oldpeak)



---

##  Structure du dépôt

```
Heart_Disease/
├── data/                     # Données brutes ou nettoyées
│   └── heart-disease.csv
├── notebooks/
│   └── script1.ipynb
├── models/
│   └── pipeline_model_rf/    # PipelineModel sauvegardé
├── requirements.txt
└── README.md
```

---

##  Interprétation & Analyse

* Le modèle **GBTClassifier** offre la meilleure performance générale.
* Les variables liées à l’âge, au cholestérol et à la pression artérielle sont les plus déterminantes.
* Des différences légères apparaissent entre les sous-groupes hommes/femmes.
* Le pipeline est entièrement **reproductible** et peut être réutilisé pour de nouvelles prédictions.

---

##  Sauvegarde & Prédictions futures

Le pipeline complet est sauvegardé avec :

```python
cvModel.bestModel.write().overwrite().save("/content/models/pipeline_model_rf")
```

Pour le recharger :

```python
from pyspark.ml import PipelineModel
model = PipelineModel.load("/content/models/pipeline_model_rf")
pred = model.transform(new_data)
```

---

##  Perspectives d’amélioration

* Gestion du déséquilibre de classes (SMOTE / class weights).
* Utilisation de pipelines multi-modèles avec `CrossValidator`.
* Déploiement API (FastAPI/Streamlit) pour prédictions en ligne.
* Visualisations interactives avec Plotly.

---

## 👩‍💻 Auteure

**Ikram Naoui**
Data Scientist | Passionnée par l’IA et la santé numérique

---

## 📄 Licence

Ce projet est distribué sous licence MIT.
