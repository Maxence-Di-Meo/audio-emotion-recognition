# Projet-IA-Deep-Learning

Projet académique de reconnaissance d'émotions vocales à partir de fichiers audio. Le dépôt public contient le notebook principal, la documentation, les métriques et les visualisations de résultats. Les datasets bruts, fichiers audio locaux et poids de modèles lourds sont volontairement exclus du suivi Git.

## Lancement rapide

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook Final_model.ipynb
```

Les données utilisées proviennent de RAVDESS et CREMA-D. Pour réentraîner le modèle, téléchargez les datasets depuis les sources indiquées plus bas, puis adaptez les chemins dans le notebook.

## Sujet, Problématique et Objectifs

### Sujet
Le sujet de ce projet est la reconnaissance des émotions à partir de fichiers audio. L'objectif est de développer un modèle capable de prédire l'émotion exprimée dans un enregistrement audio.

### Problématique
La reconnaissance des émotions est un domaine complexe en raison de la variabilité des expressions vocales entre les individus. Les défis incluent la gestion des bruits de fond, des accents et des variations de ton.

### Objectifs
- Développer un pipeline complet pour la reconnaissance des émotions.
- Utiliser des techniques de prétraitement pour améliorer la qualité des données audio.
- Entraîner un modèle de deep learning pour prédire les émotions.
- Évaluer les performances du modèle et proposer des améliorations.

## Données Utilisées

### RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)
- **Description** : Ce dataset contient 1440 fichiers audio : 60 essais par acteur x 24 acteurs = 1440. Le RAVDESS comprend 24 acteurs professionnels (12 femmes, 12 hommes) vocalisant deux phrases lexicalement identiques avec un accent neutre nord-américain. Les émotions de discours incluent des expressions calmes, heureuses, tristes, en colère, effrayées, surprises et dégoûtées. Chaque expression est produite à deux niveaux d'intensité émotionnelle (normale, forte), avec une expression neutre supplémentaire.
- **Convention de Nom des Fichiers** : Chaque fichier a un nom unique composé d'un identifiant numérique en 7 parties (par exemple, 03-01-06-01-02-01-12.wav). Ces identifiants définissent les caractéristiques du stimulus :
  - **Modality** (01 = full-AV, 02 = video-only, 03 = audio-only).
  - **Vocal channel** (01 = speech, 02 = song).
  - **Emotion** (01 = neutral, 02 = calm, 03 = happy, 04 = sad, 05 = angry, 06 = fearful, 07 = disgust, 08 = surprised).
  - **Emotional intensity** (01 = normal, 02 = strong). NOTE : Il n'y a pas d'intensité forte pour l'émotion 'neutre'.
  - **Statement** (01 = "Kids are talking by the door", 02 = "Dogs are sitting by the door").
  - **Repetition** (01 = 1st repetition, 02 = 2nd repetition).
  - **Actor** (01 à 24. Les acteurs avec des numéros impairs sont des hommes, les acteurs avec des numéros pairs sont des femmes).

- **Exemple de Nom de Fichier** : 03-01-06-01-02-01-12.wav
  - **03** : Audio-only
  - **01** : Speech
  - **06** : Fearful
  - **01** : Normal intensity
  - **02** : Statement "dogs"
  - **01** : 1st Repetition
  - **12** : 12th Actor (Femme, car le numéro d'acteur est pair)

### Fusion des Émotions "Calm" et "Neutral"
Lors de l'analyse des données, nous avons constaté que les émotions "calm" et "neutral" étaient trop similaires et que le modèle avait des difficultés à les distinguer. Pour améliorer la performance du modèle, nous avons décidé de fusionner ces deux émotions en une seule catégorie "neutral". Cette fusion a permis de réduire la confusion entre ces deux émotions et d'améliorer la précision globale du modèle.

## Méthodes de Prétraitement

Le prétraitement des données est une étape cruciale pour préparer les fichiers audio bruts à l'entraînement du modèle de reconnaissance des émotions. Voici les principales étapes de prétraitement effectuées dans ce projet :

### 1. Extraction des Émotions et des Chemins de Fichiers
- **Parcours des fichiers audio** : Les fichiers audio du dataset RAVDESS sont parcourus pour extraire les émotions et les chemins de fichiers. Chaque fichier audio dans le dataset RAVDESS est nommé selon une convention spécifique qui encode des informations sur l'émotion, l'intensité émotionnelle, l'acteur, etc.
- **Stockage des informations** : Les informations extraites sont stockées dans des listes, puis converties en DataFrames pour une manipulation plus facile.

### 2. Création de DataFrame
- **DataFrames pour les émotions et les chemins de fichiers** : Deux DataFrames sont créés : un pour les émotions et un pour les chemins de fichiers. Ces DataFrames sont ensuite concaténés pour former un DataFrame unique contenant toutes les informations nécessaires.
- **Remplacement des codes d'émotions** : Les codes d'émotions numériques sont remplacés par des étiquettes textuelles pour une meilleure lisibilité et compréhension.

### 3. Prétraitement des Données
- **Extraction des caractéristiques audio** : Plusieurs caractéristiques audio sont extraites des fichiers audio, notamment :
  - **Taux de passage par zéro (ZCR)** : Mesure le nombre de fois que le signal audio passe par zéro, ce qui est utile pour détecter les changements rapides dans le signal.
  - **Énergie RMS** : Mesure l'énergie du signal audio, ce qui est utile pour détecter l'intensité du son.
  - **Coefficients cepstraux en fréquence Mel (MFCC)** : Capturent les caractéristiques spectrales du signal audio, ce qui est essentiel pour la reconnaissance des émotions.
- **Fonction d'extraction des caractéristiques** : Une fonction `extract_features` est utilisée pour extraire ces caractéristiques de chaque fichier audio.

### 4. Augmentation des Données
- **Techniques d'augmentation des données** : Pour augmenter la diversité des données d'entraînement et améliorer la robustesse du modèle, plusieurs techniques d'augmentation des données sont appliquées aux fichiers audio :
  - **Ajout de bruit** : Ajout de bruit aléatoire au signal audio pour simuler des conditions d'enregistrement variées.
  - **Étirement temporel** : Modification de la vitesse de lecture du signal audio sans changer la hauteur pour simuler des variations de vitesse de parole.
  - **Décalage** : Décalage du signal audio dans le temps pour simuler des variations de synchronisation.
  - **Changement de hauteur** : Modification de la hauteur du signal audio pour simuler des variations de ton.
- **Création de versions augmentées** : Chaque fichier audio est transformé en plusieurs versions augmentées, et les caractéristiques sont extraites de chacune de ces versions.

### 5. Normalisation des Caractéristiques
- **Normalisation des caractéristiques** : Les caractéristiques extraites sont normalisées pour assurer que toutes les caractéristiques ont des échelles comparables. Cela aide à améliorer la performance et la stabilité du modèle de deep learning.
- **Utilisation de StandardScaler** : Un `StandardScaler` est utilisé pour normaliser les caractéristiques.

### 6. Division des Données
- **Division en ensembles d'entraînement et de test** : Les données sont divisées en ensembles d'entraînement et de test pour évaluer les performances du modèle. Une proportion de 80% des données est utilisée pour l'entraînement, tandis que les 20% restantes sont utilisées pour les tests.

Ces étapes de prétraitement permettent de préparer les données audio brutes pour l'entraînement du modèle de reconnaissance des émotions, en assurant que les caractéristiques pertinentes sont extraites et que les données sont augmentées et normalisées de manière appropriée.

## Architecture du Modèle et Processus d'Entraînement
Le modèle utilisé est un réseau de neurones convolutif (CNN) implémenté avec TensorFlow et Keras. L'architecture du modèle est la suivante :
- **Couches de Convolution** : Pour extraire les caractéristiques des spectrogrammes.
- **Couches de Pooling** : Pour réduire la dimensionnalité.
- **Couches de Dropout** : Pour éviter le surapprentissage.
- **Couches Denses** : Pour la classification finale.

Le modèle est entraîné avec les paramètres suivants :
- **Optimiseur** : Adam avec un taux d'apprentissage de 0.00005.
- **Fonction de Perte** : Categorical Crossentropy.
- **Métrique** : Accuracy.
- **Nombre d'Époques** : 100.
- **Taille de Batch** : 64.

### Processus d'Entraînement

Le processus d'entraînement du modèle de reconnaissance des émotions comprend plusieurs étapes clés, allant de la préparation des données à l'entraînement du modèle et à l'évaluation des performances. Voici les étapes détaillées :

#### 1. Préparation des Données
- **Chargement des fichiers audio et extraction des caractéristiques** :
  - Les fichiers audio sont chargés et les caractéristiques pertinentes sont extraites à l'aide de la fonction `extract_features`. Ces caractéristiques incluent le taux de passage par zéro (ZCR), l'énergie RMS et les coefficients cepstraux en fréquence Mel (MFCC).
  - Les caractéristiques sont extraites pour chaque fichier audio, ainsi que pour les versions augmentées des fichiers audio (ajout de bruit, étirement temporel, décalage et changement de hauteur).

- **Division des données en ensembles d'entraînement et de test** :
  - Les données sont divisées en ensembles d'entraînement et de test pour évaluer les performances du modèle. Une proportion de 80% des données est utilisée pour l'entraînement, tandis que les 20% restantes sont utilisées pour les tests.
  - Les caractéristiques extraites sont normalisées à l'aide d'un `StandardScaler` pour assurer que toutes les caractéristiques ont des échelles comparables.

#### 2. Entraînement du Modèle
- **Compilation du modèle** :
  - Le modèle est compilé avec l'optimiseur Adam et la fonction de perte `categorical_crossentropy`. L'optimiseur Adam est choisi pour sa capacité à ajuster les taux d'apprentissage de manière adaptative, ce qui aide à accélérer la convergence du modèle.
  - La métrique utilisée pour évaluer les performances du modèle est l'accuracy (précision).

- **Définition des callbacks** :
  - Plusieurs callbacks sont utilisés pour améliorer l'entraînement du modèle :
    - **ModelCheckpoint** : Sauvegarde le meilleur modèle basé sur la précision de validation.
    - **EarlyStopping** : Arrête l'entraînement si la précision de validation ne s'améliore pas pendant un certain nombre d'époques, ce qui aide à éviter le surapprentissage.
    - **ReduceLROnPlateau** : Réduit le taux d'apprentissage si la précision de validation ne s'améliore pas pendant un certain nombre d'époques, ce qui aide à affiner le modèle.

- **Entraînement du modèle** :
  - Le modèle est entraîné sur les données d'entraînement avec validation sur les données de test. Le nombre d'époques est fixé à 100 et la taille de batch est de 64.
  - L'entraînement est effectué en utilisant les callbacks définis pour optimiser le processus d'entraînement.

#### 3. Évaluation du Modèle
- **Évaluation des performances** :
  - Les performances du modèle sont évaluées sur les données de test en utilisant la métrique de précision. Le modèle atteint une précision de test de 70%.
  - Les résultats de l'entraînement et de la validation sont visualisés à l'aide de courbes de perte et de précision.

- **Matrice de confusion et rapport de classification** :
  - Une matrice de confusion est générée pour visualiser les performances du modèle sur chaque classe d'émotion.
  - Un rapport de classification est généré pour évaluer les performances du modèle en termes de précision, de rappel et de score F1 pour chaque classe d'émotion.

#### 4. Sauvegarde et Chargement du Modèle
- **Sauvegarde du modèle** :
  - Le modèle est sauvegardé au format JSON et les poids sont sauvegardés au format HDF5. Cela permet de réutiliser le modèle pour des prédictions futures sans avoir à le réentraîner.
  - Le scaler et l'encodeur utilisés pour normaliser les données et encoder les étiquettes sont également sauvegardés pour une utilisation future.

- **Chargement du modèle** :
  - Le modèle et les poids sauvegardés sont chargés pour effectuer des prédictions sur de nouvelles données.
  - Le scaler et l'encodeur sauvegardés sont également chargés pour normaliser les nouvelles données et prédire les émotions.

## Résultats de l'Évaluation et Améliorations Possibles

### Résultats de l'Évaluation

Les performances du modèle de reconnaissance des émotions ont été évaluées à l'aide de plusieurs métriques, notamment la précision, le rappel, le score F1 et la matrice de confusion. Voici les résultats obtenus :

| Modèle           | Batch Size | Epochs | Learning Rate | Prétraitements |Augmentations                 | Training Accuracy | Training Loss | Validation Accuracy | Validation Loss | Data |
|------------------|------------|--------|---------------|-------------------------------|-------------------|---------------|--------------------|-----------------|-----------------|-----------------|
| CNN    | 64         | 100    | 0.00005       | Mel-spectro |Aucune                        | 0.97              | 2        | 0.8               | 2,2           | RAVDESS |
| CNN    | 64         | 100    | 0.00005       | Mel-spectro |Aucune                        | 0.7              | 2        | 0.5               | 2,2           | RAVDESS + CREMA-D |
| CNN     | 64         |  40    | 0.00005       | ZCR,RMS,MFCC |Bruit, Étirement, Décalage, Chg. Hauteur | 1 | 0.28 | 0.89 | 1.00 | RAVDESS |
| CNN    | 64         | 100    | 0.00005       | ZCR,RMS,MFCC |Bruit, Étirement              | 0.78              | 1,6          | 0.70               | 1,7            | RAVDESS |
| CNN             | 64         | 100    | 0.00005       | ZCR,RMS,MFCC |Bruit, Étirement, Décalage    | 0.85              | 1,6          | 0.72            | 1,7            | RAVDESS |
| CNN             | 64         | 100    | 0.00005       | ZCR,RMS,MFCC |Bruit, Décalage, Chg. Hauteur | 0.85              | 1,6          | 0.72            | 1,7            |  RAVDESS |
| CNN      | 64         |  40    | 0.00005       | ZCR,RMS,MFCC |Bruit, Étirement, Décalage, Chg. Hauteur | 1 | 0.28 | 0.89 | 1.00 | RAVDESS |
| CNN      | 64         |  40    | 0.00005       | ZCR,RMS,MFCC |Bruit, Étirement, Décalage, Chg. Hauteur | 1.00 | 0.28 | 0.89 | 0,62 | RAVDESS + CREMA-D |



#### 1. Précision du Modèle
- **Précision de Validation** : Le modèle a atteint une précision de validation de 89% après 40 époques.
- **Perte de Validation** : La perte de validation du modèle était de 1, ce qui indique que le modèle a bien appris les caractéristiques des données de validation sans surapprentissage significatif.

#### 2. Matrice de Confusion
- **Visualisation des Performances** : Une matrice de confusion a été générée pour visualiser les performances du modèle sur chaque classe d'émotion. La matrice de confusion montre le nombre de prédictions correctes et incorrectes pour chaque classe.
- **Interprétation** : La matrice de confusion permet d'identifier les classes d'émotion pour lesquelles le modèle a des difficultés à faire des prédictions correctes. Par exemple, le modèle peut confondre les émotions "calme" et "neutre" en raison de leurs similarités acoustiques.
- **Image de la Matrice de Confusion** : La matrice de confusion finale est illustrée dans le fichier `matrix_final.png`. Cette image montre les performances du modèle sur les données de test, avec des valeurs précises pour chaque classe d'émotion.

#### 3. Rapport de Classification
- **Précision, Rappel et Score F1** : Un rapport de classification a été généré pour évaluer les performances du modèle en termes de précision, de rappel et de score F1 pour chaque classe d'émotion.
  - **Précision** : La précision mesure la proportion de prédictions correctes parmi les prédictions faites pour une classe donnée.
  - **Rappel** : Le rappel mesure la proportion de prédictions correctes parmi les instances réelles d'une classe donnée.
  - **Score F1** : Le score F1 est la moyenne harmonique de la précision et du rappel, fournissant une mesure équilibrée des performances du modèle.

### Améliorations Possibles

Bien que le modèle ait atteint une précision de validation de 89%, il existe plusieurs façons d'améliorer ses performances :

#### 1. Augmentation des Données d'Entraînement
- **Techniques de Data Augmentation** : Utiliser des techniques de data augmentation pour augmenter la taille du dataset. Cela peut inclure l'ajout de bruit, l'étirement temporel, le décalage et le changement de hauteur des fichiers audio.
- **Collecte de Nouvelles Données** : Collecter davantage de données audio étiquetées pour enrichir le dataset et améliorer la diversité des exemples d'entraînement.

#### 2. Utilisation de Modèles Plus Complexes
- **Réseaux de Neurones Récurrents (RNN)** : Explorer l'utilisation de modèles plus complexes comme les réseaux de neurones récurrents (RNN) ou les réseaux de neurones convolutifs-récurrents (CRNN) pour capturer les dépendances temporelles dans les données audio.
- **Transformers** : Expérimenter avec des architectures de type Transformer, qui ont montré des performances exceptionnelles dans diverses tâches de traitement du langage naturel et peuvent être adaptées à la reconnaissance des émotions.

#### 3. Affinage des Hyperparamètres
- **Optimisation des Hyperparamètres** : Utiliser des techniques d'optimisation des hyperparamètres, telles que la recherche en grille (grid search) ou la recherche bayésienne (Bayesian optimization), pour trouver les meilleurs paramètres pour le modèle.
- **Taux d'Apprentissage et Taille de Batch** : Affiner le taux d'apprentissage et la taille de batch pour améliorer la convergence du modèle et éviter le surapprentissage.

#### 4. Enrichissement des Caractéristiques
- **Extraction de Nouvelles Caractéristiques** : Extraire des caractéristiques supplémentaires des fichiers audio, telles que les caractéristiques spectrales, les caractéristiques temporelles et les caractéristiques prosodiques, pour fournir plus d'informations au modèle.
- **Sélection de Caractéristiques** : Utiliser des techniques de sélection de caractéristiques pour identifier les caractéristiques les plus pertinentes et réduire la dimensionnalité des données.

### Évaluation du Modèle

1. **Matrice de Confusion** :
   - Génération d'une matrice de confusion pour visualiser les performances du modèle.
   - Calcul des métriques de classification comme la précision, le rappel et le score F1.

2. **Rapport de Classification** :
   - Génération d'un rapport de classification pour évaluer les performances du modèle sur chaque classe d'émotion.

### Sauvegarde et Chargement du Modèle

La sauvegarde et le chargement du modèle sont des étapes cruciales pour permettre la réutilisation du modèle entraîné sans avoir à le réentraîner à chaque fois. Voici les étapes détaillées pour sauvegarder et charger le modèle de reconnaissance des émotions :

#### 1. Sauvegarde du Modèle
- **Sauvegarde de l'Architecture du Modèle** :
  - L'architecture du modèle est sauvegardée au format JSON. Cela permet de conserver la structure du modèle, y compris les couches, les activations et les connexions.

- **Sauvegarde des Poids du Modèle** :
  - Les poids du modèle sont sauvegardés au format HDF5. Cela permet de conserver les paramètres appris par le modèle pendant l'entraînement.

- **Sauvegarde du Scaler et de l'Encodeur** :
  - Le scaler utilisé pour normaliser les caractéristiques et l'encodeur utilisé pour encoder les étiquettes des émotions sont également sauvegardés. Cela permet de garantir que les nouvelles données sont traitées de la même manière que les données d'entraînement.

#### 2. Chargement du Modèle
- **Chargement de l'Architecture du Modèle** :
  - L'architecture du modèle est chargée à partir du fichier JSON sauvegardé. Cela permet de recréer la structure du modèle.

- **Chargement des Poids du Modèle** :
  - Les poids du modèle sont chargés à partir du fichier HDF5 sauvegardé. Cela permet de restaurer les paramètres appris par le modèle.

- **Chargement du Scaler et de l'Encodeur** :
  - Le scaler et l'encodeur sauvegardés sont chargés pour normaliser les nouvelles données et encoder les étiquettes des émotions de la même manière que les données d'entraînement.

#### 3. Prédiction sur de Nouvelles Données
- **Extraction des Caractéristiques** :
  - Les caractéristiques d'un nouveau fichier audio sont extraites de la même manière que pour les données d'entraînement. Les caractéristiques extraites sont ensuite normalisées à l'aide du scaler chargé.

- **Prédiction de l'Émotion** :
  - Le modèle chargé est utilisé pour prédire l'émotion à partir des caractéristiques extraites. L'émotion prédite est ensuite décodée à l'aide de l'encodeur chargé.

Ces étapes détaillées permettent de sauvegarder et de charger le modèle de manière efficace, garantissant ainsi la réutilisation du modèle pour des prédictions futures sans avoir à le réentraîner.

## Démo ou Application Déployée
Une démo de l'application de reconnaissance des émotions est disponible dans le notebook [Final_model.ipynb](Final_model.ipynb). Vous pouvez exécuter ce notebook pour tester le modèle sur vos propres fichiers audio.

## Enregistrement Audio et Test
Dans la section "Audio Recording and Test" du notebook [Final_model.ipynb](Final_model.ipynb), nous avons implémenté une fonctionnalité permettant d'enregistrer un fichier audio à partir du microphone de l'ordinateur et de tester cet enregistrement avec le modèle de reconnaissance des émotions entraîné. L'audio est enregistré pendant 3 secondes à une fréquence d'échantillonnage de 22050 Hz, puis sauvegardé dans un fichier. Ensuite, le modèle chargé est utilisé pour prédire l'émotion exprimée dans l'audio enregistré. Cette fonctionnalité permet de tester le modèle en temps réel avec des enregistrements audio capturés directement par l'utilisateur.

## Sources

Notre travail sur la reconnaissance des émotions dans l’audio s’est appuyé sur différentes ressources :

- **Données** : La base de données [RAVDESS](https://zenodo.org/record/1188976) (Ryerson Audio-Visual Database of Emotional Speech and Song) a constitué la principale source de données audio utilisée.
- **Outils et Frameworks** : Nous avons utilisé TensorFlow/Keras pour la création et l’entraînement des modèles de Deep Learning, ainsi que des bibliothèques Python telles que `librosa` pour l’extraction des caractéristiques audio.
- **Documentation et Articles de Recherche** : Nous nous sommes également inspirés de la littérature scientifique existante sur la reconnaissance des émotions vocales, notamment les travaux publiés sur [arXiv](https://arxiv.org/) et d’autres revues académiques spécialisées.
- **Kaggle** (RAVDESS): https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio
