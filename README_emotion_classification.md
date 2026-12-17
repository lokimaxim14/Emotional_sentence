# Emotion Classification and Sentiment Analysis

## Project Overview

This project analyzes text sentences and predicts emotions using a machine-learning model. It also performs sentiment analysis using two lexicon-based approaches: VADER and the Opinion Lexicon.

The notebook used for this README is `emotion_sentence.ipynb`, and the dataset is `combined_emotion.csv`.

## Implemented Models and Techniques

The notebook contains **one trained machine-learning classification model** and **two lexicon-based sentiment analysis methods**.

| Model / technique | Type | Purpose |
|---|---|---|
| XGBoost (`XGBClassifier`) | Supervised machine learning | Predicts one of six emotion classes from a sentence |
| VADER (`SentimentIntensityAnalyzer`) | Lexicon/rule-based sentiment analysis | Calculates negative, neutral, positive and compound sentiment scores |
| Opinion Lexicon | Lexicon-based sentiment analysis | Counts positive and negative words and assigns a sentiment label |

### Text feature extraction

- **CountVectorizer** converts the cleaned sentences into numerical word-count features for the XGBoost classifier.
- CountVectorizer is a feature-extraction technique, not a prediction model.

### Important clarification

The notebook does **not** implement TF-IDF, Random Forest, Logistic Regression, Decision Tree, SVC/SVM or XGBoost alternatives. The machine-learning pipeline that is actually trained is **CountVectorizer + XGBClassifier**.

## Dataset

- File: `combined_emotion.csv`
- Original shape reported in the notebook: **422,746 rows × 2 columns**
- Columns: `sentence`, `emotion`
- Missing-value check: 0 missing values in either column.
- The notebook cleans the text, removes sentences that have conflicting emotion labels, and removes duplicate sentences.

After the conflict and duplicate filtering, the emotion counts reported by the notebook are:

| Emotion label | Number of records |
|---|---:|
| joy | 129,364 |
| sad | 116,044 |
| anger | 52,327 |
| fear | 39,584 |
| love | 24,378 |
| suprise | 9,830 |
| **Total** | **371,527** |

The spelling `suprise` is retained as it appears in the dataset.

## Text Preprocessing

The notebook performs these preprocessing steps:

1. Converts sentence text to lowercase.
2. Removes URLs.
3. Removes characters other than lowercase English letters and whitespace.
4. Replaces repeated whitespace with a single space and trims leading/trailing spaces.
5. Removes empty sentences.
6. Identifies sentences associated with more than one emotion and removes those conflicting sentences.
7. Removes duplicate sentences.
8. Encodes emotion labels into numeric values using `LabelEncoder`.

## Model 1: XGBoost Emotion Classification

### Pipeline

The notebook creates a Scikit-learn pipeline containing:

1. `CountVectorizer(stop_words=None)` — converts sentences into word-count vectors.
2. `XGBClassifier` — learns to classify the vectors into the six emotion classes.

The recorded XGBoost settings include:
- Objective: `multi:softmax`
- Number of classes: number of classes learned by `LabelEncoder` (6)
- Maximum depth: 6
- Learning rate: 0.1
- Number of estimators: 100
- Random state: 42
- Number of jobs: -1

The data is split into training and testing sets using an 80:20 split, `random_state=42`, and stratification by emotion label.

### Recorded evaluation results

| Metric | Result |
|---|---:|
| Accuracy | **92.8942%** |
| Weighted precision | **93.1619%** |
| Weighted recall | **92.8942%** |
| Weighted F1-score | **92.9011%** |

### Per-class results

| Emotion | Precision | Recall | F1-score | Test support |
|---|---:|---:|---:|---:|
| anger | 0.95 | 0.89 | 0.92 | 10,465 |
| fear | 0.94 | 0.92 | 0.93 | 7,917 |
| joy | 0.89 | 0.96 | 0.93 | 25,873 |
| love | 0.89 | 0.97 | 0.93 | 4,876 |
| sad | 0.97 | 0.90 | 0.94 | 23,209 |
| suprise | 0.87 | 0.97 | 0.92 | 1,966 |

The test set contains 74,306 records.

## Model 2: VADER Sentiment Analysis

The notebook uses NLTK's `SentimentIntensityAnalyzer` on the original dataset sentences. VADER returns:
- Negative score (`neg`)
- Neutral score (`neu`)
- Positive score (`pos`)
- Compound score (`compound`)

The notebook assigns labels using these thresholds:
- Compound score >= 0.05: **Positive**
- Compound score <= -0.05: **Negative**
- Otherwise: **Neutral**

### Recorded VADER distribution

| Sentiment | Number of records |
|---|---:|
| Positive | 219,196 |
| Negative | 186,067 |
| Neutral | 17,483 |

The notebook also creates a cross-tabulation comparing the dataset's emotion labels with VADER sentiment labels and saves the output as `emotion_vader_output.csv`.

## Model 3: Opinion Lexicon

The notebook uses NLTK's Opinion Lexicon, which contains positive and negative word lists.

For each sentence:
1. Tokenizes the lowercase text.
2. Counts words found in the positive word list.
3. Counts words found in the negative word list.
4. Calculates `score = positive_count - negative_count`.
5. Assigns:
   - Score > 0: **Positive**
   - Score < 0: **Negative**
   - Score = 0: **Neutral**

### Recorded Opinion Lexicon distribution

| Sentiment | Number of records |
|---|---:|
| Positive | 164,741 |
| Negative | 160,672 |
| Neutral | 97,333 |

The notebook compares the Opinion Lexicon results with VADER and reports that both methods agree on **66.6954%** of the tweets.

## Combined Prediction for New Text

The notebook includes an interactive example that asks the user to enter a sentence or tweet. It then:
- Runs VADER and displays its scores and sentiment.
- Runs Opinion Lexicon and displays positive/negative counts, score and sentiment.
- Cleans the input and sends it through the saved CountVectorizer + XGBoost pipeline to predict one of the six emotions.

Example recorded in the notebook:

**Input:** `i love that movie very much`

- VADER result: Positive
- Opinion Lexicon result: Positive
- Predicted emotion: joy

The trained pipeline and label encoder are saved together in `emotional_xgb_classification.pkl` using `joblib`.

## Visualizations Included

The notebook generates:
- Emotion-class frequency bar chart.
- Most frequently occurring words bar chart.
- Word cloud.
- VADER sentiment distribution chart.
- VADER sentiment by emotion chart.

## Requirements

The notebook uses Python and these packages/libraries:

- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn
- xgboost
- nltk
- wordcloud
- joblib

In Google Colab, the notebook also mounts Google Drive to load the dataset and uses `files.download()` to download the saved model.

Example installation command:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost nltk wordcloud joblib
```

NLTK resources downloaded in the notebook:

```python
import nltk

nltk.download("vader_lexicon")
nltk.download("opinion_lexicon")
nltk.download("punkt")
nltk.download("punkt_tab")
```

## Running the Project

1. Open `emotion_sentence.ipynb` in Google Colab or Jupyter Notebook.
2. Make `combined_emotion.csv` available at the dataset path expected by the notebook, or update the CSV path in the loading cells.
3. Install/import the required packages and download the NLTK resources.
4. Run the notebook cells in order.
5. Review the XGBoost evaluation metrics and the VADER/Opinion Lexicon analysis.
6. Run the interactive prediction cell and enter a sentence to see its sentiment and predicted emotion.

## Output Files

- `emotional_xgb_classification.pkl` — saved XGBoost pipeline and label encoder.
- `emotion_vader_output.csv` — dataset with VADER scores and sentiment labels.

The notebook also computes Opinion Lexicon results and displays the comparison, but it does not save a separate Opinion Lexicon CSV in the shown cells.

## Notes

- The reported XGBoost metrics are the saved outputs from this notebook run; results can differ if the data, preprocessing, split or model settings change.
- VADER and Opinion Lexicon produce **sentiment polarity** (Positive/Negative/Neutral), while the XGBoost classifier predicts **emotion categories** (anger, fear, joy, love, sad, suprise). These are related but different tasks.
- The notebook's XGBoost parameter is written as `eval_metrics`. XGBoost prints a warning that this parameter is unused. The README does not treat it as an active evaluation setting.
