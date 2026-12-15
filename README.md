# Decoding the Rhythms of Emotion: A Sentimental Journey Through Music Genres

Text Mining project, NOVA IMS, 2026/27 (Group 19)

Carlota Marto, Henrique Santos, Laura Lisboa and Tiago Carvalho

We use song lyrics for two tasks:

1. **Genre classification:** predict the genre of a song (pop, rap, rock, R&B, country or misc) from its lyrics.
2. **Sentiment analysis:** study how positive or negative the lyrics are across genres, decades, popularity and parts of the song.

## Workflow

```mermaid
flowchart TD
    A["<b>Notebook 1</b><br/>Introduction, literature and expected results"]
    D[("Datasets/<br/>train.csv and test.csv")]
    B["<b>Notebook 2</b><br/>Exploration, cleaning and normalization"]
    C1[("train_for_classification.pkl<br/>test_for_classification.pkl")]
    C2[("sentiment_analysis.pkl")]
    E["<b>Notebook 3</b><br/>Vectorization, models, tuning and evaluation"]
    F["<b>Notebook 4</b><br/>Sentiment analysis (VADER and TextBlob)"]
    G[("submission.csv<br/>Kaggle predictions")]
    H["<b>Notebook 5</b><br/>Conclusion, limitations and future work"]

    A --> B
    D --> B
    B -->|"lyrics without punctuation"| C1
    B -->|"punctuation and capitals kept"| C2
    C1 --> E
    C2 --> F
    E --> G
    E --> H
    F --> H
```

| Notebook | What it does |
|---|---|
| `01 Introduction` | Abstract, goals, literature review and expected results |
| `02 Data Exploration and Preprocessing` | Explores the songs and prepares the lyrics for each task |
| `03 Vectorization and Modelling` | Compares text representations and models, tunes the best one and predicts the test set |
| `04 Sentiment Analysis` | Scores the lyrics and answers four research questions |
| `05 Conclusion` | Compares the results with what we expected |

## How to run

1. Install the packages (Python 3.13.7):

   ```
   pip install -r requirements.txt
   ```

2. Put `train.csv` and `test.csv` in the `Datasets/` folder.
3. Run **Notebook 2** first. It creates the three `.pkl` files that the other notebooks read.
4. Run **Notebook 3** and **Notebook 4**, in any order. Notebooks 1 and 5 only have text.

Notes:

* An internet connection is needed the first time, to download the NLTK resources.
* The grid and random searches of Notebook 3 take hours, so they are commented out. Their results are read from `grid_results_section3.csv` and `random_search_section3.csv`, which must stay in the main folder.
* Notebook 4 saves the sentiment scores in `vader_scores.pkl` and `textblob_scores.pkl`, so the first run takes about one hour and the next ones are faster.

## Main results

**Genre classification**

TF-IDF of the words and section tags → 10,000 best features (chi-square) → Logistic Regression trained with SGD → one score offset per genre

| | Macro F1 |
|---|---|
| Most frequent genre (baseline) | 0.097 |
| Validation set | 0.548 |
| Kaggle | 0.560 |

`rap` is the easiest genre to identify (F1 of 0.87), while `rb` (0.31) and `country` (0.33) are the hardest.

**Sentiment analysis**

* `country` and R&B have the most positive lyrics and `rap` the most negative, but all the genres are close to neutral on average.
* The lyrics became less positive in all five music genres since the 1980s.
* The sentiment of a song says almost nothing about its number of views.

## Other files

* `utils/`: the functions used in the notebooks (preprocessing, modelling, sentiment and charts).
* `requirements.txt`: the package versions.
