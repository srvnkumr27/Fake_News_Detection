# AI-Powered Fake News Detection

A machine learning and NLP project that classifies news articles as **Real** or **Fake**. It compares four classifiers across three feature configurations: text only, numeric signals only, and both.

Developed as part of the **Summer Internship Program in AI & ML, 2026** at the Indian Institute of Computing and Technology (IICT).

> **Read this first.** Every model scores 100% on the held-out test set. That is because the dataset is synthetic and its classes are trivially separable, not because the models detect fake news well. The project shows that the pipeline works. It does not measure real-world fake-news detection.

## Dataset

The notebook reads a file named `train.csv` with 1,200 articles and 14 columns. The classes are balanced (600 Real and 600 Fake) and no values are missing.

**The dataset is not included in this repository.** `data/data.zip` is a 2-byte placeholder, not a real archive. The origin and licence of the dataset are not recorded here. *Add the source and licence of `train.csv` to this section.*

| Column | Description |
|---|---|
| `title`, `full_text` | Headline and article body |
| `source_name` | Publishing outlet |
| `publish_date`, `category`, `country` | Article metadata |
| `sentiment_score`, `clickbait_score`, `emotional_word_ratio`, `readability_score`, `source_trust_score` | Five numeric signals |
| `text_embedding` | Precomputed 768-dimension embedding |
| `label` | 0 = Real, 1 = Fake |

### Why the scores are perfect

The notebook's own checks show three reasons:

1. **The text is templated.** The first rows have titles such as "Official Report on Politics Development" and bodies that start "This article provides detailed analysis based...". After cleaning, the Bag-of-Words and TF-IDF vocabulary contains only **28 terms**, even though the vectorizers allow 5,000.
2. **Outlets are split by label.** The five Real outlets (BBC, CNN, Reuters, Al Jazeera, Dawn) never publish Fake articles, and the five Fake outlets (DailyExposeNow, GlobalShockNews, InsiderBuzz, ViralNow24, WorldTruthDaily) never publish Real ones.
3. **Three numeric signals do not overlap between classes.** `clickbait_score`, `emotional_word_ratio` and `source_trust_score` have non-overlapping ranges for Real and Fake. `sentiment_score` and `readability_score` do overlap.

The text-only configuration and the numeric-only configuration each reach 1.00 on their own. So the templated text alone, or the three non-overlapping numeric signals alone, is enough for a perfect score.

## Method

### Text preprocessing

Lowercase. Remove URLs and HTML tags. Remove punctuation and digits. Normalise whitespace. Tokenise manually. Remove stopwords with a manual list. Remove single-character tokens. Title and body are joined into one text field first.

### Features

- **TF-IDF** on the cleaned text (a Bag-of-Words version is also computed and inspected but not used by any model).
- **Numeric features:** the five signals, standardised with `StandardScaler`.
- **Combined:** TF-IDF and numeric features side by side.

The 768-dimension embeddings are loaded and checked (1,200 x 768) but are **not used by any evaluated model**.

### Evaluation

One stratified 80/20 split with `random_state=42`, giving 240 test articles (120 Real and 120 Fake).

| Model | Settings |
|---|---|
| K-Nearest Neighbors | 5 neighbours |
| Logistic Regression | `max_iter=1000` |
| Random Forest | 100 trees |
| MLP neural network | one hidden layer of 100 units, `max_iter=300` |

Metrics: accuracy, precision, recall, F1 and confusion matrices.

## Results

Test accuracy on 240 articles. Precision, recall and F1 are also 1.00 for both classes in every cell.

| Model | TF-IDF | Numeric | Combined |
|---|---:|---:|---:|
| KNN | 1.00 | 1.00 | 1.00 |
| Logistic Regression | 1.00 | 1.00 | 1.00 |
| Random Forest | 1.00 | 1.00 | 1.00 |
| MLP | 1.00 | 1.00 | 1.00 |

### Feature importance

The Random Forest on the combined features ranks these highest: `detailed`, `official`, `emotional_word_ratio`, `analysis`, `sources`, `article`, `believe`, `revelation`, `source_trust_score`.

Read this as what the forest splits on in a templated dataset, not as what marks fake news in general. Words like `detailed`, `official` and `analysis` look like template words.

## Limitations

- **Synthetic, separable data.** See [Why the scores are perfect](#why-the-scores-are-perfect). Results say nothing about real articles or unseen outlets.
- **Preprocessing fitted on all data.** The TF-IDF vectorizer and the scaler are fitted on all 1,200 articles before the train/test split. On this dataset the effect is hidden by the perfect scores, but it is a leakage pattern to avoid.
- **Features that give away the label.** `source_trust_score` separates the classes completely, so a model can read the label from it. `source_name` is also split by label. The notebook does not feed it to a model, but it shows how the dataset was built.
- **Single split.** There is no cross-validation. `cross_val_score` is imported in the notebook but not used.
- **Out-of-distribution check fails.** The notebook's final example classifies "Government announces a new policy for higher education." with numeric values in the Real range. The Random Forest predicts **Fake (1)**. The cause was not investigated, but it shows the models have not learned to judge unfamiliar text.

## Reproduce the results

1. Obtain `train.csv` (see [Dataset](#dataset)) and place it in the folder you run the notebook from.
2. Install the libraries:
   ```bash
   pip install pandas numpy scikit-learn scipy matplotlib seaborn jupyter
   ```
3. Open `notebook/fake_news_detection-checkpoint.ipynb` in Jupyter, JupyterLab or Google Colab and run all cells. The saved notebook used a Python 3.13.9 kernel.

To get the repository:

```bash
git clone https://github.com/srvnkumr27/Fake_News_Detection.git
cd Fake_News_Detection
```

## Repository contents

```text
Fake_News_Detection/
├── data/
│   └── data.zip                        # 2-byte placeholder, not the dataset
├── notebook/
│   └── fake_news_detection-checkpoint.ipynb
├── Fake_News_Detection_Report_Final.pdf
├── LICENSE
└── README.md
```

## Future work

- Test on real, noisier fake-news datasets
- Split by outlet so models are tested on publishers they have not seen
- Remove `source_name` and `source_trust_score` and re-evaluate
- Fit the vectorizer and scaler on the training split only
- Cross-validation, hyperparameter tuning and probability calibration
- Use the precomputed embeddings and try transformer-based models

## Report

*AI-Powered Fake News Detection Using Text Classification: A Comparative Study of Parametric and Non-Parametric Machine Learning Models* (`Fake_News_Detection_Report_Final.pdf`, 7 pages).

## Author

**M. Sravan Kumar Varma**
B.Tech, Computer Science and Engineering (AI & ML)
CMR Technical Campus, Hyderabad

- Email: `srvnkumr27@gmail.com`
- GitHub: https://github.com/srvnkumr27

## License

MIT. See [LICENSE](LICENSE). The license covers this repository's own files. It does not cover the dataset.
