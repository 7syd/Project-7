# Disaster Tweet Classification

This is my Natural Language Processing project, where I built a machine
learning model to identify whether a tweet is related to a disaster or
not.

The project covers the complete workflow, starting from exploring and
cleaning the dataset to training models, checking their performance, and
creating a small Flask web app to test predictions.

## About the Project

Tweets are short and can contain informal language, abbreviations, and
words with different meanings depending on the context. Because of this,
identifying actual disaster-related tweets is not always
straightforward.

For this project, I used a labelled tweet dataset and trained different
machine learning models to classify the text into two categories:

-   **0 -- Non-Disaster**
-   **1 -- Disaster**

The aim was to compare a few models, select the best-performing
approach, and make it usable through a simple web application.

## Dataset

The dataset contains **7,613 tweets** with the following columns:

  Column       Description
  ------------ ----------------------------------------------
  `id`         ID of the tweet
  `keyword`    Keyword associated with the tweet
  `location`   Location information
  `text`       Actual tweet text
  `target`     Whether the tweet is disaster-related or not

### Class Distribution

  Category         Number of tweets   Percentage
  -------------- ------------------ ------------
  Non-Disaster                4,342       57.03%
  Disaster                    3,271       42.97%

I mainly used the `text` column for training. The `location` column had
a large number of missing values, so I did not use it in the final
model.

## What I Did

### 1. Exploratory Data Analysis

I explored the dataset to understand its structure and identify
patterns. This included:

-   Checking the distribution of both classes.
-   Looking at tweet length.
-   Finding the most common words.
-   Checking how some keywords were related to the disaster class.
-   Checking repeated tweets and records with conflicting labels.

I also found repeated tweet texts in the dataset. To reduce the chance
of the same text appearing in both training and testing data, I used
`StratifiedGroupKFold` with cleaned tweet text as the group.

### 2. Text Preprocessing

Before training, I cleaned the tweet text using a preprocessing
function.

The cleaning steps included:

-   Converting text to lowercase.
-   Removing URLs and user mentions.
-   Handling HTML entities and Unicode characters.
-   Removing punctuation and special characters.
-   Removing the `#` symbol but keeping the hashtag word.
-   Removing extra spaces.

I kept negations because words such as "not" can change the meaning of a
sentence.

### 3. TF-IDF

I used **TF-IDF (Term Frequency--Inverse Document Frequency)** to
convert the cleaned text into numerical features that the models could
understand.

The main settings were:

  Parameter        Value
  ---------------- --------
  `max_features`   20,000
  `ngram_range`    (1, 2)
  `min_df`         2
  `max_df`         0.95
  `sublinear_tf`   True

I also tried adding extra text-related numerical features and keyword
information, but those experiments did not improve the results. So I
kept the TF-IDF text-based approach.

### 4. Model Training

I trained and compared these three models:

-   Logistic Regression
-   Linear SVM
-   Multinomial Naive Bayes

### Model Comparison

These are the results from the initial model comparison:

  -------------------------------------------------------------------------
  Model               Accuracy       Disaster       Disaster    Disaster F1
                                    Precision         Recall 
  ------------- -------------- -------------- -------------- --------------
  Logistic            0.804205       0.795681       0.732416       0.762739
  Regression                                                 

  Linear SVM          0.785151       0.772955       0.707951       0.739026

  Multinomial         0.777267       0.863741       0.571865       0.688132
  Naive Bayes                                                
  -------------------------------------------------------------------------

Logistic Regression gave the best overall accuracy and F1-score, so I
selected it for the next stage.

### 5. Threshold Selection

I tested different classification thresholds for Logistic Regression
instead of directly using the default value of `0.50`.

I used a validation split to compare the F1-score at different
thresholds. The threshold that performed best among the tested values
was:

**Selected threshold: `0.45`**

This gave a validation F1-score of `0.747698` for the Disaster class.

## Final Model Evaluation

After selecting the threshold, I ran the final pipeline and evaluated
the model on the test split.

  Metric                   Result
  -------------------- ----------
  Accuracy                   0.76
  Disaster Precision         0.74
  Disaster Recall            0.69
  Disaster F1-score          0.72
  ROC-AUC                0.854250
  Average Precision      0.842650

### Confusion Matrix

  Actual / Predicted     Non-Disaster   Disaster
  -------------------- -------------- ----------
  Non-Disaster                    709        159
  Disaster                        200        454

The model correctly predicted 709 non-disaster tweets and 454 disaster
tweets. It also made 159 false-positive predictions and missed 200
disaster tweets.

**A note about the results:** The test split was used during the initial
model comparison and threshold exploration before I selected the
threshold using validation data. Because of this, the final test
evaluation is not a completely untouched independent evaluation. This
should be kept in mind when interpreting the scores.

## Flask Web Application

I created a small web application using Flask so that the model can be
tested without running the notebook.

The application:

1.  Takes a tweet or sentence as input.
2.  Checks that the input is not empty and is within the 1,000-character
    limit.
3.  Cleans the text using the same preprocessing function.
4.  Converts it using the saved TF-IDF vectorizer.
5.  Gets the prediction score from the Logistic Regression model.
6.  Displays either **Disaster Related** or **Not Disaster Related**.

The app uses these saved files from the `models` folder:

-   `disaster_model.pkl`
-   `tfidf_vectorizer.pkl`
-   `classification_threshold.pkl`

The score shown by the application is the model's output for the
Disaster class. It is not a verified probability that a real disaster
has occurred.

## Project Folder Structure

``` text
Disaster_Tweet_Classification/
├── app/
│   ├── app.py
│   └── templates/
│       └── index.html
├── data/
│   └── disaster_tweets.csv
├── graphs/
├── models/
│   ├── disaster_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── classification_threshold.pkl
├── notebooks/
│   └── Disaster_Tweet_Classification.ipynb
├── screenshots/
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── train.py
│   ├── evaluate.py
│   └── pipeline.py
├── requirements.txt
└── README.md
```

Some folders, such as `graphs` and `screenshots`, may be empty until the
exported files are added.

## How to Run the Project

### Requirements

-   Python
-   pip

### 1. Clone or download the project

``` bash
git clone <repository-url>
cd Disaster_Tweet_Classification
```

Replace `<repository-url>` with your repository link. If you downloaded
the project as a ZIP file, extract it and open the project folder in
your terminal.

### 2. Create a virtual environment

For Windows:

``` bash
python -m venv .venv
.venv\Scripts\activate
```

For macOS / Linux:

``` bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install the required packages

``` bash
pip install -r requirements.txt
```

If you have not created `requirements.txt` yet, you can install the main
packages with:

``` bash
pip install Flask pandas numpy scikit-learn joblib scipy
```

### 4. Run the Flask app

Make sure the three saved model files are inside the `models` folder.
Then run this command from the main project directory:

``` bash
python app/app.py
```

Open the local URL shown in the terminal. It will usually be:

``` text
http://127.0.0.1:5000/
```

Press `Ctrl + C` in the terminal to stop the app.

## Limitations

There are a few things that the model does not handle very well:

-   It learns word patterns from the training data and does not
    understand context like a person.
-   Figurative sentences can be confusing for the model. For example,
    **"The movie is a disaster"** may be predicted as disaster-related
    because of the word `disaster`.
-   Sarcasm, unusual wording, and missing context can affect
    predictions.
-   The model only looks at the tweet text. It does not verify the
    information or check whether an event actually happened.
-   The model can still make both false-positive and false-negative
    predictions.

This is a learning project and a basic classification prototype. It
should not be used as an emergency alert system.

## Things I Could Improve Later

-   Try transformer models such as BERT.
-   Use a larger and more varied dataset.
-   Improve how the model handles context and figurative language.
-   Experiment with probability calibration and different thresholds.
-   Add more testing and improve the web application.

## References

-   [Scikit-learn documentation](https://scikit-learn.org/stable/)
-   [TF-IDF and text feature
    extraction](https://scikit-learn.org/stable/modules/feature_extraction.html)
-   [Logistic
    Regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)
-   [Support Vector
    Machines](https://scikit-learn.org/stable/modules/svm.html)
-   [Naive
    Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html)
-   [Flask documentation](https://flask.palletsprojects.com/)

------------------------------------------------------------------------

**Project:** Disaster Tweet Classification\
**Author:** \[Siddheya Lohar\]\
**Domain:** NLP / Machine Learning
