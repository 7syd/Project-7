from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB


def get_models():
    """
    Return the classification models used for comparison.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),

        "Linear SVM": LinearSVC(
            class_weight="balanced",
            random_state=42
        ),

        "Multinomial Naive Bayes": MultinomialNB()
    }


def train_final_model(X_train, y_train):
    """
    Train the selected Logistic Regression model.
    """
    model = LogisticRegression(
        C=1,
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)

    return model