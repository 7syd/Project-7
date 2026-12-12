import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)


def evaluate_model(y_true, y_pred, y_prob=None):
    """
    Display classification metrics and return evaluation results.
    """

    print("Accuracy:", accuracy_score(y_true, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    print(cm)

    results = {
        "accuracy": accuracy_score(y_true, y_pred),
        "confusion_matrix": cm
    }

    if y_prob is not None:
        results["roc_auc"] = roc_auc_score(y_true, y_prob)
        results["average_precision"] = average_precision_score(
            y_true, y_prob
        )

        print("\nROC-AUC:", results["roc_auc"])
        print("Average Precision:", results["average_precision"])

    return results


def plot_confusion_matrix(y_true, y_pred):
    """
    Plot the confusion matrix as a heatmap.
    """

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-Disaster", "Disaster"],
        yticklabels=["Non-Disaster", "Disaster"]
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title("Confusion Matrix")

    plt.tight_layout()
    plt.show()