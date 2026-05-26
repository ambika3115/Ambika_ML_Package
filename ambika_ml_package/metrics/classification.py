import numpy as np

# -------------------
# Accuracy
# -------------------
def accuracy(y, y_pred):
    return np.mean(y == y_pred)


# -------------------
# Confusion Matrix helpers
# -------------------
def confusion_matrix(y, y_pred):
    tp = np.sum((y == 1) & (y_pred == 1))
    tn = np.sum((y == 0) & (y_pred == 0))
    fp = np.sum((y == 0) & (y_pred == 1))
    fn = np.sum((y == 1) & (y_pred == 0))
    return tp, tn, fp, fn


# -------------------
# Precision
# -------------------
def precision(y, y_pred):
    tp, tn, fp, fn = confusion_matrix(y, y_pred)
    return tp / (tp + fp + 1e-8)


# -------------------
# Recall
# -------------------
def recall(y, y_pred):
    tp, tn, fp, fn = confusion_matrix(y, y_pred)
    return tp / (tp + fn + 1e-8)


# -------------------
# F1 Score
# -------------------
def f1_score(y, y_pred):
    p = precision(y, y_pred)
    r = recall(y, y_pred)
    return 2 * (p * r) / (p + r + 1e-8)


# -------------------
# ROC-AUC (simple implementation)
# -------------------
def roc_auc_score(y_true, y_scores):
    """
    y_scores = probability / confidence values (NOT class labels)
    """
    # Sort by score
    desc = np.argsort(-y_scores)
    y_true = np.array(y_true)[desc]

    tp = 0
    fp = 0

    tp_total = np.sum(y_true == 1)
    fp_total = np.sum(y_true == 0)

    if tp_total == 0 or fp_total == 0:
        return 0.0

    tpr_list = []
    fpr_list = []

    for val in y_true:
        if val == 1:
            tp += 1
        else:
            fp += 1

        tpr_list.append(tp / tp_total)
        fpr_list.append(fp / fp_total)

    # trapezoidal area
    auc = 0
    for i in range(1, len(tpr_list)):
        auc += (fpr_list[i] - fpr_list[i - 1]) * (tpr_list[i] + tpr_list[i - 1]) / 2

    return auc