import logging
import numpy as np
import torch
from sklearn import metrics


def mean_squared_error(orig, pred, mask):
    error = (orig - pred) ** 2
    error = error * mask
    return error.sum() / mask.sum()


def mean_absolute_error(orig, pred, mask):
    error = torch.abs(orig - pred)
    error = error * mask
    return error.sum() / mask.sum()


def print_metrics_lengthofstay(y_true, predictions, verbose=True):
    predictions = predictions.softmax(dim=-1)
    y_true = np.array(y_true)
    predictions = np.array(predictions)

    auc_scores = metrics.roc_auc_score(y_true, predictions, average=None, multi_class="ovr")
    ave_auc_micro = metrics.roc_auc_score(y_true, predictions, multi_class="ovr",
                                          average="micro")
    ave_auc_macro = metrics.roc_auc_score(y_true, predictions, multi_class="ovr",
                                          average="macro")
    ave_auc_weighted = metrics.roc_auc_score(y_true, predictions, multi_class="ovr",
                                             average="weighted")

    if verbose:
        # logging.info("ROC AUC scores for labels:", auc_scores)
        logging.info("auc_micro = {:.4f}".format(ave_auc_micro))
        logging.info("auc_macro = {:.4f}".format(ave_auc_macro))
        logging.info("auc_weighted = {:.4f}".format(ave_auc_weighted))

    return {"auc_scores": auc_scores,
            "auroc": ave_auc_micro,
            "ave_auc_macro": ave_auc_macro,
            "ave_auc_weighted": ave_auc_weighted}


def print_metrics_multilabel(y_true, predictions, verbose=True):
    y_true = np.array(y_true, dtype=np.int32)
    predictions = np.array(predictions)

    auc_scores = metrics.roc_auc_score(y_true, predictions, average=None)
    ave_auc_micro = metrics.roc_auc_score(y_true, predictions,
                                          average="micro")
    ave_auc_macro = metrics.roc_auc_score(y_true, predictions,
                                          average="macro")
    ave_auc_weighted = metrics.roc_auc_score(y_true, predictions,
                                             average="weighted")

    if verbose:
        # logging.info("ROC AUC scores for labels:", auc_scores)
        logging.info("auc_micro = {:.4f}".format(ave_auc_micro))
        logging.info("auc_macro = {:.4f}".format(ave_auc_macro))
        logging.info("auc_weighted = {:.4f}".format(ave_auc_weighted))

    return {"auc_scores": auc_scores,
            "auroc": ave_auc_micro,
            "ave_auc_macro": ave_auc_macro,
            "ave_auc_weighted": ave_auc_weighted}


def print_metrics_binary(y_true, predictions, verbose=True):
    predictions = np.array(predictions)
    if len(predictions.shape) == 1:
        predictions = np.stack([1 - predictions, predictions]).transpose(
            (1, 0))

    # P0-5 fix: predictions are raw logits from CrossEntropyLoss-trained model.
    # Must convert to proper probabilities before computing AUROC/AUPRC.
    if predictions.ndim == 2 and predictions.shape[1] == 2:
        predictions = np.exp(predictions) / np.exp(predictions).sum(axis=1, keepdims=True)

    # Handle edge case: only one class present in y_true
    unique_labels = np.unique(y_true)
    if len(unique_labels) == 1:
        logging.warning(
            f"Only one class ({unique_labels[0]}) present in y_true. "
            "Returning default metrics to avoid division/matrix errors."
        )
        y_pred_class = np.asarray(predictions.argmax(axis=1))
        acc = float(np.mean(y_pred_class == np.asarray(y_true)))
        return {
            "acc": acc,
            "prec0": 1.0 if unique_labels[0] == 0 else 0.0,
            "prec1": 1.0 if unique_labels[0] == 1 else 0.0,
            "rec0": 1.0 if unique_labels[0] == 0 else 0.0,
            "rec1": 1.0 if unique_labels[0] == 1 else 0.0,
            "auroc": 0.5,
            "auprc": float(unique_labels[0]),
            "minpse": float(unique_labels[0]),
            "f1_score": 1.0 if unique_labels[0] == 1 else 0.0,
        }

    cf = metrics.confusion_matrix(y_true, predictions.argmax(axis=1))
    if verbose:
        # logging.info("confusion matrix:")
        logging.info(cf)
    cf = cf.astype(np.float32)

    acc = (cf[0][0] + cf[1][1]) / np.sum(cf)
    prec0 = cf[0][0] / (cf[0][0] + cf[1][0])
    prec1 = cf[1][1] / (cf[1][1] + cf[0][1])
    rec0 = cf[0][0] / (cf[0][0] + cf[0][1])
    rec1 = cf[1][1] / (cf[1][1] + cf[1][0])
    auroc = metrics.roc_auc_score(y_true, predictions[:, 1])

    (precisions, recalls,
     thresholds) = metrics.precision_recall_curve(y_true, predictions[:, 1])
    auprc = metrics.auc(recalls, precisions)
    minpse = np.max([min(x, y) for (x, y) in zip(precisions, recalls)])
    f1_score = 2 * prec1 * rec1 / (prec1 + rec1)
    if verbose:
        # logging.info("accuracy = {:.4f}".format(acc))
        # logging.info("precision class 0 = {:.4f}".format(prec0))
        # logging.info("precision class 1 = {:.4f}".format(prec1))
        # logging.info("recall class 0 = {:.4f}".format(rec0))
        # logging.info("recall class 1 = {:.4f}".format(rec1))
        logging.info("AUC of ROC = {:.4f}".format(auroc))
        logging.info("AUC of PRC = {:.4f}".format(auprc))
        logging.info("min(+P, Se) = {:.4f}".format(minpse))
        logging.info("f1_score = {:.4f}".format(f1_score))

    return {
        "acc": acc,
        "prec0": prec0,
        "prec1": prec1,
        "rec0": rec0,
        "rec1": rec1,
        "auroc": auroc,
        "auprc": auprc,
        "minpse": minpse,
        "f1_score": f1_score
    }


def bootstrap(y_pred, y_true):
    N = len(y_true)
    N_idx = np.arange(N)
    K = 1000
    auroc = []
    auprc = []
    minpse = []
    acc = []
    f1_score = []
    y_pred = np.array(y_pred)
    y_pred = np.stack([1 - y_pred, y_pred], axis=1)
    y_true = np.array(y_true)
    for _ in range(K):
        boot_idx = np.random.choice(N_idx, N, replace=True)
        boot_true = y_true[boot_idx]
        boot_pred = y_pred[boot_idx, :]
        ret = print_metrics_binary(boot_true, boot_pred, verbose=0)
        auroc.append(ret['auroc'])
        auprc.append(ret['auprc'])
        minpse.append(ret['minpse'])
        acc.append(ret['acc'])
        f1_score.append(ret['f1_score'])
    return auroc, auprc, minpse, acc, f1_score
