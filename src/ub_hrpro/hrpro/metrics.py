"""Temporal detection mAP.

The average precision computation comes from the official ActivityNet code
(https://github.com/activitynet/ActivityNet) with small modifications.
"""

import numpy as np
import pandas as pd

# Name -> tIoU range over which the mAP is averaged.
_AVERAGES = {
    "average_mAP": (0.1, 0.7),
    "average_mAP[0.1:0.5]": (0.1, 0.5),
    "average_mAP[0.3:0.7]": (0.3, 0.7),
}


def evaluate(
    database: dict,
    video_ids: list[str],
    predictions: dict,
    tiou_thresholds: list[float],
) -> dict:
    """mAP per tIoU threshold and its averages over the given videos."""
    ground_truth = pd.DataFrame(
        [
            (video_id, ann["segment"][0], ann["segment"][1], ann["label"])
            for video_id in video_ids
            for ann in database[video_id]["annotations"]
        ],
        columns=["video-id", "t-start", "t-end", "label"],
    )
    detections = pd.DataFrame(
        [
            (video_id, p["segment"][0], p["segment"][1], p["label"], p["score"])
            for video_id, video in predictions.items()
            for p in video
        ],
        columns=["video-id", "t-start", "t-end", "label", "score"],
    )
    thresholds = np.asarray(tiou_thresholds)
    by_label = dict(tuple(detections.groupby("label")))
    ap = np.stack(
        [
            compute_average_precision_detection(
                truth.reset_index(drop=True),
                by_label.get(label, detections.iloc[:0]).reset_index(drop=True),
                thresholds,
            )
            for label, truth in ground_truth.groupby("label")
        ]
    )
    mean_ap = ap.mean(axis=0)

    metrics = {f"mAP@{t:.2f}": float(v) for t, v in zip(thresholds, mean_ap)}
    for name, (low, high) in _AVERAGES.items():
        selected = (thresholds > low - 1e-6) & (thresholds < high + 1e-6)
        if selected.any():
            metrics[name] = float(mean_ap[selected].mean())
    metrics.setdefault("average_mAP", float(mean_ap.mean()))
    return metrics


def format_metrics(metrics: dict) -> str:
    return "\n".join(f"{name:<22}{100 * value:6.2f}" for name, value in metrics.items())


def interpolated_prec_rec(prec, rec):
    """Interpolated AP - VOCdevkit from VOC 2011."""
    mprec = np.hstack([[0], prec, [0]])
    mrec = np.hstack([[0], rec, [1]])
    for i in range(len(mprec) - 1)[::-1]:
        mprec[i] = max(mprec[i], mprec[i + 1])
    idx = np.where(mrec[1::] != mrec[0:-1])[0] + 1
    ap = np.sum((mrec[idx] - mrec[idx - 1]) * mprec[idx])
    return ap


def segment_iou(target_segment, candidate_segments):
    """Temporal IoU between a [start, end] segment and N x [start, end] segments."""
    tt1 = np.maximum(target_segment[0], candidate_segments[:, 0])
    tt2 = np.minimum(target_segment[1], candidate_segments[:, 1])
    intersection = (tt2 - tt1).clip(0)
    union = (
        (candidate_segments[:, 1] - candidate_segments[:, 0])
        + (target_segment[1] - target_segment[0])
        - intersection
    )
    return intersection.astype(float) / union


def compute_average_precision_detection(ground_truth, prediction, tiou_thresholds):
    """Compute average precision (detection task) between ground truth and
    predictions data frames. If multiple predictions occurs for the same
    predicted segment, only the one with highest score is matches as
    true positive. This code is greatly inspired by Pascal VOC devkit.

    Parameters
    ----------
    ground_truth : df
        Data frame containing the ground truth instances.
        Required fields: ['video-id', 't-start', 't-end']
    prediction : df
        Data frame containing the prediction instances.
        Required fields: ['video-id, 't-start', 't-end', 'score']
    tiou_thresholds : 1darray, optional
        Temporal intersection over union threshold.

    Outputs
    -------
    ap : float
        Average precision score.
    """
    ap = np.zeros(len(tiou_thresholds))
    if prediction.empty:
        return ap

    npos = float(len(ground_truth))
    lock_gt = np.ones((len(tiou_thresholds), len(ground_truth))) * -1
    # Sort predictions by decreasing score order.
    sort_idx = prediction["score"].values.argsort()[::-1]
    prediction = prediction.loc[sort_idx].reset_index(drop=True)

    # Initialize true positive and false positive vectors.
    tp = np.zeros((len(tiou_thresholds), len(prediction)))
    fp = np.zeros((len(tiou_thresholds), len(prediction)))

    # Adaptation to query faster
    ground_truth_gbvn = ground_truth.groupby("video-id")

    # Assigning true positive to truly grount truth instances.
    for idx, this_pred in prediction.iterrows():
        try:
            # Check if there is at least one ground truth in the video associated.
            ground_truth_videoid = ground_truth_gbvn.get_group(this_pred["video-id"])
        except Exception:
            fp[:, idx] = 1
            continue

        this_gt = ground_truth_videoid.reset_index()
        tiou_arr = segment_iou(
            this_pred[["t-start", "t-end"]].values, this_gt[["t-start", "t-end"]].values
        )
        # We would like to retrieve the predictions with highest tiou score.
        tiou_sorted_idx = tiou_arr.argsort()[::-1]
        for tidx, tiou_thr in enumerate(tiou_thresholds):
            for jdx in tiou_sorted_idx:
                if tiou_arr[jdx] < tiou_thr:
                    fp[tidx, idx] = 1
                    break
                if lock_gt[tidx, this_gt.loc[jdx]["index"]] >= 0:
                    continue
                # Assign as true positive after the filters above.
                tp[tidx, idx] = 1
                lock_gt[tidx, this_gt.loc[jdx]["index"]] = idx
                break

            if fp[tidx, idx] == 0 and tp[tidx, idx] == 0:
                fp[tidx, idx] = 1

    tp_cumsum = np.cumsum(tp, axis=1).astype(float)
    fp_cumsum = np.cumsum(fp, axis=1).astype(float)
    recall_cumsum = tp_cumsum / npos

    precision_cumsum = tp_cumsum / (tp_cumsum + fp_cumsum)

    for tidx in range(len(tiou_thresholds)):
        ap[tidx] = interpolated_prec_rec(
            precision_cumsum[tidx, :], recall_cumsum[tidx, :]
        )

    return ap
