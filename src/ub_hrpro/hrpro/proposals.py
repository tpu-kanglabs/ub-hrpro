"""Pseudo labels, proposal generation and post processing."""

import random

import numpy as np
import torch
from scipy.interpolate import interp1d

from ..config import SNIPPET_FRAMES, HRProConfig


def norm(data):
    l2 = torch.norm(data, p=2, dim=-1, keepdim=True)
    return torch.div(data, l2)


def select_seed(bkg_score, point_anno):
    point_anno_agnostic = point_anno.max(dim=2)[0]
    bkg_seed = torch.zeros_like(point_anno_agnostic)
    act_seed = point_anno.clone().detach()

    act_thresh = 0.1
    bkg_thresh = 0.95

    for b in range(point_anno.shape[0]):
        act_idx = torch.nonzero(point_anno_agnostic[b]).squeeze(1)
        if len(act_idx) == 0:
            continue
        """ most left """
        if act_idx[0] > 0:
            bkg_score_tmp = bkg_score[b, : act_idx[0]]
            idx_tmp = bkg_seed[b, : act_idx[0]]
            idx_tmp[bkg_score_tmp >= bkg_thresh] = 1

            if idx_tmp.sum() >= 1:
                start_index = idx_tmp.nonzero().squeeze(1)[-1]
                idx_tmp[:start_index] = 1
            else:
                max_index = bkg_score_tmp.argmax(dim=0)
                idx_tmp[: max_index + 1] = 1
            """ pseudo action point selection """
            for j in range(act_idx[0] - 1, -1, -1):
                if bkg_score[b][j] <= act_thresh and bkg_seed[b][j] < 1:
                    act_seed[b, j] = act_seed[b, act_idx[0]]
                else:
                    break

        """ most right """
        if act_idx[-1] < (point_anno.shape[1] - 1):
            bkg_score_tmp = bkg_score[b, act_idx[-1] + 1 :]
            idx_tmp = bkg_seed[b, act_idx[-1] + 1 :]
            idx_tmp[bkg_score_tmp >= bkg_thresh] = 1

            if idx_tmp.sum() >= 1:
                start_index = idx_tmp.nonzero().squeeze(1)[0]
                idx_tmp[start_index:] = 1
            else:
                max_index = bkg_score_tmp.argmax(dim=0)
                idx_tmp[max_index:] = 1
            """ pseudo action point selection """
            for j in range(act_idx[-1] + 1, point_anno.shape[1]):
                if bkg_score[b][j] <= act_thresh and bkg_seed[b][j] < 1:
                    act_seed[b, j] = act_seed[b, act_idx[-1]]
                else:
                    break

        """ between two instances """
        for i in range(len(act_idx) - 1):
            if act_idx[i + 1] - act_idx[i] <= 1:
                continue

            bkg_score_tmp = bkg_score[b, act_idx[i] + 1 : act_idx[i + 1]]
            idx_tmp = bkg_seed[b, act_idx[i] + 1 : act_idx[i + 1]]
            idx_tmp[bkg_score_tmp >= bkg_thresh] = 1

            if idx_tmp.sum() >= 2:
                start_index = idx_tmp.nonzero().squeeze(1)[0]
                end_index = idx_tmp.nonzero().squeeze(1)[-1]
                idx_tmp[start_index + 1 : end_index] = 1
            else:
                max_index = bkg_score_tmp.argmax(dim=0)
                idx_tmp[max_index] = 1
            """ pseudo action point selection """
            for j in range(act_idx[i] + 1, act_idx[i + 1]):
                if bkg_score[b][j] <= act_thresh and bkg_seed[b][j] < 1:
                    act_seed[b, j] = act_seed[b, act_idx[i]]
                else:
                    break
            for j in range(act_idx[i + 1] - 1, act_idx[i], -1):
                if bkg_score[b][j] <= act_thresh and bkg_seed[b][j] < 1:
                    act_seed[b, j] = act_seed[b, act_idx[i + 1]]
                else:
                    break

    return act_seed, bkg_seed


def extract_region_feat(seq, embeded_feature):
    """
    Extract region features.
    Input: seq:[0,1,1,0,...,0,1,1,0] embeded_feature: [T,F]
    Output: feature list:[[T1,F],[T2,F],...]
    """
    seq_diff = seq[1:] - seq[:-1]
    range_idx = torch.nonzero(seq_diff).squeeze(1)
    range_idx = range_idx.cpu().data.numpy().tolist()
    if len(range_idx) == 0:
        return
    if seq_diff[range_idx[0]] != 1:
        range_idx = [-1] + range_idx
    if seq_diff[range_idx[-1]] != -1:
        range_idx = range_idx + [seq_diff.shape[0] - 1]

    feature_lsts = []
    idx = []
    for i in range(len(range_idx) // 2):
        if range_idx[2 * i + 1] - range_idx[2 * i] < 1:
            continue
        feature_lsts.append(
            embeded_feature[range_idx[2 * i] + 1 : range_idx[2 * i + 1] + 1].clone()
        )
        idx.append([range_idx[2 * i] + 1, range_idx[2 * i + 1] + 1])
    return feature_lsts


def upgrade_resolution(arr, scale):
    x = np.arange(0, arr.shape[0])
    f = interp1d(x, arr, kind="linear", axis=0, fill_value="extrapolate")
    scale_x = np.arange(0, arr.shape[0], 1 / scale)
    up_scale = f(scale_x)
    return up_scale


def get_proposal_oic(cfg: HRProConfig, tList, wtcam, vid_score, c_pred, fps):
    t_factor = SNIPPET_FRAMES / (cfg.scale * fps)
    temp = []
    for i in range(len(tList)):
        c_temp = []
        temp_list = np.array(tList[i])[0]
        if temp_list.any():
            grouped_temp_list = grouping(temp_list)
            for j in range(len(grouped_temp_list)):
                inner_score = np.mean(wtcam[grouped_temp_list[j], i, 0])

                len_proposal = len(grouped_temp_list[j])
                outer_s = max(
                    0, int(grouped_temp_list[j][0] - cfg.outer_ratio * len_proposal)
                )
                outer_e = min(
                    int(wtcam.shape[0] - 1),
                    int(grouped_temp_list[j][-1] + cfg.outer_ratio * len_proposal),
                )
                outer_temp_list = list(
                    range(outer_s, int(grouped_temp_list[j][0]))
                ) + list(range(int(grouped_temp_list[j][-1] + 1), outer_e + 1))
                if len(outer_temp_list) == 0:
                    outer_score = 0
                else:
                    outer_score = np.mean(wtcam[outer_temp_list, i, 0])

                c_score = inner_score - outer_score + cfg.gamma * vid_score[c_pred[i]]
                t_start = grouped_temp_list[j][0] * t_factor
                t_end = (grouped_temp_list[j][-1] + 1) * t_factor
                c_temp.append([t_start, t_end, c_pred[i], c_score])
            temp.append(c_temp)
    return temp


def grouping(arr):
    return np.split(arr, np.where(np.diff(arr) != 1)[0] + 1)


def soft_nms(dets, iou_thr=0.7, method="gaussian", sigma=0.3):
    """
    Apply Soft NMS to a set of detection results.
    """
    # expand dets with areas, and the second dimension is
    # x1, x2, label, score, area
    dets = np.array(dets)
    areas = dets[:, 1] - dets[:, 0] + 1
    dets = np.concatenate((dets, areas[:, None]), axis=1)

    retained_box = []
    while dets.size > 0:
        max_idx = np.argmax(dets[:, 3], axis=0)
        dets[[0, max_idx], :] = dets[[max_idx, 0], :]
        retained_box.append(dets[0, :-1].tolist())

        xx1 = np.maximum(dets[0, 0], dets[1:, 0])
        xx2 = np.minimum(dets[0, 1], dets[1:, 1])
        inter = np.maximum(xx2 - xx1 + 1, 0.0)
        iou = inter / (dets[0, -1] + dets[1:, -1] - inter)

        if method == "linear":
            weight = np.ones_like(iou)
            weight[iou > iou_thr] -= iou[iou > iou_thr]
        elif method == "gaussian":
            weight = np.exp(-(iou * iou) / sigma)
        else:  # traditional nms
            weight = np.ones_like(iou)
            weight[iou > iou_thr] = 0

        dets[1:, 3] *= weight
        dets = dets[1:, :]

    return retained_box


def to_predictions(proposal_dict, class_names, nms: bool) -> list[dict]:
    """Flatten per-class proposals, optionally suppressing overlaps with Soft-NMS."""
    proposals = []
    for class_proposals in proposal_dict.values():
        proposals += soft_nms(class_proposals) if nms else class_proposals
    return [
        {
            "label": class_names[int(p[2])],
            "score": float(p[3]),
            "segment": [float(p[0]), float(p[1])],
        }
        for p in proposals
    ]


def merge_refined(proposals, outputs, t_factor) -> dict:
    """Score the input and the refined proposals of stage 2, grouped by class."""
    proposal_dict: dict = {}
    for props, iou in (
        (proposals, outputs["iou_pred_orig"]),
        (outputs["prop_refined"][0].cpu().numpy(), outputs["iou_pred_refined"]),
    ):
        iou = iou[0].cpu().numpy()
        for i in range(props.shape[0]):
            c = int(props[i, 3])
            score = iou[i, 0] + props[i, 2]
            proposal_dict.setdefault(c, []).append(
                [props[i, 0] / t_factor, props[i, 1] / t_factor, c, score]
            )
    return proposal_dict


def match_point(props, points):
    """
    assign each point to the proposal that has the highest confidence
    """
    t_pos = [-1] + [point[0] for point in points] + [1e5]
    RP = {}
    for i, point in enumerate(points):
        t, label = point
        p_match, max_score = None, 0
        # with boundary condition
        if label in props.keys():
            for prop in props[label]:
                inclusive_condition = prop[0] <= t and prop[1] >= t
                boundary_condition = prop[0] > t_pos[i] and prop[1] < t_pos[i + 2]
                score_condition = prop[2] > max_score
                if inclusive_condition and boundary_condition and score_condition:
                    p_match, max_score = prop, prop[2]
        # without boundary condition
        if p_match is None and label in props.keys():
            for prop in props[label]:
                inclusive_condition = prop[0] <= t and prop[1] >= t
                score_condition = prop[2] > max_score
                if inclusive_condition and score_condition:
                    p_match, max_score = prop, prop[2]

        if label not in RP:
            RP[label] = []
        RP[label].append(p_match)

    return RP


def group_by_label(predictions: list[dict]) -> dict:
    grouped: dict = {}
    for p in predictions:
        grouped.setdefault(p["label"], []).append([*p["segment"], p["score"]])
    return grouped


def sample_negatives(bkg_score, point_label, num: int) -> list:
    """Sample proposals from background snippets, as [start, end, score]."""
    _, bkg_seed = select_seed(
        torch.from_numpy(bkg_score).unsqueeze(0), point_label.unsqueeze(0)
    )
    segs = [s for s in grouping(np.where(bkg_seed[0] > 0)[0]) if len(s) > 0]
    negatives: list = []
    # The attempts are bounded: a two-snippet segment can never yield a sample.
    for _ in range(100 * num if segs else 0):
        if len(negatives) >= num:
            break
        seg = segs[random.randint(0, len(segs) - 1)]
        if len(seg) == 1:
            negatives.append([float(seg[0]), float(seg[0] + 1), -1])
            continue
        start = int(random.uniform(seg[0], seg[-1]))
        end = int(random.uniform(start, seg[-1]))
        if start < end:
            score = -(end - start) / (seg[-1] - seg[0])
            negatives.append([float(start), float(end), float(score)])
    return negatives
