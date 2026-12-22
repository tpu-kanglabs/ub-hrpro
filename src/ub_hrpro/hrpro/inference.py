"""Inference with the stage 1 and stage 2 models."""

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..config import HRProConfig
from . import proposals as P
from .dataset import ProposalDataset, SnippetFeatures


@torch.no_grad()
def predict_snippets(
    model,
    cfg: HRProConfig,
    dataset: SnippetFeatures,
    device: torch.device,
    *,
    nms: bool,
):
    """Return predictions, background scores and video classification accuracy."""
    model.eval()
    class_names = dataset.annotations.class_names
    num_class = len(class_names)
    predictions, bkg_scores = {}, {}
    num_correct = 0
    loader = DataLoader(dataset, batch_size=1, num_workers=cfg.num_workers)
    for sample in tqdm(loader, desc="Stage 1 inference", leave=False):
        data = sample["data"]
        video_id = sample["vid_name"][0]
        fps = sample["fps"][0].item()
        outputs = model(data.to(device))
        score_np = outputs["vid_score"][0].cpu().numpy()
        cas_fuse = outputs["cas_fuse"][0].cpu()
        num_segments = data.shape[1]

        pred_np = (score_np >= cfg.class_thresh).astype(np.float32)
        if pred_np.sum() == 0:
            pred_np[np.argmax(score_np)] = 1
        num_correct += int(np.sum(sample["vid_label"][0].numpy() == pred_np)) == (
            num_class
        )

        pred = np.where(score_np >= cfg.class_thresh)[0]
        if len(pred) == 0:
            pred = np.array([np.argmax(score_np)])
        # class-specific score
        cas_pred = cas_fuse[:, :-1].numpy()[:, pred]
        cas_pred = P.upgrade_resolution(
            cas_pred.reshape((num_segments, -1, 1)), cfg.scale
        )
        # class-agnostic score
        agnostic = 1 - cas_fuse[:, -1].unsqueeze(1)
        agnostic = agnostic.expand((-1, num_class)).numpy()[:, pred]
        agnostic = P.upgrade_resolution(
            agnostic.reshape((num_segments, -1, 1)), cfg.scale
        )
        bkg_scores[video_id] = cas_fuse[:, -1].numpy()

        proposal_dict: dict = {}
        for scores, thresholds in (
            (cas_pred, cfg.act_thresh_cas),
            (agnostic, cfg.act_thresh_agnostic),
        ):
            for threshold in thresholds:
                seg_list = [
                    np.where((scores[:, c, 0] >= threshold) & (scores[:, c, 0] > 0))
                    for c in range(len(pred))
                ]
                # Proposals from the class-specific scores are scored on the
                # thresholded map, class-agnostic ones on the full map.
                cas_temp = cas_pred.copy()
                if scores is cas_pred:
                    cas_temp[cas_temp < threshold] = 0
                for found in P.get_proposal_oic(
                    cfg, seg_list, cas_temp, score_np, pred, fps
                ):
                    proposal_dict.setdefault(found[0][2], []).extend(found)

        predictions[video_id] = P.to_predictions(proposal_dict, class_names, nms)

    return predictions, bkg_scores, num_correct / len(dataset)


@torch.no_grad()
def predict_instances(model, dataset: ProposalDataset, device: torch.device) -> dict:
    """Refine and rescore the stage 1 proposals of every video."""
    model.eval()
    class_names = dataset.snippets.annotations.class_names
    predictions = {}
    loader = DataLoader(dataset, batch_size=1, collate_fn=dataset.collate_fn)
    for sample in tqdm(loader, desc="Stage 2 inference", leave=False):
        features = [torch.from_numpy(f).to(device) for f in sample["data"]]
        inputs = [torch.from_numpy(p).float().to(device) for p in sample["proposals"]]
        outputs = model(features, inputs, is_training=False)
        proposal_dict = P.merge_refined(
            sample["proposals"][0], outputs, sample["t_factor"][0]
        )
        predictions[sample["vid_name"][0]] = P.to_predictions(
            proposal_dict, class_names, nms=True
        )
    return predictions
