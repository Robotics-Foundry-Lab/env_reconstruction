"""Finds objects in the photos: Grounding DINO looks for the words, SAM 2 cuts each find out.

Both models (Apache 2.0) come from Hugging Face on the first run, about 1.1 GB, and stay in
work/.cache. They run on the GPU if there is one, and nothing leaves the PC.
"""

import logging
from typing import Dict, Iterable, List

import numpy as np

LOG = logging.getLogger('envrec.objects')
DETECTOR = 'IDEA-Research/grounding-dino-base'
SEGMENTER = 'facebook/sam2.1-hiera-small'
# Asked in groups: with too many words at once the detector mixes them up
WORDS = [
    ['bed', 'table', 'desk', 'chair', 'office chair', 'sofa', 'stool', 'wardrobe'],
    ['cabinet', 'shelf', 'door', 'window', 'curtain', 'mirror', 'radiator', 'picture'],
    ['plant', 'lamp', 'stuffed toy', 'box', 'person', 'backpack', 'clothes', 'trash bin'],
    ['tv', 'monitor', 'laptop', 'refrigerator', 'oven', 'sink', 'toilet', 'washing machine'],
]


def groups(words: Iterable[str]) -> List[List[str]]:
    words = [w.strip().lower() for w in words if w.strip()]
    return [words[i:i + 8] for i in range(0, len(words), 8)]


def box_iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    both = w * h
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def outline(mask: np.ndarray) -> List[int]:
    """Box around a mask."""
    x, y = np.nonzero(mask.any(0))[0], np.nonzero(mask.any(1))[0]
    return [x[0], y[0], x[-1] + 1, y[-1] + 1] if len(x) else [0, 0, 0, 0]


class Finder:
    def __init__(self, words: List[List[str]] = None, min_score: float = 0.3):
        import torch
        from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model,
                                  Sam2Processor)
        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.words = words or WORDS
        self.min_score = min_score
        LOG.info('Loading %s and %s (%s)', DETECTOR, SEGMENTER, self.device)
        self.det_in = AutoProcessor.from_pretrained(DETECTOR)
        self.det = AutoModelForZeroShotObjectDetection.from_pretrained(DETECTOR)
        self.det = self.det.to(self.device).eval()
        self.seg_in = Sam2Processor.from_pretrained(SEGMENTER)
        self.seg = Sam2Model.from_pretrained(SEGMENTER).to(self.device).eval()

    def boxes(self, image: np.ndarray) -> List[Dict]:
        h, w = image.shape[:2]
        found = []
        for words in self.words:
            data = self.det_in(images=image, text='. '.join(words) + '.', return_tensors='pt')
            data = data.to(self.device)
            out = self.det(**data)
            res = self.det_in.post_process_grounded_object_detection(
                out, data.input_ids, threshold=self.min_score, text_threshold=0.25,
                target_sizes=[(h, w)])[0]
            for box, score, text in zip(res['boxes'].tolist(), res['scores'].tolist(),
                                        res['text_labels']):
                # "chair office chair" -> the longest known word in it
                word = max((x for x in words if x in text), key=len, default=None)
                if word is None:
                    continue
                size = (box[2] - box[0]) * (box[3] - box[1]) / (w * h)
                if size < 0.0008 or size > 0.9:     # specks, and "the whole picture is a bed"
                    continue
                found.append({'label': word, 'score': score, 'box': box})
        kept: List[Dict] = []
        for d in sorted(found, key=lambda d: -d['score']):
            if all(box_iou(d['box'], k['box']) < 0.7 for k in kept):
                kept.append(d)
        return kept

    def __call__(self, image: np.ndarray) -> List[Dict]:
        """RGB image -> [{'label', 'score', 'box', 'mask'}]."""
        with self.torch.inference_mode():
            found = self.boxes(image)
            if not found:
                return []
            data = self.seg_in(images=image, input_boxes=[[d['box'] for d in found]],
                               return_tensors='pt').to(self.device)
            out = self.seg(**data, multimask_output=True)
            masks = self.seg_in.post_process_masks(out.pred_masks.cpu(), data['original_sizes'])[0]
            sure = out.iou_scores[0].cpu().numpy()
        kept: List[Dict] = []
        for d, three, score in zip(found, masks.numpy() > 0, sure):
            # Of SAM's three proposals the one that fills the box: asked for the bed, it may also
            # offer only the table that stands in front of it
            fit = [box_iou(d['box'], outline(m)) + 0.5 * s for m, s in zip(three, score)]
            mask = three[int(np.argmax(fit))]
            if box_iou(d['box'], outline(mask)) < 0.5:
                continue
            if any(np.sum(mask & k['mask']) > 0.8 * np.sum(mask | k['mask']) for k in kept):
                continue                        # found already under a surer name
            kept.append({**d, 'mask': mask})
        return kept
