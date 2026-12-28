"""Finds objects in the photos: SAM 3 looks for each word and cuts out everything that fits it.

SAM 3 (Meta, SAM License) comes from Hugging Face on the first run, about 3.4 GB, and stays in
work/.cache. Meta has to approve the account first, see README. It runs on the GPU, and nothing
leaves the PC.
"""

import logging
from types import SimpleNamespace
from typing import Dict, Iterable, List

import numpy as np

from .models import local

LOG = logging.getLogger('envrec.objects')
MODEL = 'facebook/sam3'
# The words only have to find the things, names.py names them
WORDS = [
    'bed', 'pet bed', 'table', 'desk', 'pillow', 'footstool', 'nightstand', 'sofa',
    'chair', 'office chair', 'armchair', 'stool', 'person', 'stuffed toy', 'lamp', 'plant',
    'wardrobe', 'cabinet', 'shoes', 'chest of drawers', 'shelf', 'door', 'refrigerator', 'radiator',
    'window', 'curtain', 'mirror', 'picture', 'rug', 'tv', 'monitor', 'laptop',
    'cardboard box', 'storage box', 'backpack', 'clothes', 'bag', 'trash bin', 'basket', 'suitcase',
    'oven', 'sink', 'toilet', 'bathtub', 'washing machine', 'printer', 'speaker', 'bicycle',
]
AT_ONCE = 4     # words; more need more GPU memory


def clean_words(words: Iterable[str]) -> List[str]:
    return list(dict.fromkeys(w.strip().lower() for w in words if w.strip()))


def box_around(mask: np.ndarray) -> List[int]:
    x, y = np.flatnonzero(mask.any(0)), np.flatnonzero(mask.any(1))
    return [int(x[0]), int(y[0]), int(x[-1]) + 1, int(y[-1]) + 1]


class Finder:
    def __init__(self, words: List[str] = None, min_score: float = 0.4):
        import torch
        from transformers import Sam3Model, Sam3Processor
        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.words = words or WORDS
        self.min_score = min_score
        LOG.info('Loading %s (%s)', MODEL, self.device)
        folder = local(MODEL)
        self.read = Sam3Processor.from_pretrained(folder)
        self.prepare(Sam3Model.from_pretrained(folder),
                     self.read(text=self.words, return_tensors='pt'))

    def prepare(self, model, text):
        """Reads the words once, then drops the part of the model that did: a third of its memory."""
        self.model = model.to(self.device).eval()
        ids, self.used = text['input_ids'].to(self.device), text['attention_mask'].to(self.device)
        with self.torch.inference_mode(), self.torch.autocast(self.device, self.torch.bfloat16):
            self.text = self.model.get_text_features(input_ids=ids, attention_mask=self.used).pooler_output
        self.model.text_encoder = None
        self.torch.cuda.empty_cache()

    def search(self, pixels, size) -> List[Dict]:
        """All finds for all words: {'label', 'score', 'mask' (bool, on the GPU)}."""
        torch, found = self.torch, []
        with torch.inference_mode(), torch.autocast(self.device, torch.bfloat16):
            seen = self.model.get_vision_features(pixel_values=pixels)
        for k in range(0, len(self.words), AT_ONCE):
            words = self.words[k:k + AT_ONCE]
            # the same picture for each word, without copying it
            same = type(seen)(**{
                name: tuple(x.expand(len(words), *x.shape[1:]) for x in seen[name])
                for name in ('fpn_hidden_states', 'fpn_position_encoding')})
            with torch.inference_mode(), torch.autocast(self.device, torch.bfloat16):
                out = self.model(vision_embeds=same, attention_mask=self.used[k:k + AT_ONCE],
                                 text_embeds=SimpleNamespace(pooler_output=self.text[k:k + AT_ONCE]))
            with torch.inference_mode():
                scores = out.pred_logits.float().sigmoid() * out.presence_logits.float().sigmoid()
                for word, score, masks in zip(words, scores, out.pred_masks):
                    for i in torch.nonzero(score > self.min_score)[:, 0].tolist():
                        mask = torch.nn.functional.interpolate(
                            masks[i][None, None].float(), size=size, mode='bilinear')[0, 0] > 0
                        found.append({'label': word, 'score': float(score[i]), 'mask': mask})
        return found

    def __call__(self, image: np.ndarray) -> List[Dict]:
        """RGB image -> [{'label', 'score', 'mask', 'box'}], each thing once under its surest word."""
        pixels = self.read(images=image, return_tensors='pt')['pixel_values'].to(self.device)
        size = image.shape[:2]
        kept: List[Dict] = []
        for d in sorted(self.search(pixels, size), key=lambda d: -d['score']):
            area = int(d['mask'].sum())
            if not 0.0004 * size[0] * size[1] < area < 0.9 * size[0] * size[1]:
                continue                        # specks, and "the whole picture is a bed"
            if any(int((d['mask'] & k['mask']).sum()) > 0.7 * int((d['mask'] | k['mask']).sum())
                   for k in kept):
                continue                        # found already under a surer name
            kept.append(d)
        return [{**d, 'mask': m, 'box': box_around(m)} for d in kept for m in [d['mask'].cpu().numpy()]]
