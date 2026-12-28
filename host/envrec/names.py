"""Names the objects: a vision language model looks at the best photos of each one.

The detector in objects.py only compares the picture with its list of words, and takes the closest
one even if none fits. Qwen3-VL (Apache 2.0) sees the outlined object with its surroundings and says
what it is, or that it is only a piece of something. Runs on this PC in 4 bit: about 4 GB of GPU
memory and half a second per object. The first run downloads it (9 GB) into work/.cache.
"""

import logging
import re
from typing import List, Tuple

import cv2
import numpy as np

from .models import local

LOG = logging.getLogger('envrec.names')
MODEL = 'Qwen/Qwen3-VL-4B-Instruct'
QUESTION = (
    'A small robot close to the floor took these pictures in a home. A red line marks one thing: first '
    'in the whole photo, then closer{more}. What is the thing inside the red line?\n'
    'A simple detector guessed: {guess}. It is often wrong. Look at the whole photo first: what kind '
    'of room is it, and what would stand there?\n'
    'Answer with its everyday name only, one to three words, singular, for example: office chair. '
    'Name the thing itself, not what lies on it, stands before or behind it.\n'
    'If the line marks only a piece of a larger thing, answer: part of <larger thing>. '
    'If it marks only bare wall, floor or ceiling, answer: nothing.')


def picture(image: np.ndarray, mask: np.ndarray, side: int = 448, near: bool = True) -> np.ndarray:
    """The thing with its surroundings and a red line around it."""
    h, w = mask.shape
    y, x = np.nonzero(mask)
    x0, x1, y0, y1 = x.min(), x.max() + 1, y.min(), y.max() + 1
    edge = max(60, int(0.35 * max(x1 - x0, y1 - y0)))
    x0, x1, y0, y1 = max(0, x0 - edge), min(w, x1 + edge), max(0, y0 - edge), min(h, y1 + edge)
    if not near:
        x0, x1, y0, y1 = 0, w, 0, h
    scale = side / max(x1 - x0, y1 - y0)
    size = (max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale)))
    out = cv2.resize(image[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA if scale < 1
                     else cv2.INTER_CUBIC)
    big = cv2.resize(mask[y0:y1, x0:x1].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    # small holes and crumbs of the mask would only be distracting lines
    big = cv2.morphologyEx(big, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    lines, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    lines = [c for c in lines if cv2.contourArea(c) > 0.02 * big.sum()]
    return cv2.drawContours(out.copy(), lines, -1, (255, 0, 0), 3)


# Other names for the same, so that finds of one thing come together and scene.py knows the word
SAME = {
    'picture': 'picture frame, photo, photo frame, painting, poster, artwork, wall art, wall picture',
    'window': 'window frame, window sill, windowsill, skylight, roof window',
    'rug': 'carpet, mat, floor mat, area rug', 'curtain': 'drape, curtains',
    'radiator': 'heater, wall radiator', 'bed': 'bed frame, bedframe, mattress, mattress pad',
    'pet bed': 'dog bed, cat bed', 'trash bin': 'trash can, waste bin, wastebasket, garbage can',
    'plant': 'potted plant, houseplant, plant pot, flower pot',
    'stuffed toy': 'stuffed animal, stuffed bear, teddy bear, plush toy, plushie, soft toy',
    'clothes': 'clothing, clothing item, shirt, sweater, jacket, pants, garment, pile of clothes, laundry',
    'shoes': 'shoe, sneaker, slipper', 'person': 'man, woman', 'pillow': 'cushion',
    'cardboard box': 'carton', 'lamp': 'lamp shade, lampshade, desk lamp, floor lamp',
    'chair': 'wooden chair, dining chair', 'tv': 'television',
}
SAME = {other: word for word, others in SAME.items() for other in others.split(', ')}
PIECES = {'part', 'piece', 'leg', 'legs', 'base', 'arm', 'armrest', 'front', 'side', 'edge', 'corner',
          'handle', 'wheel', 'top', 'seat', 'backrest', 'headboard'}
NO_OBJECT = {'', 'nothing', 'none', 'unknown', 'wall', 'floor', 'ceiling', 'shadow', 'baseboard',
             'room', 'door frame', 'wooden floor'}


def clean(answer: str) -> Tuple[str, bool]:
    """'A chair leg.' -> ('chair', True): the name, '' for no object, and if it is only a piece."""
    text = re.sub(r'[^a-z0-9 \-]', ' ', answer.strip().split('\n')[0].lower())
    words = [w for w in text.split() if w not in ('a', 'an', 'the')]
    piece = words[:2] == ['part', 'of']
    words = words[2:] if piece else words
    while len(words) > 1 and words[-1] in PIECES:
        words, piece = words[:-1], True
    if len(words) > 1 and words[-1] == 'door' and words[0] in ('refrigerator', 'wardrobe', 'cabinet'):
        words, piece = words[:-1], True
    name = ' '.join(words[:4])
    name = SAME.get(name, name)
    return ('', False) if name in NO_OBJECT or name in PIECES else (name, piece)


def quick_patches(visual):
    """The first step of the image part cuts the picture into patches with a Conv3d, which takes
    seconds per picture in torch 2.9. The patches don't overlap: a matrix product does the same."""
    from torch.nn.functional import linear
    conv = visual.patch_embed.proj
    conv.forward = lambda x: linear(x.flatten(1), conv.weight.flatten(1), conv.bias)


class Namer:
    def __init__(self):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        self.torch = torch
        LOG.info('Loading %s', MODEL)
        folder = local(MODEL)
        self.read = AutoProcessor.from_pretrained(folder)
        self.model = AutoModelForImageTextToText.from_pretrained(
            folder, dtype=torch.bfloat16, device_map={'': 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=['visual', 'lm_head'])).eval()
        quick_patches(self.model.model.visual)

    def __call__(self, views: List[Tuple[np.ndarray, np.ndarray]],
                 guess: List[str]) -> Tuple[str, bool, float]:
        """[(RGB image, mask)] of one thing, the best first, and the detector's words
        -> name ('' for no object), only a piece of that?, how sure 0..1."""
        from PIL import Image
        content = [{'type': 'image', 'image': Image.fromarray(x)} for x in
                   [picture(*views[0], side=640, near=False)] + [picture(*v) for v in views]]
        question = QUESTION.format(guess=' or '.join(guess),
                                   more=', then from elsewhere' if len(views) > 1 else '')
        data = self.read.apply_chat_template(
            [{'role': 'user', 'content': content + [{'type': 'text', 'text': question}]}],
            add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors='pt').to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**data, max_new_tokens=16, do_sample=False, output_scores=True,
                                      return_dict_in_generate=True, temperature=None, top_p=None,
                                      top_k=None, pad_token_id=self.read.tokenizer.eos_token_id)
        words = out.sequences[0][data['input_ids'].shape[1]:]
        sure = 1.0
        for word, scores in zip(words, out.scores):
            sure *= float(scores[0].float().softmax(-1)[word])
        return (*clean(self.read.decode(words, skip_special_tokens=True)), sure)
