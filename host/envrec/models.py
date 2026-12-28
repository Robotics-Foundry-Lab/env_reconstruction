"""Where the models are on this PC. Hugging Face is only asked if one is not here completely.

from_pretrained('owner/name') asks the internet at every start, also for files that a model doesn't
have (chat_template.jinja of SAM 3), and without internet repeats that for minutes. With the folder
instead of the name nothing is asked.
"""

import json
import logging
from pathlib import Path

LOG = logging.getLogger('envrec.models')
SMALL = ['*.json', '*.txt', '*.jinja']      # settings and words
USED = SMALL + ['*.safetensors']            # SAM 3 also has its weights in another format


def complete(folder: Path) -> bool:
    """The weights are downloaded last: if they are all here, so is the rest."""
    index = folder / 'model.safetensors.index.json'
    if index.exists():
        parts = set(json.loads(index.read_text())['weight_map'].values())
    else:
        parts = {'model.safetensors'}
    return (folder / 'config.json').exists() and all((folder / p).exists() for p in parts)


def one_file(model: str, version: str, name: str) -> str:
    """A single file of a model, after downloading it on the first run."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    try:
        return hf_hub_download(model, name, revision=version, local_files_only=True)
    except LocalEntryNotFoundError:
        LOG.info('Downloading %s of %s, only this once', name, model)
        return hf_hub_download(model, name, revision=version)


def local(model: str) -> str:
    """The folder of the model, after downloading it on the first run."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    try:
        folder = snapshot_download(model, allow_patterns=USED, local_files_only=True)
        if complete(Path(folder)):
            return folder
    except LocalEntryNotFoundError:
        pass
    LOG.info('Downloading %s, only this once', model)
    snapshot_download(model, allow_patterns=SMALL)
    return snapshot_download(model, allow_patterns=USED)
