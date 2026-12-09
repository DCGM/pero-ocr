import json
import logging
import pickle
import sys
import time
import zipfile
from functools import partial

import torch
from torch.nn import functional as F

from brnolm.language_models import language_model

from pero_ocr.utils.paths import model_path
from pero_ocr.utils.paths import compose_path
from .decoders import GreedyDecoder, CTCPrefixLogRawNumpyDecoder, BLANK_SYMBOL
from .lm_wrapper import LMWrapper

ZERO_LOGITS = -80.0

logger = logging.getLogger(__name__)


def get_ocr_charset(fn):
    with open(fn) as f:
        chars = json.load(f)['characters']

    return chars


def torchscript_import(path, device):
    """A language model in brnolm's torchscript format (a zip of ``decoder.zip``, ``model.zip`` and
    ``vocabulary.pickle``), loaded straight onto ``device``, whatever device its weights were saved on.

    brnolm's own ``torchscript_import`` loads the parts without ``map_location``: a model saved on a GPU lands on that
    GPU (taking memory there, failing without CUDA) and has to be copied from GPU to GPU afterwards, which gives
    wrong weights without an error on a machine whose peer-to-peer copies are broken (#96)."""
    try:
        with zipfile.ZipFile(path) as zip_f:
            with zip_f.open('decoder.zip') as decoder_f:
                decoder = torch.jit.load(decoder_f, map_location=device)
            with zip_f.open('model.zip') as model_f:
                model = torch.jit.load(model_f, map_location=device)
            with zip_f.open('vocabulary.pickle') as vocab_f:
                vocab = pickle.load(vocab_f)
    except zipfile.BadZipFile as e:
        raise language_model.UnreadableModelError(e)

    return language_model.LanguageModel(model, decoder, vocab)


def construct_lm(path, config_path='', *, device):
    """The language model ``path`` in the version for ``device`` (pero_ocr.utils.paths.model_path: ``path`` on a GPU,
    ``path.cpu`` on the CPU), loaded onto ``device``, as every model is: never copied from one GPU to another."""
    path = model_path(compose_path(path, config_path), device, model=f'language model {path}')
    try:
        lm = torchscript_import(path, device)
    except Exception as e:
        logger.warning('WARNING: Failed to load model as TorchScript file, original error:\n')
        logger.warning(f'{e}\n')
        logger.warning('WARNING: Attempting to load as a plain torch-pickled model...\n')
        lm = torch.load(path, map_location=device)

    lm._unused_prefix_len = 2

    return lm


def lm_factory(config, device, config_path=''):
    lm_key = 'LM'
    if lm_key not in config:
        return None

    return construct_lm(config[lm_key], config_path=config_path, device=device)


def decoder_factory(config, characters, device, allow_no_decoder=True, config_path=''):
    return decoder_builder(config, device, config_path)(characters)


def decoder_builder(config, device, config_path=''):
    """Build decoders for different OCR alphabets with one shared language model."""
    decoder_type = config['TYPE']

    if decoder_type == 'FAST-LOG-RAW':
        k = config.getint('BEAM_SIZE')

        lm_scale = config.getfloat('LM_SCALE')
        if lm_scale is None:
            raise ValueError("Missing LM_SCALE key in the config")

        insertion_bonus = config.getfloat('INSERTION_BONUS', fallback=0.0)
        lm = lm_factory(config, device, config_path=config_path)
        return partial(_beam_decoder, k=k, lm=lm, device=device, lm_scale=lm_scale,
                       insertion_bonus=insertion_bonus)
    elif decoder_type == 'GREEDY':
        return _greedy_decoder
    else:
        raise ValueError("Unknown decoder type: '{}'".format(decoder_type))


def _beam_decoder(characters, *, k, lm, device, lm_scale, insertion_bonus):
    wrapper = LMWrapper(lm, characters, device) if lm is not None else None
    full_characters = [*characters, BLANK_SYMBOL]
    sys.stderr.write(f"Constructing CTCPrefixLogRawNumpyDecoder({full_characters}, {k}, "
                     f"insertion_bonus={insertion_bonus}, {wrapper})\n")
    return CTCPrefixLogRawNumpyDecoder(full_characters, k, wrapper, lm_scale, insertion_bonus=insertion_bonus)


def _greedy_decoder(characters):
    full_characters = [*characters, BLANK_SYMBOL]
    sys.stderr.write(f"Constructing GreedyDecoder({full_characters})\n")
    return GreedyDecoder(full_characters)


def prepare_dense_logits(logits):
    dense_logits = torch.from_numpy(logits.toarray()).float()
    dense_logits[dense_logits == 0] = ZERO_LOGITS
    dense_logits = F.log_softmax(dense_logits, dim=-1).data

    return dense_logits.numpy()


def decode_paragraph(logits, decoder, time_logger):
    paragraph_transcripts = {}
    for label in logits:
        line_logits_sparse = logits[label]
        line_logits = prepare_dense_logits(line_logits_sparse)

        time_logger.log_line_start()
        paragraph_transcripts[label] = decoder(line_logits).best_hyp()
        time_logger.log_line_end(len(line_logits))

    return paragraph_transcripts


def decode_page(page_logits, decoder, time_logging=False):
    time_logger = TimeLogger(loud=time_logging)

    page_transcripts = []
    for paragraph_logits in page_logits:
        page_transcripts.append(decode_paragraph(paragraph_logits, decoder, time_logger))

    time_logger.print_final_stats()
    return page_transcripts


class TimeLogger:
    def __init__(self, loud=True):
        self._loud = loud
        self._total_nb_frames = 0
        self._nb_lines = 0
        self._total_decoding_time = 0.0

        self._creation_time = time.time()

    def log_line_start(self):
        self._line_start = time.time()

    def log_line_end(self, nb_frames):
        line_duration = time.time() - self._line_start
        self._total_decoding_time += line_duration
        self._total_nb_frames += nb_frames
        self._nb_lines += 1
        if self._loud:
            print("decoding took {:.3f}. Line length {:3d} frames -> {:5.2f} ms per frame".format(
                line_duration, nb_frames, 1000.0 * line_duration / nb_frames
            ))

    def print_final_stats(self):
        t_1 = time.time()
        duration = t_1 - self._creation_time
        if self._loud:
            print("{:.3f}s ({:.3f}s decoding) \t= {:.3f}s per line \t={:.2f}ms per frame".format(
                duration, self._total_decoding_time,
                duration / self._nb_lines, 1000.0*duration / self._total_nb_frames
            ))
