"""DECODER: the decoder (a language model) on the stored output of an OCR run, PAGE XML and logits, as a production
worker stores them for the LM stage; a unit holds lines/<page>.tsv of every page it ran on (records.py) and its exports
(text_outputs.py), without logits: the logits it decodes are its OCR run's."""
import logging
import os

import common
import ocr
import records
import text_outputs
from common import chunks, config_text, measured, need_pages, start_page
from text_outputs import check_outputs, make_output_folders, page_rows, unit_kinds, write_outputs

logger = logging.getLogger('infer')

STAGE = 'DECODER'
COLUMNS = ('page', 'seconds', 'gpu_peak_mb', 'lines', 'frames', 'chars')  # pages.tsv: input: lines decoded, their
#                                                                             frames; output: chars
OUTPUTS = tuple(k for k in text_outputs.OUTPUT_KINDS if k != 'logits')
held = records.held_pages  # the pages whose lines file is there


def run(unit, registry, dataset, out):
    """The decoder on the stored output of the OCR run (PAGE XML and logits, as a production worker stores them
    for the LM stage); for a run derived by a higher threshold, without the lines that threshold removes."""
    from pero_ocr.core.layout import PageLayout
    from pero_ocr.document_ocr.page_parser import PageParser
    lm, run = unit.name.split('@', 1)
    engine = registry.engines['DECODER'][lm]
    ocr_unit = os.path.join(out, 'OCR', run)
    config = engine.config()
    unit.check_engine(engine.files(), config_text(config))
    kinds = unit_kinds(unit)
    check_outputs(unit.final, unit.id, kinds)
    charset = decoder_charset(registry.engines['OCR'][run.split('@', 1)[0]])  # the OCR engine's json
    pages = unit.missing_pages()
    need_pages(f'OCR/{run}', ocr.held, out, pages)
    base = registry.base(run)
    ocr_folder = ocr.ocr_output(base, pages, registry, dataset, out)
    run_config = engine.config()
    if not run_config.has_section('OCR'):
        run_config.add_section('OCR')
    run_config['OCR']['OCR_JSON'] = charset
    decoder = PageParser(run_config, device=common.device(), config_path=engine.folder)
    for chunk in chunks(pages):
        unit.start(chunk)
        make_output_folders(unit.partial, kinds)
        for page in chunk:
            name = page['name']
            start_page(name, decoder)
            layout = PageLayout(file=os.path.join(ocr_folder, 'page_xml', name + '.xml'))
            if base != run:  # the lines the run's higher threshold removes
                output = {line_id for line_id, _, _ in records.read_page(ocr_unit, name)}
                for region in layout.regions:
                    region.lines = [line for line in region.lines if line.id in output]
            layout.load_logits(os.path.join(ocr_folder, 'logits', name + '.logits'))
            to_decode = lines_to_decode(decoder.decoder, layout)
            decoded = decoder.decoder.lines_decoded
            layout, seconds, gpu = measured(decoder.process_page, None, layout)
            n = decoder.decoder.lines_decoded - decoded
            if n != len(to_decode):
                logger.warning(f'{unit.id}: page {name}: {n} lines decoded, {len(to_decode)} expected')
            unit.page_done(name, seconds, gpu_peak_mb=gpu, lines=n,
                           chars=sum(len(line.transcription or '') for line in layout.lines_iterator()
                                     if line.id in to_decode), frames=sum(to_decode.values()))
            rows = page_rows(layout)
            write_outputs(unit.partial, name, layout, kinds)
            records.write_page(unit.partial, name, rows)
        unit.finish(dict(engine=lm, files=engine.files(), config=config_text(config)))


def lines_to_decode(page_decoder, layout):
    """{line id: logit frames} of the lines a PageDecoder will decode: its categories, with logits, and not confident
    enough to keep the OCR text (pero-ocr's own test, line_confident_enough, with its threshold); the frames are those
    it decodes (prepare_dense_logits: every frame, the padding included)."""
    from pero_ocr.document_ocr.page_parser import line_confident_enough, prepare_dense_logits
    threshold = page_decoder.line_confidence_threshold
    out = {}
    for line in layout.lines_iterator(page_decoder.categories):
        if line.logits is None:
            continue
        logits = prepare_dense_logits(line)
        if threshold is None or not line_confident_enough(logits, threshold):
            out[line.id] = logits.shape[0]
    return out


def decoder_charset(ocr_engine):
    """The characters a decoder reads the logits of an OCR engine with: the OCR engine's own (its [OCR] OCR_JSON), as
    for a decoder in the same config as the OCR. The decoder's own [OCR] OCR_JSON is not used: a decoder can decode
    OCR engines with different char sets, and its config keeps its own section for the record."""
    return os.path.abspath(os.path.join(ocr_engine.folder, ocr_engine.config()['OCR']['OCR_JSON']))
