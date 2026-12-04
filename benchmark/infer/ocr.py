"""OCR: the OCR engine on the stored line crops of its cropper; a unit holds lines/<page>.tsv of every page it ran on
(records.py) and its exports (text_outputs.py). A run that differs from another only in a higher
FILTER_CONFIDENT_LINES_THRESHOLD is not run but derived from that one (run_derived)."""
import logging
import os
import sys

import common
import cropper
import records
import text_outputs
from common import chunks, config_text, measured, need_pages, read_pages, start_page
from text_outputs import check_outputs, make_output_folders, page_rows, unit_kinds, write_outputs

logger = logging.getLogger('infer')

STAGE = 'OCR'
COLUMNS = ('page', 'seconds', 'gpu_peak_mb', 'lines', 'width_px', 'chars')  # pages.tsv: input: lines, crop width;
#                                                                             output: chars
OUTPUTS = text_outputs.OUTPUT_KINDS
held = records.held_pages  # the pages whose lines file is there


def run(unit, registry, dataset, out):
    (run_ocr if registry.base(unit.name) == unit.name else run_derived)(unit, registry, dataset, out)


def ocr_parser(registry, run):
    from pero_ocr.document_ocr.page_parser import PageParser
    engine = registry.ocr_engine(run)
    config = engine.config()
    return PageParser(config, device=common.device(), config_path=engine.folder), config


def run_ocr(unit, registry, dataset, out):
    """The OCR engine on the stored line crops of its cropper."""
    engine = registry.ocr_engine(unit.name)
    unit.check_engine(engine.files(), config_text(engine.config()))
    kinds = unit_kinds(unit)
    check_outputs(unit.final, unit.id, kinds)
    pages = unit.missing_pages()
    need_pages(f"LINE_CROPPER/{unit.name.split('@', 1)[1]}", cropper.held, out, pages)
    parser, config = ocr_parser(registry, unit.name)
    env = cropper.crops_env(out, unit.name.split('@', 1)[1])
    # the pages whose full PAGE XML and logits its readers (decoders, derived runs) need, unless it outputs them anyway
    kept = frozenset()
    if not (text_outputs.FULL and {'page_xml', 'logits'} <= kinds):
        kept = registry.kept_pages(unit.name) if unit.name in registry.kept_output() else frozenset()
        kept = kept.union(*(registry.pages(f'OCR/{r}') for r in registry.ocr_runs()
                            if r != unit.name and registry.base(r) == unit.name))  # derived runs
    for chunk in chunks(pages):
        unit.start(chunk)
        make_output_folders(unit.partial, kinds)
        if kept:
            os.makedirs(os.path.join(unit.partial, 'page_xml'), exist_ok=True)
            os.makedirs(os.path.join(unit.partial, 'logits'), exist_ok=True)
        for page, image, layout in read_pages(chunk, prepare=cropper.stored_crops(env)):
            name = page['name']
            start_page(name, parser)
            for line in layout.lines_iterator():
                line.transcription = None
            layout, seconds, gpu = measured(parser.process_page, image, layout)
            read = [line for line in layout.lines_iterator() if line.crop is not None]
            unit.page_done(name, seconds, gpu_peak_mb=gpu, lines=len(read),
                           width_px=sum(line.crop.shape[1] for line in read),
                           chars=sum(len(line.transcription or '') for line in read))
            rows = page_rows(layout)
            if name in kept:  # what write_outputs does not write in full
                full = kinds if text_outputs.FULL else set()
                if 'page_xml' not in full:
                    layout.to_pagexml(os.path.join(unit.partial, 'page_xml', name + '.xml'))
                if 'logits' not in full:
                    records.write_file(os.path.join(unit.partial, 'logits', name + '.logits'),
                                       layout.save_logits_bytes(missing_line_logits_ok=True))
            write_outputs(unit.partial, name, layout, kinds)
            records.write_page(unit.partial, name, rows)
        unit.finish(dict(engine=engine.name, files=engine.files(), config=config_text(config)))
    del parser
    env.close()


def run_derived(unit, registry, dataset, out):
    """An OCR run that differs from its base only in a higher FILTER_CONFIDENT_LINES_THRESHOLD: the base's lines,
    without the lines the filter removes (confidence <= threshold, as PageParser filters). Cheap, so it is
    derived anew on all its pages (those it holds and those it gets) whenever it lacks pages: after pages of the base
    were computed again, delete them here too."""
    base = registry.base(unit.name)
    base_folder = os.path.join(out, 'OCR', base)
    threshold = registry.threshold(unit.name)
    pages = unit.recorded() | set(unit.wanted)
    page_dicts = [p for p in dataset.all_pages if p['name'] in pages]
    need_pages(f'OCR/{base}', held, out, page_dicts)
    from pero_ocr.core.layout import PageLayout
    ocr_folder = ocr_output(base, page_dicts, registry, dataset, out)  # the base's PAGE XML and logits of these pages
    unit.start(page_dicts, replace=True)
    make_output_folders(unit.partial, text_outputs.KINDS)
    for page in page_dicts:
        name = page['name']
        rows = [(line_id, text, conf) for line_id, text, conf in records.read_page(base_folder, name)
                if conf == '' or float(conf) > threshold]  # the full-precision confidences of lines/
        keep = {line_id for line_id, _, _ in rows}  # the base's output without the removed lines, exported anew
        layout = PageLayout(file=os.path.join(ocr_folder, 'page_xml', name + '.xml'))
        for region in layout.regions:
            region.lines = [line for line in region.lines if line.id in keep]
        layout.load_logits(os.path.join(ocr_folder, 'logits', name + '.logits'))
        write_outputs(unit.partial, name, layout, text_outputs.KINDS)
        records.write_page(unit.partial, name, rows)
    engine = registry.ocr_engine(unit.name)
    unit.finish(dict(engine=engine.name, files=engine.files(), config=config_text(engine.config())))  # no pages.tsv


def ocr_output(run, pages, registry, dataset, out):
    """The folder with the stored output (page_xml/, logits/) of an OCR run, for <pages>. Pages whose output is not
    stored (pruned, or no decoder decoded the page when it ran) are run again; their lines must equal the unit's
    recorded lines (same code, same seeds), otherwise the records do not belong together."""
    folder = os.path.join(out, 'OCR', run)
    need_pages(f'OCR/{run}', held, out, pages)
    missing = [p for p in pages if not all(os.path.exists(os.path.join(folder, sub, p['name'] + ext))
                                           for sub, ext in (('page_xml', '.xml'), ('logits', '.logits')))]
    if not missing:
        return folder
    logger.info(f'OCR/{run}: output of {len(missing)} pages is not stored, running the OCR engine again')
    parser, _ = ocr_parser(registry, run)
    env = cropper.crops_env(out, run.split('@', 1)[1])
    for sub in ('page_xml', 'logits'):
        os.makedirs(os.path.join(folder, sub), exist_ok=True)
    for page, image, layout in read_pages(missing, prepare=cropper.stored_crops(env)):
        name = page['name']
        start_page(name, parser)
        for line in layout.lines_iterator():
            line.transcription = None
        layout = parser.process_page(image, layout)
        if page_rows(layout) != records.read_page(folder, name):
            sys.exit(f'OCR/{run}: page {name} run again differs from its recorded lines; the OCR unit was recorded '
                     f'differently (another environment?): delete OCR/{run} and run it again')
        for sub, file, data in (('page_xml', name + '.xml', None),
                                ('logits', name + '.logits', layout.save_logits_bytes(missing_line_logits_ok=True))):
            tmp = os.path.join(folder, sub, f'.{file}.{os.getpid()}')
            if data is None:
                layout.to_pagexml(tmp)
            else:
                with open(tmp, 'wb') as f:
                    f.write(data)
            os.rename(tmp, os.path.join(folder, sub, file))
    del parser
    env.close()
    return folder
