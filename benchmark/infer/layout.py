"""LAYOUT_PARSER: the layout engine on every page image; a unit holds page_xml/<page>.xml of every page it ran on."""
import os
import sys

import common
from common import _parser_objects, chunks, config_text, measured, read_pages, start_page

STAGE = 'LAYOUT_PARSER'
COLUMNS = ('page', 'seconds', 'gpu_peak_mb', 'image_px', 'pass1_px', 'pass2_px')  # pages.tsv: ParseNet passes


def held(folder):
    """The pages a unit holds: those whose page_xml/<page>.xml is there."""
    xml = os.path.join(folder, 'page_xml')
    return {f[:-4] for f in os.listdir(xml) if f.endswith('.xml') and not f.startswith('.')} if os.path.isdir(
        xml) else set()


class _NetInputs:
    """Stands in for a TorchParseNet's network: calls it and records the pixels of every input it gets."""

    def __init__(self, net, passes):
        self.net, self.passes = net, passes

    def __call__(self, x, *args, **kwargs):
        self.passes.append(int(x.shape[-2]) * int(x.shape[-1]))
        return self.net(x, *args, **kwargs)


def watch_parsenet_inputs(parser, config, unit_id):
    """The list the pixels of every ParseNet pass of a page go to (the canvas the network gets: the image resized by
    the downsample and padded to a multiple of 64), or None when the engine has no ParseNet. LAYOUT_CNN runs the
    network once at its starting downsample and a second time when the lines it found need another one; the first
    pass's output is then only measured. The measurement relies on TorchParseNet calling its network as .net once
    per pass: when a LAYOUT_CNN engine has no such network, the run stops instead of leaving the columns empty."""
    from pero_ocr.layout_engines.torch_parsenet import TorchParseNet
    passes, watched = [], 0
    for obj in _parser_objects(parser):
        if isinstance(obj, TorchParseNet) and obj.net is not None:
            obj.net = _NetInputs(obj.net, passes)
            watched += 1
    if not watched and any(config[s].get('METHOD') == 'LAYOUT_CNN' for s in config.sections()):
        sys.exit(f'{unit_id}: a LAYOUT_CNN engine without a TorchParseNet network (.net) to measure its passes '
                 f'(watch_parsenet_inputs: has pero-ocr changed?)')
    return passes if watched else None


def run(unit, registry, dataset, out):
    from pero_ocr.core.layout import PageLayout
    from pero_ocr.document_ocr.page_parser import PageParser
    engine = registry.engines['LAYOUT_PARSER'][unit.name]
    config = engine.config()
    unit.check_engine(engine.files(), config_text(config))
    parser = PageParser(config, device=common.device(), config_path=engine.folder)
    passes = watch_parsenet_inputs(parser, config, unit.id)
    for pages in chunks(unit.missing_pages()):
        unit.start(pages)
        os.makedirs(os.path.join(unit.partial, 'page_xml'))
        for page, image, _ in read_pages(pages, with_layout=False):
            start_page(page['name'], parser)
            if passes is not None:
                passes.clear()
            layout = PageLayout(id=page['name'], page_size=(image.shape[0], image.shape[1]))
            layout, seconds, gpu = measured(parser.process_page, image, layout)
            layout.to_pagexml(os.path.join(unit.partial, 'page_xml', page['name'] + '.xml'))
            if passes is not None and not 1 <= len(passes) <= 2:
                sys.exit(f'{unit.id}: page {page["name"]}: {len(passes)} ParseNet passes recorded; pages.tsv has '
                         f'columns for 1 or 2 (COLUMNS, watch_parsenet_inputs: has pero-ocr changed?)')
            pass_px = (passes or []) + [''] * (2 - len(passes or []))
            unit.page_done(page['name'], seconds, gpu_peak_mb=gpu, image_px=image.shape[0] * image.shape[1],
                           pass1_px=pass_px[0], pass2_px=pass_px[1])
        unit.finish(dict(engine=unit.name, files=engine.files(), config=config_text(config)))
    del parser
