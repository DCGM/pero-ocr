"""The outputs of the text stages: how the OCR and decoder units write a page's outputs, lines/<page>.tsv (records.py)
and the exports pero-ocr makes of the page (PAGE XML, logits, ALTO; of every line and/or of one line in N), which a run
writes (--page-xml, --logits, --alto, --full-output, --sparse-output), checking that a unit's outputs cover its pages,
and pruning them. Both stages end with a page whose lines carry text and export it alike; what they write differs:
each stage module's OUTPUTS (a decoder writes no logits: the logits it decodes are its OCR run's). Not the layout's
PAGE XML: it is the layout unit's whole record (the pages it holds, what consistency compares), always of every line and
never pruned (layout.py)."""
import hashlib
import logging
import os
import shutil
import sys

import records

logger = logging.getLogger('infer')

ALTO = 'alto'
OUTPUT_KINDS = ('page_xml', 'logits', ALTO)  # the exports a unit can write (a stage's: its module's OUTPUTS)
OUTPUT_EXT = {'page_xml': '.xml', 'logits': '.logits', ALTO: '.xml'}
KINDS = set(OUTPUT_KINDS)  # --page-xml, --logits, --alto: the outputs a run writes (default: all)
FULL = True  # --full-output: the outputs of every line, in <kind>/ (the default, unless only --sparse-output is given)
SPARSE = None  # --sparse-output N: the outputs of one line in N, in <kind>.1in<N>/


def in_subset(key, n):
    """One line in n is in the sparse output (--sparse-output n), chosen by a hash of its key "<page>/<line_id>": the
    same lines in every unit and every run with the same n."""
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % n == 0


def page_rows(layout):
    """(line_id, text, confidence) of every line of the engine's output, in its order (records.write_page); the lines
    it did not output (the PAGE_PARSER confidence filter) are not there."""
    return [(line.id, line.transcription or '',
             '' if line.transcription_confidence is None else repr(float(line.transcription_confidence)))
            for line in layout.lines_iterator()]


def output_versions():
    """The versions a run writes: None for every line (--full-output), N for one line in N (--sparse-output N)."""
    return ([None] if FULL else []) + ([SPARSE] if SPARSE else [])


def check_outputs(folder, what, kinds):
    """A run writes its outputs (kinds, in its versions) for every page it computes: refuse to add to a unit that holds
    pages without one of them (recorded without it, or pruned), so that each output a unit has covers all its pages,
    and to a unit whose sparse outputs are of another subset. A sparse output's folder is there even when no line of a
    page is in the subset."""
    held = records.held_pages(folder)
    if not held:
        return
    found = {n for _, n in records.kept_outputs(folder).values() if n is not None}
    if SPARSE and found - {SPARSE}:
        sys.exit(f'{what} keeps the sparse outputs of one line in {sorted(found)[0]}, this run of one line in {SPARSE}; '
                 f'run it with --sparse-output {sorted(found)[0]}, or into another folder')
    for n in output_versions():
        for kind in sorted(kinds):
            sub = os.path.join(folder, records.output_folder(kind, n))
            if n is not None:
                lacking = held if not os.path.isdir(sub) else []
            else:
                lacking = [p for p in held if not os.path.exists(os.path.join(sub, p + OUTPUT_EXT[kind]))]
            if lacking:
                sys.exit(f'{what} holds {len(lacking)} pages without {records.output_folder(kind, n)}/ (recorded '
                         f'without it, or pruned); run it with the outputs it has (--page-xml, --logits, --alto, '
                         f'--full-output, --sparse-output), or into another folder')


def unit_kinds(unit):
    """The exports a run writes of a unit: those asked for (KINDS) that its stage writes (its module's OUTPUTS)."""
    return KINDS & set(unit.mod.OUTPUTS)


def only_lines(xml, ids, line_tag, block_tag, line_id):
    """An exported PAGE XML or ALTO with only the lines ids (and the regions or blocks that hold them)."""
    from lxml import etree
    root = etree.fromstring(xml.encode('utf-8'))
    local = lambda e: etree.QName(e).localname if isinstance(e.tag, str) else ''
    for line in [e for e in root.iter() if local(e) == line_tag and line_id(e) not in ids]:
        line.getparent().remove(line)
    for block in [e for e in root.iter() if local(e) == block_tag]:
        if not any(local(e) == line_tag for e in block.iter()):
            block.getparent().remove(block)
    return etree.tostring(root, pretty_print=True, encoding='utf-8', xml_declaration=True)


def write_outputs(folder, name, layout, kinds):
    """The outputs <kinds> of a page as pero-ocr exports them: PAGE XML, logits (OCR units) and ALTO; of every line
    (--full-output) and/or of the lines in the subset of one line in N (--sparse-output N), cut out of the export
    (ALTO: exported with their neighbours in the region, which decide a word hyphenated across lines; the page and
    block measures are those of that reduced page). The ALTO last: its export computes the confidences of lines that
    have none."""
    order = [line.id for line in layout.lines_iterator() if in_subset(f'{name}/{line.id}', SPARSE)] if SPARSE else []
    ids = set(order)
    if 'page_xml' in kinds:
        if FULL:
            layout.to_pagexml(os.path.join(folder, 'page_xml', name + '.xml'))
        if ids:
            records.write_file(os.path.join(folder, records.output_folder('page_xml', SPARSE), name + '.xml'),
                               only_lines(layout.to_pagexml_string(), ids, 'TextLine', 'TextRegion',
                                          lambda e: e.get('id')))
    if 'logits' in kinds:
        data = layout.save_logits_bytes(missing_line_logits_ok=True)
        if FULL:
            records.write_file(os.path.join(folder, 'logits', name + '.logits'), data)
        if ids:
            records.write_file(os.path.join(folder, records.output_folder('logits', SPARSE), name + '.logits'),
                               records.logits_of_lines(data, order))
    if ALTO not in kinds:
        return
    if FULL:
        layout.to_altoxml(os.path.join(folder, ALTO, name + '.xml'))
    if not ids:
        return
    regions, lines = layout.regions, [(region, region.lines) for region in layout.regions]
    try:
        reduced = []
        for region in regions:
            at = [i for i, line in enumerate(region.lines) if line.id in ids]
            if at:
                near = sorted({j for i in at for j in (i - 1, i, i + 1) if 0 <= j < len(region.lines)})
                region.lines = [region.lines[j] for j in near]
                reduced.append(region)
        layout.regions = reduced
        alto = layout.to_altoxml_string()
    finally:
        layout.regions = regions
        for region, kept in lines:
            region.lines = kept
    records.write_file(os.path.join(folder, records.output_folder(ALTO, SPARSE), name + '.xml'),
                       only_lines(alto, ids, 'TextLine', 'TextBlock', lambda e: (e.get('ID') or '')[len('line_'):]))


def make_output_folders(folder, kinds):
    for n in output_versions():
        for kind in kinds:
            os.makedirs(os.path.join(folder, records.output_folder(kind, n)), exist_ok=True)


def prune_outputs(registry, out, units, kinds, full, sparse):
    """Delete the outputs <kinds> (page_xml, logits, alto) of the OCR and decoder units: the full ones (<kind>/) with
    full, the sparse ones (<kind>.1in<N>/, every N) with sparse. An OCR run's full PAGE XML and logits only once the
    units that read them are done (the decoders of its runs, the runs derived from it); a reader added later runs the
    OCR engine again."""
    for uid in sorted(units):
        stage, name = uid.split('/', 1)
        folder = os.path.join(out, uid)
        if stage not in ('OCR', 'DECODER') or not os.path.isdir(folder):
            continue
        for sub, (kind, n) in records.kept_outputs(folder).items():
            if kind not in kinds:
                continue
            if n is None:
                if not full:
                    continue
                if stage == 'OCR' and sub != ALTO:
                    readers = [f'DECODER/{e.name}@{run}' for e, run in registry.decoder_runs()
                               if registry.base(run) == name]
                    readers += [f'OCR/{r}' for r in registry.ocr_runs() if r != name and registry.base(r) == name]
                    if not all(units[r].done() for r in readers if r in units):
                        continue
            elif not sparse:
                continue
            shutil.rmtree(os.path.join(folder, sub))
            logger.info(f'pruned {sub}/ of {uid}')
