#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import os
import configparser
import argparse
import cv2
import logging
import logging.handlers
import json
import traceback
import sys
import time
from contextlib import contextmanager, ExitStack
from multiprocessing import Pool
from pathlib import Path
from tempfile import TemporaryDirectory

from pero_ocr.utils import jit  # noqa: F401 -- it checks for numba when imported
from pero_ocr.core.layout import PageLayout
from pero_ocr.utils.device import DeviceChoice, claim_gpus, devices_option, resolve_device
from pero_ocr.document_ocr.page_parser import PageParser


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', required=True, help='Path to input config file.')
    parser.add_argument('-s', '--skip-processed', action='store_true', required=False,
                        help='Skip pages with all requested outputs complete. Retry pages with missing outputs.')
    parser.add_argument('-i', '--input-image-path', help='')
    parser.add_argument('-x', '--input-xml-path', help='')
    parser.add_argument('--input-logit-path', help='')
    parser.add_argument('--output-xml-path', help='')
    parser.add_argument('--output-render-path', help='')
    parser.add_argument('--output-render-order', action='store_true',
                        help='Render region order numbers. If omitted, use OUTPUT_RENDER_ORDER from the config.')
    parser.add_argument('--output-render-category', action='store_true',
                        help='Render category tags for non-text regions. If omitted, use OUTPUT_RENDER_CATEGORY '
                             'from the config.')
    parser.add_argument('--output-line-path', help='Export available line crops as JPEGs, or to an LMDB if the path '
                                                 'contains "lmdb".')
    parser.add_argument('--output-logit-path', help='')
    parser.add_argument('--output-alto-path', help='')
    parser.add_argument('--output-transcriptions-file-path', help='')
    parser.add_argument('--skipp-missing-xml', action='store_true', help='Skipp images which have missing xml.')

    parser.add_argument('--word-splitters', default=None, type=str, help='Word splitters for ALTO XML export.')

    parser.add_argument('--device', type=devices_option, default='auto', metavar='{auto,cpu,cuda,cuda:N}',
                        help='auto (default: the first visible GPU, otherwise the CPU), cpu, cuda (the first visible '
                             'GPU) or cuda:N (GPU N); GPUs as CUDA_VISIBLE_DEVICES shows them (pero_ocr/utils/device.py)')
    parser.add_argument('--claim-gpu', action='store_true',
                        help='claim a GPU that no process uses (safe-gpu: pip install "pero-ocr[safe-gpu]") and run '
                             'on it; not together with --device')

    parser.add_argument('--process-count', type=int, default=1, help='Number of parallel processes (this works mostly only for line cropping and it probably fails and crashes for most other uses cases).')
    args = parser.parse_args()
    if len(args.device) > 1:
        parser.error('--device: parse_folder.py runs on one device')
    if args.claim_gpu and args.device[0].choice is not DeviceChoice.AUTO:
        parser.error('--claim-gpu or --device, not both')
    return args


def setup_logging(config):
    level = config.get('LOGGING_LEVEL', fallback='WARNING')
    level = logging.getLevelName(level)

    logging.basicConfig(format='[%(levelname)s] %(asctime)s - %(name)s - %(message)s', level=level)

    logger = logging.getLogger('pero_ocr')
    logger.setLevel(level)


def get_value_or_none(config, section, key, getboolean: bool = False):
    if config.has_option(section, key):
        if getboolean:
            value = config.getboolean(section, key)
        else:
            value = config[section][key]
    else:
        value = None
    return value


def create_dir_if_not_exists(path):
    if not os.path.exists(path):
        os.makedirs(path)


def page_state_dir(output):
    path = Path(os.path.abspath(output))
    return path.parent / f'.{path.name}.parse-folder'


@contextmanager
def atomic_output(path):
    path = Path(path)
    with TemporaryDirectory(dir=path.parent, prefix='.parse-folder-') as temporary:
        temporary_path = Path(temporary) / path.name
        yield str(temporary_path)
        temporary_path.replace(path)


def write_page_state(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as filename:
        Path(filename).write_text(contents, encoding='utf-8')


def file_exists(path):
    return path.is_file() and path.stat().st_size > 0


def completed_pages(page_ids, page_outputs, line_output, transcription_output):
    line_dir = Path(line_output) if line_output is not None else None
    uses_lmdb = line_dir is not None and 'lmdb' in line_output
    crop_state = page_state_dir(line_output) if line_dir is not None else None
    text_state = page_state_dir(transcription_output) if transcription_output is not None else None
    if not (page_outputs or crop_state or text_state):
        return set()

    with ExitStack() as stack:
        if uses_lmdb and (line_dir / 'data.mdb').is_file():
            import lmdb
            database = stack.enter_context(lmdb.open(line_output, readonly=True))
            transaction = stack.enter_context(database.begin())
        else:
            transaction = None

        complete = set()
        for page_id in page_ids:
            if not all(file_exists(path / (page_id + suffix)) for path, suffix in page_outputs):
                continue
            if text_state is not None and not (text_state / f'{page_id}.txt').is_file():
                continue
            if crop_state is not None:
                try:
                    keys = json.loads((crop_state / f'{page_id}.json').read_text(encoding='utf-8'))
                except (FileNotFoundError, ValueError):
                    continue
                if not isinstance(keys, list) or not all(isinstance(key, str) for key in keys):
                    continue
                if uses_lmdb:
                    if transaction is None or any(transaction.get(key.encode()) is None for key in keys):
                        continue
                elif not all(file_exists(line_dir / key) for key in keys):
                    continue
            complete.add(page_id)
        return complete


def write_jpeg(filename, image, quality):
    if not cv2.imwrite(filename, image, [int(cv2.IMWRITE_JPEG_QUALITY), quality]):
        raise OSError(f'Unable to write JPEG "{filename}"')


def write_line_crops(path, crops):
    if 'lmdb' in path:
        import lmdb

        records = {}
        for key, crop in crops.items():
            ok, image = cv2.imencode('.jpg', crop.astype(np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if not ok:
                raise OSError(f'Unable to encode JPEG "{key}"')
            records[key.encode()] = image.tobytes()
        with lmdb.open(path, map_size=100000000000) as database, database.begin(write=True) as transaction:
            for key, image in records.items():
                transaction.put(key, image)
    else:
        for key, crop in crops.items():
            write_jpeg(os.path.join(path, key), crop.astype(np.uint8), quality=98)


class Computator:
    def __init__(self, page_parser, input_image_path, input_xml_path, input_logit_path, output_render_path,
                 output_render_category, output_logit_path, output_alto_path, output_xml_path, output_line_path, output_render_order,
                 word_splitters=None, transcription_output=None):
        self.page_parser = page_parser
        self.input_image_path = input_image_path
        self.input_xml_path = input_xml_path
        self.input_logit_path = input_logit_path
        self.output_render_path = output_render_path
        self.output_render_category = output_render_category
        self.output_logit_path = output_logit_path
        self.output_alto_path = output_alto_path
        self.output_xml_path = output_xml_path
        self.output_line_path = output_line_path
        self.output_render_order = output_render_order
        self.word_splitters = word_splitters
        self.crop_state = page_state_dir(output_line_path) if output_line_path is not None else None
        self.text_state = page_state_dir(transcription_output) if transcription_output is not None else None

    def __call__(self, image_file_name, file_id, index, ids_count):
        print(f"Processing {file_id}")
        t1 = time.time()
        crop_state = self.crop_state / f'{file_id}.json' if self.crop_state is not None else None
        text_state = self.text_state / f'{file_id}.txt' if self.text_state is not None else None
        try:
            for state in (crop_state, text_state):
                if state is not None:
                    state.unlink(missing_ok=True)
            if self.input_image_path is not None:
                image = cv2.imread(os.path.join(self.input_image_path, image_file_name), 1)
                if image is None:
                    raise Exception(f'Unable to read image "{os.path.join(self.input_image_path, image_file_name)}"')
            else:
                image = None

            if self.input_xml_path:
                page_layout = PageLayout(file=os.path.join(self.input_xml_path, file_id + '.xml'))
            else:
                page_layout = PageLayout(id=file_id, page_size=(image.shape[0], image.shape[1]))

            if self.input_logit_path is not None:
                page_layout.load_logits(os.path.join(self.input_logit_path, file_id + '.logits'))

            page_layout = self.page_parser.process_page(image, page_layout)

            if self.output_xml_path is not None:
                with atomic_output(Path(self.output_xml_path) / f'{file_id}.xml') as filename:
                    page_layout.to_pagexml(filename)

            if self.output_render_path is not None:
                page_layout.render_to_image(
                    image,
                    render_category=self.output_render_category,
                    render_order=self.output_render_order
                )
                with atomic_output(Path(self.output_render_path) / f'{file_id}.jpg') as filename:
                    write_jpeg(filename, image, quality=70)

            if self.output_logit_path is not None:
                with atomic_output(Path(self.output_logit_path) / f'{file_id}.logits') as filename:
                    page_layout.save_logits(filename)

            if self.output_alto_path is not None:
                with atomic_output(Path(self.output_alto_path) / f'{file_id}.xml') as filename:
                    page_layout.to_altoxml(filename, word_splitters=self.word_splitters)

            if crop_state is not None or text_state is not None:
                lines = sorted(page_layout.lines_iterator(), key=lambda line: line.id)
            if crop_state is not None:
                crops = {f'{file_id}-{line.id}.jpg': line.crop for line in lines if line.crop is not None}
                write_line_crops(self.output_line_path, crops)
                write_page_state(crop_state, json.dumps(list(crops)))
            if text_state is not None:
                annotations = [f'{file_id}-{line.id}.jpg {line.transcription}' for line in lines if line.transcription]
                write_page_state(text_state, '\n'.join(annotations) + '\n')

        except Exception as e:
            print(f'ERROR: Failed to process file {file_id}.', flush=True)
            print(e)
            traceback.print_exc()
            return False
        print("DONE {current}/{total} ({percentage:.2f} %) [id: {file_id}] Time:{time:.2f}".format(
            current=index + 1, total=ids_count, percentage=(index + 1) / ids_count * 100,
            file_id=file_id, time=time.time() - t1))

        return True


def main():
    # initialize some parameters
    args = parse_arguments()
    config_path = args.config

    if not os.path.isfile(config_path):
        print(f'ERROR: Config file does not exist: "{config_path}".')
        exit(-1)

    config = configparser.ConfigParser()
    config.read(config_path)

    if 'PARSE_FOLDER' not in config:
        config.add_section('PARSE_FOLDER')

    if args.input_image_path is not None:
        config['PARSE_FOLDER']['INPUT_IMAGE_PATH'] = args.input_image_path
    if args.input_xml_path is not None:
        config['PARSE_FOLDER']['INPUT_XML_PATH'] = args.input_xml_path
    if args.input_logit_path is not None:
        config['PARSE_FOLDER']['INPUT_LOGIT_PATH'] = args.input_logit_path
    if args.output_xml_path is not None:
        config['PARSE_FOLDER']['OUTPUT_XML_PATH'] = args.output_xml_path
    if args.output_render_path is not None:
        config['PARSE_FOLDER']['OUTPUT_RENDER_PATH'] = args.output_render_path
    if args.output_render_order:
        config['PARSE_FOLDER']['OUTPUT_RENDER_ORDER'] = 'yes'
    if args.output_render_category:
        config['PARSE_FOLDER']['OUTPUT_RENDER_CATEGORY'] = 'yes'
    if args.output_line_path is not None:
        config['PARSE_FOLDER']['OUTPUT_LINE_PATH'] = args.output_line_path
    if args.output_logit_path is not None:
        config['PARSE_FOLDER']['OUTPUT_LOGIT_PATH'] = args.output_logit_path
    if args.output_alto_path is not None:
        config['PARSE_FOLDER']['OUTPUT_ALTO_PATH'] = args.output_alto_path

    setup_logging(config['PARSE_FOLDER'])
    logger = logging.getLogger()

    devices = claim_gpus(1) if args.claim_gpu else args.device  # one device, checked with the options
    device = resolve_device(devices[0])

    page_parser = PageParser(config, config_path=os.path.dirname(config_path), device=device)

    input_image_path = get_value_or_none(config, 'PARSE_FOLDER', 'INPUT_IMAGE_PATH')
    input_xml_path = get_value_or_none(config, 'PARSE_FOLDER', 'INPUT_XML_PATH')
    input_logit_path = get_value_or_none(config, 'PARSE_FOLDER', 'INPUT_LOGIT_PATH')

    output_render_path = get_value_or_none(config, 'PARSE_FOLDER', 'OUTPUT_RENDER_PATH')
    output_render_category = get_value_or_none(config, 'PARSE_FOLDER', 'OUTPUT_RENDER_CATEGORY', True)
    output_line_path = get_value_or_none(config, 'PARSE_FOLDER', 'OUTPUT_LINE_PATH')
    output_xml_path = get_value_or_none(config, 'PARSE_FOLDER', 'OUTPUT_XML_PATH')
    output_logit_path = get_value_or_none(config, 'PARSE_FOLDER', 'OUTPUT_LOGIT_PATH')
    output_alto_path = get_value_or_none(config, 'PARSE_FOLDER', 'OUTPUT_ALTO_PATH')
    output_render_order = get_value_or_none(config, 'PARSE_FOLDER', 'OUTPUT_RENDER_ORDER', True)

    if not page_parser.provides_ctc_logits and not input_logit_path and output_alto_path:
        logging.error(f'Cannot create ALTO with current PageParser (transformer outputs are incompatible)')
        sys.exit(2)

    if not page_parser.provides_ctc_logits and output_logit_path:
        logging.error(f'Cannot store logits with current PageParser (transformer outputs are incompatible)')
        sys.exit(2)

    if output_render_path is not None:
        create_dir_if_not_exists(output_render_path)
    if output_line_path is not None:
        create_dir_if_not_exists(output_line_path)
    if output_xml_path is not None:
        create_dir_if_not_exists(output_xml_path)
    if output_logit_path is not None:
        create_dir_if_not_exists(output_logit_path)
    if output_alto_path is not None:
        create_dir_if_not_exists(output_alto_path)

    if input_logit_path is not None and input_xml_path is None:
        input_logit_path = None
        logger.warning('Logit path specified and Page XML path not specified. Logits will be ignored.')

    if input_image_path is not None:
        logger.info(f'Reading images from {input_image_path}.')
        ignored_extensions = ['', '.xml', '.logits']
        images_to_process = [f for f in os.listdir(input_image_path) if
                             os.path.splitext(f)[1].lower() not in ignored_extensions]
        images_to_process = sorted(images_to_process)
        ids_to_process = [os.path.splitext(os.path.basename(file))[0] for file in images_to_process]
    elif input_xml_path is not None:
        logger.info(f'Reading page xml from {input_xml_path}')
        xml_to_process = [f for f in os.listdir(input_xml_path) if
                          os.path.splitext(f)[1] == '.xml']
        images_to_process = [None] * len(xml_to_process)
        ids_to_process = [os.path.splitext(os.path.basename(file))[0] for file in xml_to_process]
    else:
        raise Exception(
            f'Either INPUT_IMAGE_PATH or INPUT_XML_PATH has to be specified. Both are missing in {config_path}.')

    if input_xml_path and args.skipp_missing_xml:
        filtered_ids_to_process = []
        filtered_images_to_process = []
        for file_id, image_file_name in zip(ids_to_process, images_to_process):
            file_path = os.path.join(input_xml_path, file_id + '.xml')
            if os.path.exists(file_path):
                filtered_ids_to_process.append(file_id)
                filtered_images_to_process.append(image_file_name)
        ids_to_process = filtered_ids_to_process
        images_to_process = filtered_images_to_process

    if not ids_to_process:
        logger.info('No pages to process.')
        return 0

    requested_ids = ids_to_process
    skipped = set()
    transcription_output = args.output_transcriptions_file_path
    if args.skip_processed:
        page_outputs = [(Path(path), suffix) for path, suffix in (
            (output_xml_path, '.xml'), (output_alto_path, '.xml'),
            (output_logit_path, '.logits'), (output_render_path, '.jpg'),
        ) if path is not None]
        skipped = completed_pages(requested_ids, page_outputs, output_line_path, transcription_output)
        if skipped:
            logger.info(f'Already processed {len(skipped)} file(s).')
            images_to_process = [image for page_id, image in zip(requested_ids, images_to_process)
                                 if page_id not in skipped]
            ids_to_process = [page_id for page_id in requested_ids if page_id not in skipped]

    word_splitters = set(list(args.word_splitters)) if args.word_splitters else None

    computator = Computator(page_parser, input_image_path, input_xml_path, input_logit_path, output_render_path,
                            output_render_category, output_logit_path, output_alto_path, output_xml_path,
                            output_line_path, output_render_order, word_splitters=word_splitters,
                            transcription_output=transcription_output)

    t_start = time.time()
    tasks = [(image, page_id, index, len(ids_to_process))
             for index, (page_id, image) in enumerate(zip(ids_to_process, images_to_process))]
    if tasks and args.process_count > 1:
        with Pool(processes=args.process_count) as pool:
            results = pool.starmap(computator, tasks)
    else:
        results = [computator(*task) for task in tasks]

    if transcription_output is not None:
        complete = skipped | {page_id for page_id, ok in zip(ids_to_process, results) if ok}
        text_state = page_state_dir(transcription_output)
        contents = ''.join((text_state / f'{page_id}.txt').read_text(encoding='utf-8')
                           for page_id in requested_ids if page_id in complete)
        path = Path(transcription_output)
        if not path.is_file() or path.read_text(encoding='utf-8') != contents:
            with atomic_output(path) as filename:
                Path(filename).write_text(contents, encoding='utf-8')

    if not tasks:
        logger.info('No pages to process.')
    else:
        if page_parser.decoder:
            logger.info(page_parser.decoder.decoding_summary())
        logger.info(f'AVERAGE PROCESSING TIME {(time.time() - t_start) / len(tasks)}')
    failed = results.count(False)
    if failed:
        logger.error('%d of %d attempted page(s) failed.', failed, len(tasks))
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
