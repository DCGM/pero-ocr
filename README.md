# pero-ocr
The package provides a full OCR pipeline including text paragraph detection,  text line detection, text transcription, and text refinement using a language model.
The package can be used as a command line application or as a python package which provides a document processing class and a class which represents document page content.


## Please cite
If you use pero-ocr, please cite:

* O Kodym, M Hradiš: Page Layout Analysis System for Unconstrained Historic Documents. ICDAR, 2021.
* M Kišš, K Beneš, M Hradiš: AT-ST: Self-Training Adaptation Strategy for OCR in Domains with Limited Transcriptions. ICDAR, 2021.
* J Kohút, M Hradiš: TS-Net: OCR Trained to Switch Between Text Transcription Styles. ICDAR, 2021.

## Installation
pero-ocr runs on Python 3.12 with the versions pinned in `requirements/lock.txt`, the tested and recommended way to run it on its own (a GPU needs NVIDIA driver 525 or newer and compute capability 7.5 or newer, Turing and later):
```
pip install -r requirements/lock.txt
pip install --no-deps .
```
To use pero-ocr as a dependency of another project (Python 3.10 or newer), install it with `pip install .`, which takes the version ranges in `pyproject.toml`. Which install to choose and what has been tested: [`docs/dependencies.md`](docs/dependencies.md).

## Available models
General layout analysis (printed and handwritten) with european printed OCR specialized to czech newspapers is on Hugging Face as [BUT-FIT/pero-ocr-eu-cz-print-newspapers](https://huggingface.co/BUT-FIT/pero-ocr-eu-cz-print-newspapers), with a `config.ini` that runs the whole pipeline:
```shell
pip install huggingface_hub
hf download BUT-FIT/pero-ocr-eu-cz-print-newspapers --revision v1.1.0 --local-dir pero_eu_cz_print_newspapers
parse-folder --config pero_eu_cz_print_newspapers/config.ini --input-image-path path/to/images --output-xml-path path/to/output
```
These are the models of the original release ([download](https://nextcloud.fit.vutbr.cz/s/NtAbHTNkZFpapdJ)); on Hugging Face the OCR model runs on any GPU, not only the first one, and the lines are cropped with the scale its `ocr_engine.json` gives. The OCR engine is suitable for most european printed documents. It is specialized for low-quality czech newspapers digitized from microfilms, but it provides very good results for almost all types of printed documents in most languages. To run an OCR model of your own with pero-ocr (one you trained yourself), see [`docs/custom-models.md`](docs/custom-models.md). If you are interested in processing printed fraktur fonts, handwritten documents or medieval manuscripts, feel free to contact the authors. The newest OCR engines are available at [pero-ocr.fit.vutbr.cz](https://pero-ocr.fit.vutbr.cz). OCR engines are available also through API running at [pero-ocr.fit.vutbr.cz/api](https://pero-ocr.fit.vutbr.cz/api), [github repository](https://github.com/DCGM/pero-ocr-api).

## Command line application
A command line application is `user_scripts/parse_folder.py`, installed as the command `parse-folder`. It is able to process images in a directory using an OCR engine. It can render detected lines in an image and provide document content in Page XML and ALTO XML formats. Additionally, it is able to crop all text lines as rectangular regions of normalized size and save them into separate image files.

## Running command line application in container
A docker container can be built from the sourcecode to run scripts and programs based on the pero-ocr. Example of running the `parse_folder.py` script to generate page-xml files for images in input directory:
```shell
docker run --rm --tty --interactive \
     --volume path/to/input/dir:/input \
     --volume path/to/output/dir:/output \
     --volume path/to/ocr/engine:/engine \
     --gpus all \
     pero-ocr /usr/bin/python3 user_scripts/parse_folder.py \
          --config /engine/config.ini \
          --input-image-path /input \
          --output-xml-path /output
```
Be sure to use container internal paths for passed in data in the command. All input and output data locations have to be passed to container via `--volume` argument due to container isolation. See [docker run command reference](https://docs.docker.com/engine/reference/run/) for more information.

Container can be built like this:
```shell
docker build -f Dockerfile -t pero-ocr .
```

## Integration of the pero-ocr python module
This example shows how to directly use the OCR pipeline provided by pero-ocr package. This shows how to integrate pero-ocr into other applications. Class PageLayout represents content of a single document page and can be loaded from Page XML and exported to Page XML and ALTO XML formats. The OCR pipeline is represented by the PageParser class.

```python
import os
import configparser
import cv2
import numpy as np
from pero_ocr.core.layout import PageLayout
from pero_ocr.document_ocr.page_parser import PageParser

# Read config file.
config_path = "./config_file.ini"
config = configparser.ConfigParser()
config.read(config_path)

# Init the OCR pipeline. 
# You have to specify config_path to be able to use relative paths
# inside the config file.
# The device: by default the first GPU, otherwise the CPU; or pass one, e.g. device=torch.device('cuda:1').
page_parser = PageParser(config, config_path=os.path.dirname(config_path))

# Read the document page image.
input_image_path = "page_image.jpg"
image = cv2.imread(input_image_path, 1)

# Init empty page content. 
# This object will be updated by the ocr pipeline. id can be any string and it is used to identify the page.
page_layout = PageLayout(id=input_image_path,
     page_size=(image.shape[0], image.shape[1]))

# Process the image by the OCR pipeline
page_layout = page_parser.process_page(image, page_layout)

page_layout.to_pagexml('output_page.xml') # Save results as Page XML.
page_layout.to_altoxml('output_ALTO.xml') # Save results as ALTO XML.

# Render detected text regions and text lines into the image and
# save it into a file.
rendered_image = page_layout.render_to_image(image) 
cv2.imwrite('page_image_render.jpg', rendered_image)

# Save each cropped text line in a separate .jpg file.
for region in page_layout.regions:
  for line in region.lines:
     cv2.imwrite(f'file_id-{line.id}.jpg', line.crop.astype(np.uint8))
```


## Documentation
- [`docs/architecture.md`](docs/architecture.md): how pero-ocr works, from the main point to how to extend it.
- [`CHANGELOG.md`](CHANGELOG.md): what changed in each release.
- [`docs/custom-models.md`](docs/custom-models.md): an OCR model of your own: what pero-ocr expects from it, how to make its training data, and checking that pero-ocr can run it.
- [`docs/input-and-output.md`](docs/input-and-output.md): what pero-ocr reads and writes: page images, PAGE XML, ALTO, logits, line images.
- [Configuration reference](pero_ocr/README.md) for `config.ini` options, engine parameters, and the OCR model JSON.
- [`docs/`](docs/README.md): the other documents: testing, dependencies, the benchmark, the contributing rules.
- [`test/README.md`](test/README.md): running the tests (`pytest`, CPU only, no models or data needed).
- [`benchmark/README.md`](benchmark/README.md): running the benchmark, which records, scores and compares what engines produce on a set of pages.

## Contributing
Changes happen on the `develop` branch. The rules every change follows are in [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md).
