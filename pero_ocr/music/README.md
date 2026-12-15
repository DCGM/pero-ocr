# README.md

This folder contains scripts for exporting transcribed musical pages.
CLI tool with documentation is in `user_scripts/export_music.py`;
`parse-folder` exports music with `--output-musicxml-path` and `--output-midi-path`.
Main functionality is in `music_exporter.py`: `MusicPageExporter` exports a page,
`MusicLinesExporter` the transcription files of `export_music.py -f`.

For older versions of these files, see [github.com/vlachvojta/polyphonic-omr-by-sachindae](https://github.com/vlachvojta/polyphonic-omr-by-sachindae/tree/main/reverse_converter)

Regions of category `pianoform` (two-staff piano systems transcribed in LMX) are exported
as one piano score per page to `<page>.pianoform.musicxml` and `<page>.pianoform.mid`.
LMX is converted to MusicXML in `lmx_exporter.py` using the delinearizer in `lmx/`.
