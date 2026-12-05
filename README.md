# Is AI Tarot a Universal Script?

SI 671 Data Mining · Yue Yu and Xiaowei Chen

## Reproduce the analysis

The full experiment was run with Python 3.12 on a Windows x86-64 CPU. The frozen MiniLM export requires an AVX2-capable x86-64 CPU. The run uses seed 671 and obtains three pinned resources on first use. On subsequent runs, the input checksums are verified before analysis.

    python -m pip install -r requirements.txt
    python -B run_experiments.py --download
    python -B report.py

Run these commands from this project directory. Use a fresh virtual environment if installing the dependencies on another machine. Once the input files are present, the analysis and report generation run locally. The pinned reads are logged by SHA-256 in the summary. The model is used only as a frozen encoder, and the project does not call a text generation API.

Individual sections can be run with `--sections rq1 structure rq4` or `--sections embeddings`. The embeddings section reuses the pair sample from the structure section in the same output directory. The default invocation runs all sections and writes the report-ready `results/summary.json`. Use `--output` to direct a new experiment's results to another directory.

To fill in the author contributions, create a JSON object whose keys are the exact author names and whose values are the contribution text. Pass the file to `python -B report.py --contributions contributions.json` to regenerate the PDF.

## Inspect the results

| File in results/ | Contents |
| --- | --- |
| summary.json | Aggregated results, model details, seeds, runtime package versions and corpus checksums |
| draws.csv and labeled_sentences.csv | Draw groups and sentence-level annotations with original and masked text |
| rq1_phrases.csv and rq1_card_phrase_rules.csv | Phrase frequencies and card association rules |
| rq1_templates.csv | Near-duplicate component sizes and representative advice sentences |
| pair_similarity.csv and minilm_pair_similarity.csv | Shared-card strata and lexical, latent, and pretrained similarity measurements |
| structure.json, sentence_grounding.csv, minilm_sentence_grounding.csv and reading_generic_ratios.csv | Cluster alignment, grouped suit prediction, grounding controls, and keyword non-matches |
| card_valence.csv, sentiment_by_reading.csv, sentiment.json and closing_contrast_phrases.csv | Valence decisions, sentiment estimates, sensitivity analyses and adjusted phrase tests |

## Data and model credits

- [Dendory/tarot](https://huggingface.co/datasets/Dendory/tarot) by Dendory, MIT. The pinned CSV has 5,769 readings below the header. The corpus uses one three-card prompt. The repository's generation script names OpenAI text-davinci-003.
- [Tarotoo Tarot Card Meanings Dataset v2.0.0](https://doi.org/10.5281/zenodo.21514483) by Tarotoo, MIT. The analysis uses the upright keywords and meanings of all 78 Rider–Waite–Smith cards.
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) by the Sentence Transformers community, Apache-2.0. The model card describes mean pooling and normalized sentence embeddings.

The automated labels and corpus metrics support analysis of language patterns. They do not measure reader perceptions or validate divination. The PDF documents the methodology, observed limitations, and AI assistance.
