# Tagify Guide

The details of how Tagify behaves, its limits and its files. For a short introduction, see the
[README](../README.md).

## Running it another way

- `./run.ps1` starts the app on port 8501 in a conda environment called `starGPU`. To use your own
  environment, change that name in the file.
- To choose a port yourself, run `python -m streamlit run Tagify.py --server.port 8501`.
- The colours are set in `.streamlit/config.toml`.

## Analysis behavior

Topic analysis is English-oriented and uses scikit-learn stop words. Inputs with at least 60 meaningful tokens, 3 segments, and 12 distinct terms use LDA; smaller inputs show frequent key terms. The requested topic count is an upper bound, constrained by available evidence. A fixed random seed makes identical inputs reproducible. Topic weights describe the fitted model, not factual confidence.

Industry scores count distinct matching keywords, with occurrence counts shown separately. Related industries can overlap. Matching is lexical: it does not infer synonyms, resolve ambiguity, or establish that a document belongs to an industry. There are no arbitrary zero-score top-five labels.

Text is limited to 300,000 characters; uploads to 2 MB. Uploaded text takes precedence over pasted text and is not saved to disk. Results represent the last submitted analysis until you analyze again.

## Files and checks

`Tagify.py` contains the interface and compatibility helpers; `analysis.py` contains the independently testable engine; `Tags.py` contains the existing taxonomy; `style.css` contains visual styling. Legacy artwork, `font.css`, and the root `config.toml` remain available but are not used by the new interface. `PythonPackages.txt` redirects to the actual installable requirements.

```powershell
python -m pip install pytest
python -m pytest tests -q
```

Tests cover validation, escaped phrases, unmatched inputs, deterministic topic discovery, and Streamlit interaction/persistence.
