<div align="center">

<img src="Images/logo.svg" width="96" alt="Tagify logo">

# Tagify

**Find the topics in a piece of text, and see which words connect it to each industry.**

<a href="#install"><b>Get Started</b></a>

<sub>Free, no API key · No model download · No graphics card needed · <a href="docs/guide.md">Guide</a></sub>

</div>

<p align="center">
  <img src="Images/screenshot.png" width="880" alt="Tagify after analysing its built-in example: the text, four counts, and the first topic with its words and weight">
</p>

## What It Does

Paste an article or transcript, or upload a text file. Tagify finds its main topics and matches it
against 30 industries.

- **Shows its evidence.** Every industry label lists the keywords that matched and how often.
- **Doesn't guess.** Industries with no matching words are left out. Short text gets a list of key
  terms, not made-up topics.
- **Gives the same answer every time.** The same text and settings always produce the same topics.
- **Takes your own industries.** Add them in the sidebar, one per line.
- **Exports the results.** Download the analysis as JSON, or the industries as CSV.

## Install

You need Python 3.12. Then run:

```bash
git clone https://github.com/CaptainBlue793/Tagify.git
cd Tagify
python -m pip install -r requirements.txt
python -m streamlit run Tagify.py       # opens Tagify at http://localhost:8501
```

## Your First Analysis

1. Click **Try an example** to fill in a short text about healthcare and energy.
2. Click **Analyze text**.
3. Open **Themes** for the topics, **Industries** for the labels and their keywords, and
   **Export & source** to download the results.

To add an industry, type it in the sidebar in this form, then analyse again:

```text
Robotics: robot, actuator, robotics
```

## How It Works

<p align="center">
  <img src="Images/diagrams/01-overview.svg" alt="How Tagify works: your text is cleaned and split into segments; if there is enough of it, LDA finds topics, otherwise the most frequent words are shown; separately, the text is matched against 30 industry keyword lists; everything appears on the results page and can be exported as JSON or CSV">
</p>

<p align="center"><sub>🟦 your text · 🟨 decides what happens next · 🟩 processing · 🟥 interface · 🟧 files you download</sub></p>

1. **Split.** Tagify removes common words and cuts the text into segments.
2. **Find topics.** A method called LDA groups words that tend to appear in the same segments.
3. **Match industries.** Whole words and phrases are compared with each industry's keyword list.

### Analysis Behavior

- Topics need at least 60 meaningful words, 3 segments and 12 different words. Anything smaller gets
  key terms.
- The number of topics you choose is a maximum. Tagify uses fewer if the text can't support them.
- A topic's weight is its share of the text, not how certain Tagify is.
- An industry's score is the number of different keywords that matched.

### Built With

Python, scikit-learn, pandas and Streamlit, with 13 tests. [The guide](docs/guide.md) covers the
limits, the files and how to run the tests.

## Good To Know

- Topics are designed for English text.
- Matching is by exact words. Tagify doesn't recognise synonyms or tell apart two meanings of a word.
- Text can be up to 300,000 characters, and uploads up to 2 MB.
- Your text is not saved to disk.
