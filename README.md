# Arabic Question Answering

![CI](https://github.com/beckhamm/arabic-question-answering/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
![Hugging Face](https://img.shields.io/badge/models-Hugging%20Face-FFD21E)
![License](https://img.shields.io/badge/license-MIT-green)

**Ask a question in Arabic, get the exact answer span from a paragraph, or let the system find the paragraph.**

- A **FastAPI** service (`POST /ask`) and a right-to-left **Streamlit** app.
- Readers behind one interface: any extractive-QA model from the **Hugging Face Hub** (default), a compact
  Transformer **trained from scratch in this repo** as an experiment, and a no-model sentence heuristic that the
  service falls back to offline.
- A BM25 retriever with Arabic normalisation and light stemming for questions that come without a paragraph.
- Evaluation on **ARCD**, the Arabic Reading Comprehension Dataset of native Arabic questions on Arabic Wikipedia.

## Results (ARCD test set, 702 questions)

<!-- ARQA-RESULTS:START -->
| Reader | F1, gold paragraph | EM, gold paragraph | F1, open (BM25 top 3) |
|---|---|---|---|
| First sentence of the paragraph | 14.1 | 1.0 | 10.9 |
| Best-overlap sentence (heuristic, offline fallback) | 26.6 | 2.0 | 22.2 |
| TinyReader, 6.3M-parameter Transformer trained from scratch here | 14.8 | 0.4 | 7.5 |
| Hugging Face `deepset/xlm-roberta-base-squad2` (default) | 60.9 | 29.2 | 52.0 |
| **Hugging Face `deepset/xlm-roberta-large-squad2`** | **69.6** | **36.6** | **60.2** |

The two Hugging Face rows come from the [`hf-eval`](.github/workflows/hf-eval.yml) workflow on GitHub Actions. Both
models were fine-tuned on English SQuAD 2.0 only, so these are zero-shot Arabic scores; the large model is the
better reader, the base model the faster default.

**Retrieval:** BM25 puts the right paragraph first for 70.8% of questions and in the top 3 for **89.0%**
(top 10: 94.7%), out of 460 paragraphs.
<!-- ARQA-RESULTS:END -->

**What the from-scratch experiment shows.** A 6.3M-parameter Transformer trained only on this data, with a short
masked-language-model warm-up, does not beat a word-overlap heuristic: it scores 14.8 F1 on ARCD and only 12.6 F1
on a sample of its own (machine-translated) training questions, so it is underfitting rather than overfitting.
A pretrained multilingual model reaches 69.6 F1 with no Arabic QA training at all. Extractive QA needs language
knowledge that ~50k questions cannot teach from zero, which is why the service uses a pretrained Hugging Face model
by default. The experiment, its logs (`reports/tiny_reader_metrics.json`) and every prediction
(`reports/tiny_reader_predictions.jsonl`) are kept because the negative result is the point.

## How it works

```mermaid
flowchart LR
    Q[Question] --> C{Paragraph<br/>given?}
    C -- yes --> R[Reader]
    C -- no --> B[BM25 over 460<br/>Wikipedia paragraphs]
    B -->|top 3| R
    R --> A[Answer span<br/>+ score + paragraph]
    subgraph Reader
      H[Hugging Face<br/>QA model, default]
      T[TinyReader<br/>trained here]
      S[Sentence heuristic<br/>offline fallback]
    end
```

**The from-scratch experiment.** No pretrained language model, to measure what the data alone can teach:

1. **Tokenizer:** 12k-token BPE trained on the training paragraphs and questions. Its normaliser removes
   diacritics and tatweel and unifies alef forms *without losing character offsets*, so answers are returned
   exactly as written in the paragraph.
2. **Pretraining:** a short masked-language-model phase (800 steps) on the training paragraphs only.
3. **Fine-tuning:** span extraction on 48k machine-translated SQuAD questions (Arabic-SQuAD) plus ARCD-train,
   with 256-token sliding windows (stride 96).
4. **Model selection** on a held-out 15% of ARCD-train (by article). The test set is scored once.

**Evaluation details.** Answers are compared after removing diacritics, punctuation and the article "ال" and
unifying letter forms (the SQuAD script adapted to Arabic). ARCD answers are often long phrases, so F1
(word overlap) is more informative than exact match.

## Run it

```bash
pip install -r requirements.txt
make serve     # FastAPI on :8000 with the default Hugging Face reader; try /docs
make app       # Streamlit (set API_URL=http://127.0.0.1:8000 to go through the API)
make test      # no downloads needed
```

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "متى تأسست جامعة القاهرة؟", "context": "تأسست جامعة القاهرة عام 1908 باسم الجامعة المصرية."}'
```

Pick the reader:

```bash
HF_QA_MODEL=deepset/xlm-roberta-large-squad2 make serve   # any Hugging Face extractive-QA model
READER=heuristic make serve                                # no model at all
make eval-hf HF_MODEL=deepset/xlm-roberta-large-squad2     # score a Hub model on ARCD
```

Reproduce the from-scratch experiment (about 2 hours on a 4-core CPU): `make data && make train`, then
`READER=tiny make serve`.

## Project layout

```
src/arqa/
  text.py        Arabic normalisation, EM / F1
  data.py        SQuAD-format loading with answer-offset repair
  features.py    offset-preserving BPE tokenizer, sliding windows, span decoding
  model.py       TinyReader (Transformer encoder + span head + MLM head)
  train.py       tokenizer -> MLM pretraining -> QA fine-tuning -> test
  reader.py      HFQA and TinyQA behind one interface
  baselines.py   first-sentence and best-overlap-sentence readers
  retriever.py   BM25 with Arabic stop words and light stemming
  evaluate.py    retrieval recall, gold-paragraph reading, open-domain reading
  api.py         FastAPI app
app/streamlit_app.py
data/passages.jsonl   the ARCD paragraphs used for search
reports/              experiment metrics and predictions
```

## Data and credits

- **ARCD** and **Arabic-SQuAD**: Mozannar, Hajal, Maamary, Hajj, *Neural Arabic Question Answering*, WANLP 2019
  ([SOQAL](https://github.com/husseinmozannar/SOQAL), MIT licence). ARCD paragraphs come from Arabic Wikipedia
  (CC BY-SA); `data/passages.jsonl` keeps that licence.
- Arabic-SQuAD is machine-translated from SQuAD v1.1, so its Arabic is sometimes unnatural; ARCD is native.

## Limitations

- Without a pretrained model the system falls back to a sentence heuristic, which finds the right sentence more
  often than the exact span (low exact match).
- Open-domain search covers only the 460 ARCD paragraphs; a real system would index a full corpus.
- Extractive only: the answer must appear word-for-word in the paragraph.
