# Is LLM sentiment worth paying for? Distilling an open LLM into small models for financial news headlines

DS821 News and Market Sentiment Analytics, exam project, December 2026.
Author: Azeem Arshad

An open-weight LLM (Qwen2.5-7B) labels 5,000 financial headlines, and four small
student models (Naive Bayes, TF-IDF, embeddings and DistilBERT) learn from those labels.
Every model is scored against 300 headlines I labelled by hand, and the students'
sentiment is tested against stock returns on the day of the news and the next trading
session. The report stands on its own. This repository shows how each number in it was
produced.

**Data.** FNSPID (Dong et al., 2024), `Stock_news/All_external.csv` (2009 to
mid-2020) and `Stock_price/full_history.zip`, from
https://huggingface.co/datasets/Zihan1004/FNSPID (CC BY-NC 4.0). The data is not in
this repository, and step 01 downloads it. My hand labels and the LLM labels are not
included either, so the later steps cannot be rerun exactly from this repository
alone. Their results are kept in `outputs/`.

## Quick start (Google Colab)

1. Put this folder on Google Drive as `MyDrive/DS821_exam/code`.
2. Open `notebooks/colab_runner.ipynb` in Colab. It mounts Drive, sets the data
   folder to `MyDrive/DS821_exam/data` and has one section per stage below.
3. Run the stages in order. Steps marked GPU need *Runtime → Change runtime type → T4 GPU*.
4. Every script prints its key numbers and writes a log to `outputs/`.
5. Step 11 needs no data or GPU. `python src/11_report_figures.py` redraws the report's
   figures from the saved results.

## The pipeline in five stages

**Core** steps produce the main results and run in number order. A letter after the
number (`06b`, `08c`) marks a later step that builds on the step with the same number.
**Extension** steps are later checks, each reported whatever it showed,
and in Stage 4 they are listed in the order I ran them. Most were decided before their
results. 10c came after, with the reading of each check written into the code before it
ran (Section 4 of the report).

### Stage 1. Data: from 13 million rows to 42,844 headlines
| Step | Script | What it does | Type | Runs on |
|---|---|---|---|---|
| 01 | `01_download_data.py` | Download news and prices | core | CPU |
| 02 | `02_inspect_news.py` | Columns, dates, time zone, price files | core | CPU |
| 03 | `03_slim_news.py` | Read the 5.7 GB file in chunks, keep 5 columns and the period | core | CPU |
| 04 | `04_choose_tickers.py` | Choose the 25 firms, list the ones passed over, extract prices | core | CPU |
| 05 | `05_clean_dedup.py` | Exact and near-duplicates, flag headlines that name their firm | core | CPU |

### Stage 2. Hand labels: the yardstick
| Step | Script | What it does | Type | Runs on |
|---|---|---|---|---|
| 06 | `06_sample_handlabels.py` | Draw 100 development and 300 test headlines; build the leak-checked pool for the teacher | core | CPU |
| 06b | `06b_freeze_test_labels.py` | Freeze my 300 test labels with a fingerprint; make the blind re-label file | core | CPU |
| 06c | `06c_second_annotator.py` | A colleague labels 50 of the re-labelled headlines (`make`, then `score`) | extension | CPU |

### Stage 3. The teacher
| Step | Script | What it does | Type | Runs on |
|---|---|---|---|---|
| 07 | `07_llm_labels.py` | Qwen labels the dev, pool and test headlines (restricted output). Modes: `dev`, `pool`, `test`, `extra`; another model with `--model ... --tag` | core | GPU |
| 07b | `07b_check_training_data.py` | Check the teacher labels before training: leaks, repeats, confidence, 20 to read | core | CPU |

### Stage 4. Students and evaluation
| Step | Script | What it does | Type | Runs on |
|---|---|---|---|---|
| 08 | `08_train_students.py` | Train the four students on 4,500 teacher labels; learning curve | core | GPU |
| 09 | `09_evaluate.py` | Every model against my frozen test labels: scores, bootstrap intervals, FinBERT, zero-shot, speed and cost | core | GPU |
| 09b | `09b_class_errors.py` | Errors per class: recall, confusion matrices, sign reversals | core | CPU |
| 08b | `08b_more_labels.py` | Students on 9,488 teacher labels | extension | GPU |
| 08c | `08c_seeds.py` | DistilBERT with two more seeds, paired tests per run | extension | GPU |
| 09d | `09d_bigger_teacher.py` | Qwen2.5-14B against the 7B teacher on the test labels | extension | CPU (labels from 07) |
| 08d | `08d_student_from_14b.py` | Students on 14B labels against students on 7B labels, same headlines and seeds | extension | GPU |
| 09c | `09c_cascade.py` | Send only the headlines the student is least sure of to the teacher | extension | GPU |

### Stage 5. Sentiment and returns
| Step | Script | What it does | Type | Runs on |
|---|---|---|---|---|
| 10 | `10_returns.py` | Score all firm headlines; information coefficient, event study, Granger. `--exclude-price-moves` repeats it without price-move headlines | core | GPU |
| 10b | `10b_more_firms.py` | The return test on 63 firms the students never saw, and with all headlines | extension | GPU |
| 10c | `10c_period_split.py` | 2009-2016 and 2017-2020 apart; seen vs unseen training headlines; teacher vs student on the same headlines; economic size per quarter | extension | CPU |
| 11 | `11_report_figures.py` | Draw Figures 1, 2, D1 and D2 of the report from the saved results in `outputs/` | figures | CPU |

## Where each result in the report comes from

| In the report | Script | Output file in `outputs/` |
|---|---|---|
| Section 2: data funnel, duplicates, firm names (and Appendix C) | 03, 04, 05 | `03_slim_news_log.json`, `04_passed_over.csv`, `05_clean_dedup_log.json` |
| Section 2: self-agreement and the colleague | 09, 06c | `09_evaluate_log.json`, `06c_second_annotator.csv` |
| Section 3: prompt development (Appendix B) | 07 `dev` | `07_llm_dev_log_final.json` |
| Section 3: checks of the training labels | 07b | `07b_check_training_data_log.json`, `07b_label_examples.csv` |
| Table 1: every model against my labels | 09, 09d | `09_test_results.csv`, `09_speed_cost.csv`, `09_vs_finbert.csv`, `09d_bigger_teacher.csv` |
| Section 5.1: errors per class | 09b | `09b_per_class.csv`, `09b_confusion.csv` |
| Figure 2 and Table D1: seeds, more labels, bigger teacher | 08c, 08d, 09d | `08c_seeds.csv`, `08d_student_from_14b.csv`, `09d_bigger_teacher_log.json` |
| Table 2 and Appendix D: information coefficients | 10, 10b | `10_ic.csv`, `10_ic_no_price_moves.csv`, `10b_ic.csv` |
| Section 5.3: next-session checks, economic size, Granger | 10, 10b | `10_ic.csv`, `10b_economic_size.csv`, `10_granger.csv` |
| Section 5.3: periods apart, in-sample test, teacher vs student, economic size per quarter | 10c | `10c_periods.csv`, `10c_seen_vs_unseen.csv`, `10c_teacher_vs_student.csv`, `10c_economic_size.csv` |
| Appendix D: cascade, event study | 09c, 10 | `09c_cascade_test.csv`, `10_event_study.csv` |
| Figures 1, 2, D1 and D2 | 11 | `figure_1_cost_quality.png`, `figure_2_seeds.png`, `figure_D1_learning_curves.png`, `figure_D2_event_study.png` |

## Rules that protect the results
- **Do not rerun steps 03 to 06** once the hand labels exist: step 06 would draw new samples.
- **Do not open or save `data/processed/handlabels_test_frozen.xlsx`.** Step 09 checks its
  fingerprint and stops if the file has changed.
- **Another teacher always needs `--tag`** (step 07 refuses without it), so it can never
  overwrite the main teacher's labels.
- All settings (period, firms, thresholds, model names, seed) are in `config.py`,
  documented where they are set. No setting is changed inside a script.

## Repository layout
```
config.py            all settings, with the reason for each
src/                 one script per step, each starting with what it does and why
outputs/             logs, result tables and the four report figures (small, committed)
notebooks/           Colab runner, one section per stage
data/                not committed (raw, interim, processed)
```

## Use of AI
The AI declaration in the report describes how AI tools were used.
