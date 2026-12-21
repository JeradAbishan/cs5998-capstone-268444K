# Data card: Sri Lankan law Q&A dataset

## Source

| | |
|---|---|
| Name | SL_LAW_QA |
| Public copy | Kaggle: https://www.kaggle.com/datasets/mathusigansenthan/sl-law-qa (version 1, published 20 December 2026) |
| Created by | A fellow student, who shared it for this project and agreed to its inclusion in this repository |
| Copy in this repository | [data.json](data.json), added on 30 November 2026 (commit `e7ea002`) and unchanged since |

The Kaggle date is when the dataset was uploaded there. This project used the same file from November 2026.

## The repository copy is the published file

Both files are 5,167,702 bytes and have the same SHA-256 (checked on 21 December 2026):

```
279018fdac4ddb863676a59aa9fdf115845f617d54c004693df204ea3115a03b  data.json
```

To check it yourself, download the Kaggle file and run `sha256sum data.json` (Linux/macOS) or `Get-FileHash data.json` (Windows PowerShell).

## Contents

- 4,798 question–answer records on Sri Lankan family and property law.
- Fields: `instruction` (the question), `input` (always empty) and `output` (the answer).
- Format: JSON lines, but 10 of the 4,791 lines are malformed: seven hold two records each, one answer has unescaped quotation marks, and two lines end with stray text. The preprocessing notebook ([notebooks/legal_data_preprocessing.ipynb](../notebooks/legal_data_preprocessing.ipynb)) repairs only those lines and recovers all 4,798 records without changing any legal wording. Each record is identified by its source location, `L<line>.<slot>`.

## Known issues

- 305 answers repeat an earlier answer word for word (106 distinct answers). One boilerplate answer serves 108 questions. The evaluation therefore counts identical answers as equally relevant (report Section 3.5).
- The Wills Ordinance No. 21 is cited with two years, 1844 (297 mentions) and 1884 (69). The answers are kept as they are.
- The answers are short summaries, not the text of statutes or court decisions, and have not been checked by a lawyer. They are not legal advice.

## Files built from it

| File | What it is |
|---|---|
| [train.csv](train.csv), [validation.csv](validation.csv), [test.csv](test.csv) | 800 / 100 / 100 questions from 250 curated scenarios, split by scenario (report Section 3.4) |
| [predictions.csv](predictions.csv), [predictions_v2.csv](predictions_v2.csv) | Router predictions for the 1,000 questions |
| [challenge.csv](challenge.csv) | 30 out-of-scope questions, written for this project (not from the dataset) |
| [pdf_check_questions.csv](pdf_check_questions.csv) | 15 questions on two uploaded PDFs (not from the dataset) |

## Terms of use

On 21 December 2026 the Kaggle page gave its licence as "Other (specified in description)", but its description was empty, so it stated no terms. The copy here is included with the creator's permission for this academic project. To reuse the data for anything else, ask the creator through the Kaggle page.
