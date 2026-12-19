# Labelling guidelines for the review sheets

Three sheets are labelled by hand-style judgement. Every label answers one question: **does the
evidence text say what the other text asks or claims?** Judge only from the two texts shown. Do
not use outside legal knowledge and do not look anything up; whether the law itself is correct is
not being judged. If unsure, choose the middle label and write a short note.

## Who labels what

- **AI labels (all rows).** Claude (Anthropic), acting as an LLM judge, labelled every row of all
  three sheets against these guidelines. The labels are in `data/review/ai_labels/` and were
  committed before any human label was seen. The sheets are blinded: the citation sheet does not
  say which system wrote a claim, and the PDF sheet does not say which strategy or rank found a
  passage. Claude belongs to a different model family from the Gemini answer generator.
- **Human labels (sample).** The student labelled a seeded random sample of 30 rows per sheet
  (seed 42; 90 rows; `data/review/human_sample_manifest.csv`) without seeing the AI labels.
  Agreement between the two (percent agreement and Cohen's kappa) is reported with the results.
  The student decided every mark; an AI tool was used only to polish the English of the
  optional notes. The marks and notes, without document text, are in
  `data/review/human_sample_labels.csv` (collected on 20 December 2026).

## A. Citation check (`citation_audit.csv`, 87 claims)

Text 1 is one claim from a generated answer; Text 2 is the passage(s) it cites.

| Label | Meaning |
| --- | --- |
| **S** supported | Everything the claim states is said, or directly implied, by the cited passage(s) |
| **P** partly | Part of the claim is supported, but a material detail (a statute's name, a number, a condition, a remedy) is not in the passage, or the claim needs an extra assumption |
| **U** unsupported | The cited passage(s) do not say it, or say something different |

A claim that adds only harmless connecting words is still S. A claim citing a statute the passage
does not mention is at most P.

## B. Answer-key check (`gold_evidence_review.csv`, 200 rows)

Text 1 is a benchmark question; Text 2 is the answer the dataset marks as correct (the "gold"
evidence). For context, the sheet also shows the question that answer was originally written for.

| Label | Meaning |
| --- | --- |
| **Y** answers it | The gold answer directly addresses what the question asks |
| **P** partly | It is on the question's topic and answers part of it, or answers a closely related question |
| **N** does not | It does not address what the question asks |

## C. PDF passage check (`private/pdf_check_judgments.csv`, 121 passages)

Text 1 is a question written for the uploaded PDFs; Text 2 is one retrieved passage.

| Label | Meaning |
| --- | --- |
| **Y** contains the answer | The passage states the answer, or its key part |
| **P** relevant | Same topic and useful context, but the specific answer is not in it |
| **N** not helpful | Off-topic, or too general to help answer the question |

## Human sample workbook

The student's workbook uses **Y / P / N** for all three tasks, for simplicity. For the citation
check, Y is read as S (supported) and N as U (unsupported).
