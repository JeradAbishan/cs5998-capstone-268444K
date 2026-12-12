# Milestone 2 snapshot (30 November 2026)

These are the test-split results reported in the Milestone 2 submission, kept unchanged for the record.

**Known defect.** The benchmark that produced them indexed source records as `L733.1`, while the
split files use the zero-padded release IDs (`L0733.1`). Gold passages from source lines 1-999
could therefore never be matched. All 24 affected test questions were scored as misses by every
strategy, so these files overstate the all-miss rate (34%) and understate every relevance figure.
Fixed in commit `298c4b2`; corrected results are written to the parent `results/` folder.

On the 76 unaffected test questions, mean nDCG@10 was BM25 0.601, Dense 0.664, Hybrid 0.692 and
Hierarchical 0.511 (computed from `per_query_test.csv`).
