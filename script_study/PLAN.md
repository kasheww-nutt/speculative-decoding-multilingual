# Plan for the 180-sentence run

Written on 24 December 2026, after the 20-sentence pilot and before any model result on these 180 sentences.

## Status of the sentences
- Sentences 21-200 were drafted by AI and reviewed by three AIs (`ai_review_180.csv`). **No human has checked them yet.**
- ChatGPT and Muse marked all 180 pairs as the same words. Gemini marked 179; its one "no" (122) quotes words that belong to sentence 134, so 122 is kept.
- 13 sentences got small edits after that review, so the AIs have not seen their final wording.
- In `run_sheet_180_ai_checked.csv`, "yes" in `same_words_yes_no` means AI-checked, not approved by a person. The naturalness columns are blank on purpose.
- Until a human check is done, every report of these results must say "checked by AI only".

## Tests (same as the pilot)
- Main result: mean per-sentence agreement, Devanagari minus Perso-Arabic, all sentences, Qwen2.5 pair. Paired sign-flip test and 95% bootstrap interval.
- Key secondary: the same test on the 100 everyday (`shared`) sentences.
- Replications: Qwen3 and BLOOM pairs.
- Speed and tau are secondary. The speed test now keeps outputs in one script, so its numbers are not comparable with the pilot's.
- The 20 pilot sentences are not mixed into this result.
- Extra check: 40 meanings appear twice, once in Hindi style and once in Urdu style. Repeat the main test with each such pair averaged into one value.

## Rule for the later human check
1. A reader of both scripts checks the 76 sentences in `human_check_sheet.xlsx` without seeing any model result.
2. A sentence is dropped if the reader says the two versions do not have the same words. No other reason counts. Low naturalness alone does not remove a sentence.
3. All results are then recalculated from the saved per-sentence values. Both versions are reported: all 180, and after dropping.
4. If the reader rejects 3 or more of the 50 randomly chosen sentences, the other 104 must be checked too.
5. If a rejected sentence is reworded and rerun, that is reported separately.
