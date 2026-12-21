# Data sources and references

## Primary binary corpus

Rania Kora and Ammar Mohammed (2019). [Corpus on Arabic Egyptian tweets](https://doi.org/10.7910/DVN/LBXV9O). Harvard Dataverse, version 1.0. File [40000-Egyptian-tweets.xlsx](https://dataverse.harvard.edu/api/access/datafile/3444025). The [record metadata](https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/LBXV9O) specifies [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The included workbook is unchanged. The repository MD5 is 58192dc8eed50bb984948c2bfde5afc5.

- **review** is the message text. **label** is positive or negative. Hidden Unicode marks appear in seven labels.
- Source spreadsheet row numbers include the header. The corpus has 40,000 data rows and has no author or timestamp column available for group splitting.
- Normalization and duplicate removal occur in memory. Primary text is never augmented with constructed examples.

## External test only

Ibrahim Abu Farha, Wajdi Zaghouani and Walid Magdy (2021). [Overview of the WANLP 2021 Shared Task on Sarcasm and Sentiment Detection in Arabic](https://aclanthology.org/2021.wanlp-1.36/). Proceedings of the Sixth Arabic Natural Language Processing Workshop. [ArSarcasm-v2 repository](https://github.com/iabufarha/ArSarcasm-v2). Copyright 2021 iabufarha. The original MIT notice is reproduced in ArSarcasm-LICENSE.txt.

- The two source files are unchanged. [training_data.csv](https://raw.githubusercontent.com/iabufarha/ArSarcasm-v2/main/ArSarcasm-v2/training_data.csv) contains 12,548 records and [testing_data.csv](https://raw.githubusercontent.com/iabufarha/ArSarcasm-v2/main/ArSarcasm-v2/testing_data.csv) contains 3,000.
- The authors use **egypt** for Egypt and Sudan. Keep only this tag and sentiment NEG or POS. Pool both partitions only for testing the already fitted main model. Drop conflicts and duplicate keys, then exclude any primary matches. **sarcasm** is a diagnostic annotation. The model receives only normalized text.
- The check retains 2,070 posts and is neither an Egyptian-only benchmark nor a comparison to the original shared-task leaderboard.
- See the SOURCES dictionary in corpus.py for the exact SHA-256 checksums of all three inputs. Do not resave the originals in a spreadsheet program. It will change those checksums.

## Technical references

- [Scikit-learn user guide on TF-IDF and character features](https://scikit-learn.org/stable/modules/feature_extraction.html).
- [Scikit-learn F1 definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html).
- Koby Crammer, Ofer Dekel, Joseph Keshet, Shai Shalev-Shwartz and Yoram Singer (2006). [Online Passive-Aggressive Algorithms](https://www.jmlr.org/papers/v7/crammer06a.html). Journal of Machine Learning Research 7, 551–585. See the PA-I objective and update in equations 6 and 8, and the derivation in Appendix A.
