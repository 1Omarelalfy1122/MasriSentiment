# Egyptian Arabic sentiment analysis

Nile University, ECE471 Machine Learning

The main experiment predicts **positive** or **negative** sentiment from Egyptian Arabic text. The independent theory topic is Passive-Aggressive online learning (PA-I).

## Start here

1. Extract the whole ZIP. Open **Sentiment_Demo.html** locally in a current desktop browser. It embeds the trained model. It needs no installation, API key, network connection or server.
2. Compare **المكان ده حلو** and **المكان ده مش حلو**. The positive score should move from 89.35% to 26.66% (the interface rounds to one decimal place). Try **أنا مش مبسوط** for a real failure. The classifier learned two labels and may assign one to neutral text.
3. Open **Egyptian_Arabic_Sentiment.ipynb** to follow the executed experiment. The final code cell lets you change the input sentence. The notebook contains full training code. It can also fetch the public sources if run on its own with internet access.
4. Open **docs/Project_Report.pdf** for methods and interpretation. The two editable presentations contain speaker notes.

## Reproduce the experiment

Use CPython 3.12. From a terminal in the extracted project folder, create a virtual environment and run the following commands. The first installation requires internet access. Training uses CPU and the bundled data. The Python programs overwrite generated files in outputs and the offline demo when explicitly run.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe analysis.py
.\.venv\Scripts\python.exe export_demo.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe predict.py "المكان ده مش حلو"
```

### Linux or macOS

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python train.py
.venv/bin/python analysis.py
.venv/bin/python export_demo.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python predict.py "المكان ده مش حلو"
```

To run the notebook locally, install JupyterLab in that environment with its Python executable and `-m pip install jupyterlab`, then start it with `-m jupyterlab`. Run all cells from the project root. On Google Colab, upload the notebook alone and use a Python 3.12 runtime if available. The first run there needs access to Harvard Dataverse and GitHub. If those sources block downloads, copy the bundled data folder into the runtime's working directory. The local experiment and notebook were verified with the versions in requirements.txt. Other environments can give slightly different numerical scores.

## Code and outputs

| Location | Contents |
|---|---|
| corpus.py | Source hashes, normalization, conflict removal, partitions and external filtering |
| learners.py | Sparse TF-IDF representations, explicit Naive Bayes weights, custom logistic objective and gradient, scikit-learn linear SVM |
| train.py | 27 validation configurations, majority baseline, winner refit, test metrics, transfer check and export |
| predict.py | Predict a sentence and inspect five large feature contributions |
| analysis.py | Regenerate figures and examples |
| demo_template.html and export_demo.py | Build the offline classifier from the fitted word and character logistic model |
| tests/test_project.py | Eight checks including the analytical gradient, independent NB implementation, saved scores and data separation |
| data/ | Original datasets, license and provenance. See SOURCES.md |
| outputs/class_counts.csv and split_rows.csv | Class counts and Excel row numbers of every retained example |
| outputs/validation.csv | All 27 settings and the baseline, sorted by validation macro-F1 |
| outputs/metrics.json | Data audits, performance by class, confusion matrices, group metrics and package versions |
| outputs/test_predictions.csv | Normalized held-out tweets, labels, decision scores and row references |
| outputs/external_predictions.csv | Predictions linked to source CSV by file and 1-based record number including its header |
| outputs/examples.json | Constructed classroom examples with feature contributions |
| outputs/top_features.csv | Strong positive and negative weights. Each word or character feature has a prefix |
| outputs/validation.png and test.png | Validation comparison, confusion matrix and ROC curve |
| outputs/sentiment.joblib | Fitted vectorizers and linear weights. Only load trusted joblib files |
| docs/ | Report, A4 poster, task assignment page and both presentations |

## Reference results

The original 40,000 rows yield 39,008 comparison keys. The stratified partitions have 27,305 training, 5,851 validation and 5,852 test rows. Fit the feature transformations exclusively on training data during selection. Choose the model by validation macro-F1, then learn fresh features and weights on the combined training and validation set. The final logistic model has C = 2 and 113,566 features.

| Evaluation | N | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Held-out test, majority rule | 5,852 | 50.26% | 0.3345 |
| Held-out test, logistic regression | 5,852 | 82.84% | 0.8283 |
| External regional binary check, majority rule | 2,070 | 75.02% | 0.4287 |
| External regional binary check, logistic regression | 2,070 | 79.08% | 0.7389 |

The external “egypt” dialect label includes Egypt and Sudan. No external text enters training. Neutral tweets are out of scope. Neither dialect membership nor sarcasm is a model input. The ArSarcasm-v2 evaluation is a custom transfer test. The code does not reproduce its original shared-task score.

## Submission materials

- The report has a fillable cover and task page. The DOCX is an editable alternative. For Arabic names use the Word version if the PDF viewer lacks Arabic form support. Re-export after editing and update the PDF inside the ZIP.
- The A4 poster is a single printable page. Poster_and_Assignment.pdf includes the task page as a second A4 sheet. Task_Assignment.pdf is a spare fillable copy.
- Project_Presentation.pptx covers the main experiment. PA_I_Free_Topic.pptx covers the separate theory topic with a worked example. Both include an editable contribution table as the last slide.
- Before submission, enter each student's name, ID, section, real work, share and actual date. Obtain all signatures. Two-person teams can leave the third row blank. Ensure the shares add to 100% and include the completed record with every submission. Print and bind the final report. Use the updated files in the electronic ZIP.

## Limits and responsible use

The files contain historical social-media language that may be sensitive or offensive. Avoid identifying individual authors. Display anonymized examples in class. Predictions can fail with sarcasm, negation, mixed opinions, spelling changes or unfamiliar topics. Latin-script Arabic and emoji are outside the feature representation. The demo abstains on input with no matching features. Both evaluation sets had zero such inputs. The positive score is a model estimate. Avoid using it for decisions about people.
