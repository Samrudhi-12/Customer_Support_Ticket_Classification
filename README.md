# Customer Support Ticket Classification
**Samrudhi Katariya | Natural Language Processing & Supervised Machine Learning**

A local, end-to-end text classifier for suggesting support queues from fictional English e-commerce complaints in an Indian business context. It covers Payments, Delivery, Refunds/Returns, Technical Issues and Account Support. It does not actually contact customers, initiate refunds or route live tickets.

## Dataset and methodology
- 225 manually authored fictional messages across 75 issue families; 3 related examples per family. No real customer data.
- Group-aware holdout: 180 training messages, 45 test messages, no shared scenario families.
- Word and character TF-IDF in model pipelines, four-fold stratified group cross-validation.
- Compare majority-class baseline, Multinomial Naive Bayes and Logistic Regression; select using training macro F1.
- Held-out evaluation, confusion matrix, error analysis, ten extra stress examples, and a manual review option.

## Recorded results
| Metric | Value |
| --- | --- |
| Selected model | Logistic Regression |
| Training CV macro F1 | 0.876 |
| Held-out accuracy | 95.56% (43/45) |
| Held-out macro F1 | 0.955 |
| Extra stress set accuracy | 90% (9/10) |
| Illustrative automatic suggestion coverage | 66.67% (30/45) |
| Accuracy on accepted tickets | 100% (30/30) |

These scores are limited to the small, authored benchmark. They are not evidence of real-world accuracy. The 0.55 review threshold is illustrative and not calibrated or selected on independent real data.

## Run locally in PyCharm / JupyterLab
Open this folder and run:
```powershell
python -m pip install -r requirements.txt
python -m jupyterlab
```
Open Customer_Support_Ticket_Classification.ipynb and choose Run > Run All Cells. The notebook includes recorded outputs from a successful execution. The CLI can also retrain the selected model and classify a new message:
```powershell
python classifier.py "My UPI payment failed but my account was debited."
python -m unittest discover -s tests -v
```

## Files
- Executed notebook and explanatory cells.
- classifier.py: group split, feature extraction, model comparison and CLI.
- data/: original scenario text, synthetic CSV, additional stress examples, dataset provenance.
- results/: cross-validation metrics, held-out predictions, stress predictions and summary.
- tests/: automated checks for splitting, predictions and unknown input handling.

## Limits
English only; one label per ticket; generated/synthetic examples are not independently representative. Mixed intents and unusual wording can be misclassified. Model scores are not calibrated probabilities. Deployment would require real consented and de-identified text, independent validation, multi-intent handling and human review. No website or deployment is required.
