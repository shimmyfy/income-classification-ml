# Who Earns Over $50K? A Census Income Targeting Model

Can 14 census fields tell a marketer who to call? Mostly, yes. A tuned Gradient Boosting model finds **79% of high earners** at a **0.929 ROC AUC**.

![Threshold selection](images/threshold_cost.png)

## Result
| | Default threshold (0.50) | Selected threshold (0.35) |
|---|---|---|
| ROC AUC | 0.929 | 0.929 |
| Recall | 66.3% | **79.2%** |
| Precision | 78.4% | 68.3% |
| F1 | 0.719 | 0.733 |

Precision of 68.3% is still 2.8 times the 24.1% base rate. Per 1,000 prospects, the model flags 279 and reaches 191 true high earners.

## The question
Which people earn more than $50K a year? The use case is low cost targeting, such as a premium product mailing. Missing a high earner costs more than one wasted letter. So the model leans towards recall.

## What I did
1. **Explored the data.** 32,561 records, 14 predictors and a 76/24 class imbalance. I profiled missing values, `?` placeholders, skew and correlations. I then looked at how income moves with marital status, occupation, education, age, hours and gender.
2. **Built a leak free pipeline.** Everything is fitted on training data only. Median imputation and scaling for numbers. A custom transformer keeps each high cardinality category's top 5 values and groups the rest as `Other`. That cut 105 features to 49. Then most frequent imputation and one hot encoding on a stratified 80/20 split.
3. **Compared 5 models.** Logistic Regression, Decision Tree, Random Forest, Gradient Boosting and a Soft Voting Ensemble. I picked the winner on 5 fold cross validated ROC AUC, not on test scores. Gradient Boosting won at 0.921.
4. **Checked every model properly.** Accuracy, precision, recall, F1, ROC AUC, confusion matrices, ROC curves and the train to test gap. Random Forest looked strong but overfit badly, with a 0.14 gap.
5. **Asked what drives income.** Impurity importance, permutation importance and logistic regression coefficients. Marital status, capital gains, education and age lead. Impurity importance also overrated the census sampling weight `fnlwgt`. Permutation importance showed it barely matters.
6. **Tuned and set the threshold.** `GridSearchCV` lifted test F1 from 0.692 to 0.719 and ROC AUC to 0.929. I chose the 0.35 threshold from out of fold training predictions under an assumed 2:1 cost ratio. The test set was only used to confirm it.
7. **Made the call.** Deploy the tuned model at 0.35 for low cost targeting. Swap in real campaign costs first.

![ROC curves](images/roc_curves.png)

## Limits I would flag to a client
1. **Fairness.** Gender and race are in the data. A fairness audit must come before any real use.
2. **Never for credit, hiring or pricing.** A false positive there can hurt a person.
3. **Old data.** The census extract is from 1994.
4. **The 2:1 cost ratio is an assumption.** At 1:1 the best threshold is 0.50. At 5:1 it is 0.15.
5. **Grouping by frequency loses meaning.** `Other` in education mixes Doctorate with Preschool.

## How to run it
1. Download the Adult dataset from the [UCI Machine Learning Repository](https://doi.org/10.24432/C5XW20) and save it as `Adult Census Income Dataset.csv` next to the notebook.
2. Install the packages: `pip install -r requirements.txt`
3. Open `income_classification.ipynb` in Jupyter and run all cells. The grid search takes about 3 minutes.

## What I would do next
Widen the grid. Retrain without `fnlwgt` and `education`. Replace the assumed costs with real ones. Run the fairness audit by gender and race.

**Stack:** Python, pandas, NumPy, scikit learn, matplotlib, seaborn

*Built for BUSA8001 Predictive Analytics at Macquarie University. GenAI was used only to polish markdown and proofread.*
