# Loan Default Prediction

Predicting which LendingClub borrowers will not pay back their loan, using 9,578 loans from 2007-2010.

**Main finding:** a random forest with 85% accuracy was useless, because approving everyone scores the same. After handling the class imbalance, the model catches **59% of bad loans instead of 3%**.

![Bad loans caught](images/bad_loans_caught.png)

## Results on the test set (2,874 loans, 443 bad)

| Model | Accuracy | Bad loans caught | ROC-AUC |
|---|---|---|---|
| Approve everyone | 84.6% | 0% | 0.500 |
| Decision tree | 72.4% | 24% | 0.527 |
| Random forest, default | 84.6% | 3% | 0.650 |
| **Logistic regression, balanced** | 63.0% | **59%** | **0.669** |
| Random forest, balanced and tuned | 70.0% | 46% | 0.659 |

The trade-off: the chosen model also flags 882 loans that were actually paid. It is most useful for ranking loans by risk. In the safest fifth about 6% went bad, in the riskiest fifth about 29%.

![Risk groups](images/risk_groups.png)

## What I did

- Explored default rates by loan purpose and credit score
- Compared every model with an "approve everyone" baseline
- Used class weights for the imbalance (16% bad loans)
- Tuned and chose the model with 5-fold cross-validation on the training data only

## Limits

A ROC-AUC of 0.67 is modest, and the loans are old. This is a learning project, not a tool for real lending decisions.

## Run it yourself

```bash
pip install -r requirements.txt
jupyter notebook loan_default_prediction.ipynb
```

Data: public LendingClub loans (2007-2010), as provided with the course.

## About

I started this as an exercise in the Udemy *Python for Data Science and Machine Learning Bootcamp*, then extended it: a baseline, class weights, cross-validation, risk groups and an honest look at the trade-offs.

**Ahmad Asad**, AI student at Nanchang University
