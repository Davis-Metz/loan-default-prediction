# loan-default-prediction

**Question:** Which Lending Club loans are likely to default, and what approval cutoff maximizes profit?

**Result:** Logistic regression and random forest both reached ~0.71 ROC-AUC on held-out 2015-2016 loans. Approving only loans with predicted default risk below 20% (74% of applicants) produced $298M in realized profit, versus $133M from approving every loan.

## Data
Lending Club accepted loans, 2007-2018 ([Kaggle](https://www.kaggle.com/wordsforthewise/lending-club)). I kept only loans with a final outcome (Fully Paid or Charged Off). The test set has 668,258 loans with a 21.5% default rate.

## What I did
- Used only information available when the loan was issued, to avoid data leakage
- Trained on a 100,000-loan sample from 2014 and earlier, and tested on 2015-2016 loans (time-based split)
- Compared logistic regression with a random forest using ROC-AUC
- Scored approval cutoffs using realized profit (cash received minus amount lent)

## Results
| Model | ROC-AUC |
|---|---|
| Logistic Regression | 0.709 |
| Random Forest | 0.708 |

![Profit vs cutoff](<img width="640" height="480" alt="Figure_1" src="https://github.com/user-attachments/assets/8410b0e5-0c8d-494f-b6a6-861fac517ad8" />)

The two models performed almost identically, so the simpler logistic regression is the better choice here: it matches the random forest and is easier to explain. Profit peaks at a cutoff of 0.20 and then declines as higher-risk loans are approved. Rejecting the riskiest 26% of applicants more than doubled profit compared with approving everyone.

## Limitations
- The best cutoff was chosen on the same test set it was scored on, which flatters the result. A stricter approach would pick it on a separate validation year.
- Only completed loans are included, so recent 60-month loans are underrepresented.
- Profit ignores servicing costs, the cost of capital, and the timing of cash flows.
- Interest rate is a feature, and Lending Club set it using its own risk assessment, so part of the model's signal reflects Lending Club's judgment.
- Only 7 features were used, which may explain why the random forest gained nothing over logistic regression.

## Next steps
- Choose the cutoff on a validation year, then test on later years
- Rerun without interest rate to measure how much it drives performance
- Add more features and tune the random forest

## Run it
Python 3, pandas, scikit-learn, matplotlib. Download the dataset from Kaggle, set `PATH` in `simple_credit_risk.py`, and run it.
