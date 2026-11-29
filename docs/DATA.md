# Dataset Specification

## Overview

The dataset used in AuditLens is the Sparkov synthetic credit card fraud dataset (`kartik2112/fraud-detection` from Kaggle). The data was generated using the open-source Sparkov Data Generation tool by Brandon Harris.

This dataset is entirely synthetic. No genuine cardholder records or real banking transactions are contained in these files.

## Files and Record Counts

### Raw Files

| File | Rows | Columns | Start Timestamp | End Timestamp | Fraud Records | Fraud Rate |
|---|---|---|---|---|---|---|
| `data/raw/fraudTrain.csv` | 1,296,675 | 23 | 2019-01-01 00:00:18 | 2020-06-21 12:13:37 | 7,506 | 0.5789% |
| `data/raw/fraudTest.csv` | 555,719 | 23 | 2020-06-21 12:14:25 | 2020-12-31 23:59:34 | 2,145 | 0.3860% |

Total transactions across both files: 1,852,394.

### Splits by Time

Splits are strictly chronological without shuffling across time:

| Split | Source | Rows | Percentage of Train File | Start Timestamp | End Timestamp | Fraud Records | Fraud Rate |
|---|---|---|---|---|---|---|---|
| Train | Early 80% of `fraudTrain.csv` | 1,037,340 | 80.0% | 2019-01-01 00:00:18 | 2020-03-06 07:15:17 | 5,968 | 0.5753% |
| Validation | Late 20% of `fraudTrain.csv` | 259,335 | 20.0% | 2020-03-06 07:16:43 | 2020-06-21 12:13:37 | 1,538 | 0.5931% |
| Test | Full `fraudTest.csv` | 555,719 | N/A (held-out test) | 2020-06-21 12:14:25 | 2020-12-31 23:59:34 | 2,145 | 0.3860% |

## Raw Schema

The raw dataset contains 23 columns:
1. `Unnamed: 0`: Original row index
2. `trans_date_trans_time`: Timestamp of transaction
3. `cc_num`: Credit card account number
4. `merchant`: Merchant identifier
5. `category`: Transaction expense category
6. `amt`: Transaction amount in USD
7. `first`: Cardholder first name
8. `last`: Cardholder surname
9. `gender`: Cardholder gender (M / F)
10. `street`: Cardholder residential address
11. `city`: Cardholder city
12. `state`: Cardholder state abbreviation
13. `zip`: Cardholder postal code
14. `lat`: Cardholder home latitude
15. `long`: Cardholder home longitude
16. `city_pop`: Population of cardholder city
17. `job`: Cardholder occupation
18. `dob`: Cardholder date of birth
19. `trans_num`: Unique transaction identifier string
20. `unix_time`: Transaction timestamp as UNIX epoch seconds
21. `merch_lat`: Merchant latitude
22. `merch_long`: Merchant longitude
23. `is_fraud`: Ground truth target flag (0 = normal, 1 = fraudulent)

## Prohibited Identifier Columns

Per specification, the following identifier columns are strictly excluded from feature inputs:
- `cc_num`
- `trans_num`
- `first`
- `last`
- `street`
- `Unnamed: 0` (row index)

Features rely on causal behavioral metrics, transaction characteristics, and spatio-temporal distances computed forward in time without lookahead leakage.

