# Purchase Value Prediction from Multi-Session Customer Behavior

This project predicts session-level `purchaseValue` from anonymized commerce-session data. The competition task is evaluated with `R^2`, so the goal is not just to detect whether a customer will buy, but to estimate how much value a session is likely to generate.

## Project Story

Every online session leaves behind signals of intent:
- how deeply a user browsed
- whether they returned
- which marketing channel brought them in
- what device they used
- where they came from

Most sessions never convert. A much smaller group creates the majority of revenue. This project turns those behavioral clues into a regression pipeline that estimates purchase potential before the transaction is complete.

## Objective

- Predict `purchaseValue` for every row in the test set
- Optimize performance against the competition metric: `r2_score`
- Build a readable notebook that explains both the data story and the modeling decisions

## Dataset Overview

The dataset contains session-level features grouped into four broad themes:

- Behavior and engagement: `totalHits`, `pageViews`, `sessionNumber`, `totals.bounces`, `totals.visits`, `new_visits`
- Acquisition and marketing: `trafficSource`, `trafficSource.medium`, `trafficSource.keyword`, campaign and ad-click fields
- Device and technical context: `deviceType`, `browser`, `os`, `device.language`, screen and browser specifications
- Geography: `locationCountry`, `geoNetwork.continent`, `geoNetwork.subContinent`, `geoNetwork.city`, `geoCluster`

Target:

- `purchaseValue`: amount spent during the session

## Notebook Narrative

The main notebook, [engage_notebook_main.ipynb](./engage_notebook_main.ipynb), is structured as a full project story:

1. Environment setup
2. Data loading
3. Exploratory analysis of purchase behavior
4. Data cleaning and feature engineering
5. Model training and evaluation
6. Submission generation and practical impact

The notebook now emphasizes presentation as well as modeling:

- clear sectioning
- business-facing takeaways after key analyses
- smoother transitions between EDA, preprocessing, and modeling
- a stronger closing section on practical impact

## Approach Summary

### 1. Exploratory Data Analysis

The EDA focuses on the central question: what does a high-value session look like?

Key patterns observed:

- purchase values are heavily imbalanced, with many zero-value sessions
- engagement variables such as `pageViews`, `totalHits`, and `sessionNumber` carry useful signal
- traffic source, medium, device type, and geography all show meaningful differences in conversion behavior
- revenue behaves like a long-tail metric, with rare but important high-value sessions

### 2. Data Preparation

The preprocessing steps include:

- dropping columns with extreme missingness
- filling important null values with stable defaults
- standardizing placeholder labels such as `not available in demo dataset`
- consolidating rare categories in high-cardinality fields

### 3. Feature Engineering

The notebook engineers features that move beyond raw counts, including:

- historical user purchase tendency via `useravgPurchase`
- session recurrence features
- browser-level conversion ratios
- cyclical time features
- engagement ratios and interaction terms
- combined device and channel features

### 4. Modeling

Two models are highlighted in the notebook:

- `LinearRegression` as a baseline
- `XGBRegressor` as the final model

The final XGBoost pipeline is the strongest model in the notebook and reaches a holdout `R^2` of about `0.893`.

## Results

- Final model: `XGBRegressor`
- Holdout performance: `R^2 ~ 0.893`
- Baseline comparison: linear regression performs much lower, showing that the problem is strongly nonlinear

## Potential Business Impact

This project is competition-focused, but its value extends beyond leaderboard performance.

With a strong session-level purchase prediction model, teams could:

- prioritize high-intent users earlier in the funnel
- improve remarketing timing for returning visitors
- compare traffic sources by expected revenue, not just raw conversion counts
- estimate revenue potential before checkout is completed
- allocate budget toward channels that drive higher-value sessions

In short, the project helps translate anonymous browsing behavior into a more actionable view of commercial intent.

## Repository Structure

```text
.
|-- engage_notebook_main.ipynb
|-- train_data.csv
|-- test_data.csv
|-- sample_submission.csv
|-- README.md
|-- requirements.txt
`-- .gitignore
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Then open the notebook in Jupyter or VS Code. The data-loading cell uses relative paths, so the CSV files should stay in the project root beside the notebook.

## Submission Format

The final output file should follow this structure:

```text
id,purchaseValue
0,0
1,0
2,10990000
4,36500
5,0
```

## Future Improvements

- move target encoding fully inside a validation-safe pipeline
- evaluate LightGBM and CatBoost as additional nonlinear baselines
- explore log-transformed targets or two-stage modeling for zero vs non-zero sessions
- add feature-importance reporting for clearer business interpretation

## License and Data Note

The dataset is subject to the competition rules and should be used in line with the associated license and participation terms.
