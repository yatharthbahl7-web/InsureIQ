# InsureIQ

InsureIQ compares two linear regression pipelines for estimating medical charges. The [analysis notebook](notebooks/insurance_analysis.ipynb) covers exploratory analysis, feature engineering, model training, and evaluation.

## Notebook workflow

1. **Inspect and clean.** Review column types, summary statistics, and missing values, then remove duplicate rows.
2. **Explore charge patterns.** Use distributions, scatter plots, and a correlation heatmap to examine how charges vary with age, BMI, and smoking status.
3. **Prepare the model inputs.** Encode smoking status as 0 or 1, set charges as the target, and split the records into 80% training and 20% testing with a random seed of 42. Both pipelines one-hot encode sex and region.
4. **Fit and compare two models.** Fit a baseline using the original predictors and an enhanced model that adds age squared and a BMI × smoking interaction. Compare held-out error metrics and actual-versus-predicted plots.
5. **Export the enhanced pipeline.** Save the fitted feature transformations, preprocessing, and regression together with Joblib.

## Architecture

```mermaid
flowchart TD
    subgraph Notebook["Analysis notebook"]
        Inspect["Inspect records and remove duplicates"]
        Explore["Explore distributions and charge patterns"]
        Prepare["Select predictors and target<br/>Encode smoking status"]
        Split["Split into training and held-out test sets"]
        Baseline["Baseline pipeline<br/>One-hot encoding and linear regression"]
        Enhanced["Enhanced pipeline<br/>Add age squared and BMI × smoking<br/>One-hot encoding and linear regression"]
        Evaluate["Compare test predictions<br/>R², MAE, RMSE and diagnostic plots"]
        Inspect --> Explore --> Prepare --> Split
        Split -->|Fit on training set| Baseline
        Split -->|Fit on training set| Enhanced
        Baseline -->|Predict on test set| Evaluate
        Enhanced -->|Predict on test set| Evaluate
    end

    Evaluate -->|Export enhanced pipeline| Model[("Joblib model")]
    Model --> App["Streamlit estimator"]
```

## Held-out results

| Model | R² | MAE | RMSE |
| --- | ---: | ---: | ---: |
| Baseline linear regression | 0.807 | $4,177 | $5,956 |
| Enhanced linear regression | **0.874** | **$3,068** | **$4,811** |

The enhanced model reduced mean absolute error by **$1,109** on the same test split.

## Run the notebook

With Python 3.12, install the notebook dependencies and run [`insurance_analysis.ipynb`](notebooks/insurance_analysis.ipynb) from the repository root or the `notebooks/` directory. The final cell writes the fitted pipeline to `models/insurance_model.joblib`.

```shell
python -m pip install -r requirements-notebook.txt
```

## Streamlit demo

Calculate BMI from height and weight, estimate charges, or explore charge patterns with interactive filters. [Open the live app](https://insureiq-yb.streamlit.app/)
