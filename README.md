# InsureIQ

InsureIQ is an applied regression project that estimates medical charges using six inputs. The [analysis notebook](notebooks/insurance_analysis.ipynb) compares a baseline with an enhanced model, then exports the fitted pipeline for an interactive Streamlit demo. [Open the live app](https://insureiq-yb.streamlit.app/)

## Notebook walkthrough

| Stage | What the notebook does |
| --- | --- |
| Data preparation | Inspects column types, summary statistics, and missing values, then removes duplicate rows. |
| Exploratory analysis | Uses histograms, scatter plots, and a correlation heatmap to examine charge patterns. BMI bands are used for exploration. |
| Train/test split | Uses age, sex, BMI, number of children, smoking status, and region as inputs. The target is charges in USD. The notebook uses an 80/20 split with random seed 42. |
| Baseline pipeline | One-hot encodes sex and region, passes through the numeric inputs, and fits multiple linear regression. Smoking status is encoded as `no = 0` and `yes = 1`. |
| Enhanced pipeline | Uses age squared and a BMI × smoking interaction. Smoking status enters this model through the interaction. The pipeline applies feature engineering before column preprocessing and regression. |
| Evaluation and export | Compares held-out metrics and actual-versus-predicted plots, then saves the enhanced pipeline with Joblib. |

## Project Architecture

```mermaid
flowchart TD
    A[Medical Insurance Dataset] --> B[Data Cleaning and Validation]
    B --> C[Exploratory Data Analysis]
    C --> D[Train-Test Split]

    D --> E[Baseline Pipeline]
    D --> F[Enhanced Pipeline]

    E --> G[ColumnTransformer]
    G --> H[Multiple Linear Regression]

    F --> I[Feature Engineering]
    I --> J[ColumnTransformer]
    J --> K[Multiple Linear Regression]

    H --> L[Model Evaluation and Comparison]
    K --> L

    L --> M[Select Enhanced Model]
    M --> N[Joblib Model Persistence]

    N --> O[Streamlit Application]
    A --> O

    O --> P[Medical Cost Predictor]
    O --> Q[Interactive Analytics]

    P --> R[User Inputs and BMI Calculation]
    R --> S[Medical Charge Prediction]

    Q --> T[Dynamic Filters and Visualizations]
```

## Held-out results

Both models were evaluated on the same test split.

| Model | Test R² | Test MAE | Test RMSE |
| --- | ---: | ---: | ---: |
| Baseline multiple linear regression | 0.807 | $4,177 | $5,956 |
| Enhanced multiple linear regression | **0.874** | **$3,068** | **$4,811** |

The enhanced model lowered mean absolute error by **$1,109**, a **26.5% reduction** on the held-out split.

## Project Structure

```text
InsureIQ/
├── .streamlit/
│   └── config.toml
├── data/
│   └── insurance 3.csv
├── notebooks/
│   └── insurance_analysis.ipynb
├── models/
│   └── insurance_model.joblib
├── feature_engineering.py
├── app.py
├── requirements.txt
├── requirements-notebook.txt
├── .gitignore
└── README.md
```

## Run locally

Use Python 3.12 and run these commands from the repository root in a virtual environment.

```shell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

To reproduce the analysis, install `requirements-notebook.txt` and run the notebook from the repository root or the `notebooks/` directory. Running all cells writes the enhanced pipeline to `models/insurance_model.joblib`.

## Streamlit demo

The **Cost Estimator** calculates BMI from height and weight or accepts BMI directly. The **Data Explorer** filters observed charges by age, region, and smoking status. Predictions are educational medical charge estimates and should never be used as insurance quotes.
