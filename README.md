# InsureIQ

InsureIQ is a two-page Streamlit app that estimates medical charges using a scikit-learn regression model and lets you explore observed charges in the underlying dataset.

**[Open the live app](https://insureiq-yb.streamlit.app/)**

| Page | What you can do |
| --- | --- |
| **Cost Estimator** | Enter a profile and calculate BMI from height and weight in metric or US customary units, or enter BMI directly. See the estimated charges and how they vary with BMI. |
| **Data Explorer** | Filter records by age, region, and smoking status. Compare mean and median charges, browse regional medians, and inspect the filtered records. |

## Architecture

```mermaid
flowchart LR
    Browser["Web browser"]
    Data[("Insurance CSV")]

    subgraph App["Streamlit application"]
        Estimator["Cost Estimator"]
        BMI["BMI calculation and validation"]
        Model["Saved scikit-learn pipeline"]
        Estimate["Charge estimate and BMI chart"]
        Explorer["Data Explorer"]
        Charts["Filtered records and charts"]

        Estimator --> BMI --> Model --> Estimate
        Explorer --> Charts
    end

    subgraph Training["Offline training"]
        Notebook["Analysis notebook"]
        Artifact[("Joblib model")]
        Notebook -->|Fits and exports| Artifact
    end

    Browser --> Estimator
    Browser --> Explorer
    Data -->|Dataset median and BMI bounds| Estimator
    Data --> Explorer
    Data --> Notebook
    Artifact -->|Loaded at runtime| Model
```

The notebook removes duplicates and trains a baseline and an enhanced linear regression on an 80/20 split with random seed 42. The enhanced pipeline adds age squared and a BMI × smoking interaction and one-hot encodes sex and region. Streamlit loads the fitted pipeline and CSV at runtime.

## Model performance

| Model | Test R² | Test MAE | Test RMSE |
| --- | ---: | ---: | ---: |
| Baseline linear regression | 0.807 | $4,177 | $5,956 |
| Enhanced linear regression | 0.874 | $3,068 | $4,811 |

Metrics come from the notebook's held-out test split. The bundled CSV has 1,337 unique records from the [Medical Cost Personal dataset associated with *Machine Learning with R*](https://github.com/stedy/Machine-Learning-with-R-datasets/blob/master/insurance.csv). Estimates are for educational exploration. Individual charges can differ substantially, and the app limits predictions to BMI values observed in the dataset.

## Run locally

Use Python 3.12. From the repository root, run the commands below in a virtual environment.

```shell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). For a quick check, select **Enter BMI** and use age 35, BMI 27.50, female, no children, nonsmoker, and Northeast. The expected estimate is **$5,873**.

## Reproduce the model

Install `requirements-notebook.txt` and run [the analysis notebook](notebooks/insurance_analysis.ipynb) from the project root or the `notebooks/` directory. The final cell writes the trained pipeline to `models/insurance_model.joblib`.

## Repository layout

```text
app.py                        Streamlit entry point and page navigation
feature_engineering.py        Feature transformation shared by training and inference
.streamlit/config.toml        Streamlit theme
data/                         Input dataset
models/                       Trained pipeline
notebooks/                    Exploration, evaluation, and training
requirements.txt              Cloud and local app dependencies
requirements-notebook.txt     Additional analysis dependencies
```

## Deployment

On [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), select the `main` branch, `app.py` as the main file, and Python 3.12. The app uses the files in this repository and needs no deployment secrets.
