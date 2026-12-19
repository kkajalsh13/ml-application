# Insurance Charges Predictor

A machine learning web app that predicts estimated medical insurance charges using a Linear Regression model served with Streamlit.

## Project Structure

```text
ml-project/
├── app.py                  # Streamlit web application
├── data/
│   └── insurance.csv       # Insurance dataset (1,338 rows)
├── model/
│   ├── insurance.pkl       # Trained Linear Regression model
│   └── model.py            # Model training script
└── README.md
```

## Dataset

`data/insurance.csv` contains 1,338 records with the following columns:

| Feature | Type | Values / Range | Description |
| --- | --- | --- | --- |
| `age` | Integer | 18 – 64 | Age of the primary beneficiary |
| `sex` | Categorical | `female`, `male` | Biological sex |
| `bmi` | Float | 15.96 – 53.13 | Body Mass Index |
| `children` | Integer | 0 – 5 | Number of dependents covered |
| `smoker` | Categorical | `no`, `yes` | Smoking status |
| `region` | Categorical | `northeast`, `northwest`, `southeast`, `southwest` | Residential region in the US |
| `charges` | Float | Target | Individual medical insurance charges |

## Model Details

- **Algorithm:** `LinearRegression` (`scikit-learn`)
- **Encoding:** One-hot encoding with `pd.get_dummies(df, drop_first=True)`, producing the features:
  `age`, `bmi`, `children`, `sex_male`, `smoker_yes`, `region_northwest`, `region_southeast`, `region_southwest`
- **Train/Test Split:** 80% training / 20% testing (`random_state=42`)
- **Evaluation Metric:** R² score (`r2_score`), printed during training
- **Artifact:** Saved to `model/insurance.pkl` using `pickle`

## Installation

Install the required Python packages:

```bash
pip install streamlit pandas scikit-learn
```

## Usage

### 1. Run the Streamlit App

From the project root directory:

```bash
streamlit run app.py
```

Enter **Age** (18–100), **BMI** (10.00–60.00), **Children** (0–10), **Sex**, **Smoker**, and **Region**, then click **Predict** to view the estimated insurance charges.

### 2. Retrain the Model (Optional)

`model/model.py` uses relative paths (`../data/insurance.csv` and `../model/insurance.pkl`), so run it from inside the `model/` directory:

```bash
cd model
python3 model.py
```

This prints the R² score on the test set and overwrites `model/insurance.pkl`.
