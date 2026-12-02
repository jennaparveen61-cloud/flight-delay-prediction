# Flight Delay Prediction

**Author:** Jenna Parveen  
**Project type:** Data Science / Machine Learning  
**Tools:** Python, Pandas, NumPy, Matplotlib, Scikit-learn, Jupyter Notebook

## Project overview

This project explores whether a US domestic flight will arrive more than 15 minutes late, using information that is available before the flight departs.

The notebook follows an end-to-end beginner data science workflow: loading and inspecting data, analysing missing values, cleaning records, exploratory data analysis (EDA), feature preparation, model training, and model evaluation.

## Problem statement

Flight delays affect passengers, airline operations, crew scheduling, airport resources, and connections. The goal of this project is to build and evaluate classification models that predict whether a flight's arrival delay exceeds 15 minutes.

- `DELAYED = 1`: arrival delay is greater than 15 minutes.
- `DELAYED = 0`: arrival delay is 15 minutes or less.

This is a binary classification problem.

## Dataset

The notebook is designed for the **2015 US flight-delay dataset** and reads a CSV file named `flights.csv`.

The raw dataset is large, so the notebook selects the required columns, removes cancelled and diverted flights and records without an arrival delay, and then takes a reproducible random sample of up to 100,000 flights.

**Important:** `flights.csv` is not included in this repository. Add the official dataset source and download instructions here before publishing the repository. Check the dataset's licence and terms before redistributing it. Place the downloaded file beside the notebook, or update the file path in the notebook.

## Workflow

1. **Load and inspect data** – inspect the dataset's shape, columns, and data types.
2. **Missing-value analysis** – examine missing-value counts and percentages.
3. **Clean data and define the target** – remove cancelled/diverted flights and rows without `ARRIVAL_DELAY`; create `DELAYED`; derive scheduled departure hour from `SCHEDULED_DEPARTURE`.
4. **Exploratory data analysis** – compare delay rates by airline, scheduled departure hour, month, and day of week.
5. **Prepare features and split data** – use airline, month, day of week, departure hour, and distance; one-hot encode airline; split into training and test sets using a stratified 80/20 split.
6. **Train models** – compare a most-frequent baseline, Logistic Regression, Random Forest, and class-weighted Random Forest.
7. **Evaluate models** – compare accuracy, precision, recall, F1-score, ROC AUC, classification reports, and a confusion matrix.
8. **Inspect feature importance** – examine Random Forest feature importances.
9. **Summarise findings and limitations** – interpret results and document limitations.

## Models

- **DummyClassifier (most frequent):** baseline that always predicts the most common class.
- **Logistic Regression:** a linear classification model used as an interpretable benchmark. The notebook uses feature scaling in a pipeline.
- **Random Forest:** an ensemble of decision trees.
- **Balanced Random Forest:** a Random Forest using `class_weight="balanced_subsample"` to give additional weight to the less frequent class.

## Evaluation approach

The data is imbalanced: most flights are not delayed. Therefore, accuracy alone can be misleading. The project also reports precision, recall, F1-score, and ROC AUC, with particular attention to the delayed-flight class.

### Results from the saved notebook run

The notebook's saved outputs report:

- 5,819,079 raw rows; 5,714,008 remained after removing cancelled, diverted, and missing-arrival-delay records.
- 100,000-flight sample; 17.8% delayed and 82.2% on time.
- Training set: 80,000 rows; test set: 20,000 rows.

| Model | Accuracy | Precision (delayed) | Recall (delayed) | F1 (delayed) | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Most-frequent baseline | 82.2% | 0.0% | 0.0% | 0.000 | 0.500 |
| Logistic Regression | 82.2% | 0.0% | 0.0% | 0.000 | 0.617 |
| Random Forest | 82.2% | 0.0% | 0.0% | 0.000 | 0.647 |
| Balanced Random Forest | 62.6% | 25.6% | 57.8% | 0.355 | 0.646 |

The Balanced Random Forest had the highest F1-score for delayed flights and identified 57.8% of actual delayed flights, but its precision was 25.6% and its overall accuracy was lower. This illustrates the trade-off: it catches more delays but also produces more false alarms. The first three models predicted no delayed flights at the default classification threshold, so their 82.2% accuracy is misleading.

The saved EDA outputs report the highest delay rates as: airline NK (28.5%), scheduled departure hour 18 (25.7%), month 6 / June (22.7%), and day 4 / Thursday (19.7%). These are sample-level associations, not causes or guarantees for future flights.

Re-run the notebook before publishing and confirm that these outputs still match your final version.

## Leakage prevention

Only features intended to be known before departure are used as model inputs:

- `AIRLINE`
- `MONTH`
- `DAY_OF_WEEK`
- `HOUR`
- `DISTANCE`

Post-event information such as `DEPARTURE_DELAY`, `ARRIVAL_DELAY`, and delay-reason columns is excluded from the feature set to avoid data leakage.

## How to run the project

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/flight-delay-prediction.git
cd flight-delay-prediction
```

### 2. Install dependencies

```bash
pip install pandas numpy matplotlib scikit-learn jupyter
```

### 3. Add the dataset

Download the 2015 US flight-delay CSV from the dataset source you cite above. Put the file named `flights.csv` in the same folder as the notebook.

### 4. Launch Jupyter

```bash
jupyter notebook
```

Open `Flight_Delay_Prediction.ipynb` and run the cells from top to bottom.

## Repository structure

```text
flight-delay-prediction/
├── Flight_Delay_Prediction.ipynb
├── README.md
├── .gitignore
└── flights.csv   # local dataset; do not upload unless its licence permits it
```

## Limitations

- The dataset is from 2015, so the patterns may not represent current airline operations.
- Only pre-departure features are used. Weather, air traffic, aircraft rotation, and other operational factors are not included.
- Origin and destination airports are not included as model features.
- EDA patterns show associations, not proof of causation.
- Predictions are based on a sampled dataset and should not be treated as operational airline advice.

## Future improvements

- Add weather, airport, route, and aircraft-related features where reliable pre-departure data is available.
- Tune classification thresholds and model hyperparameters using cross-validation.
- Explore calibrated probabilities and more detailed error analysis.
- Build a separate regression model to estimate arrival-delay minutes, if a suitable target and leakage-safe features are available.

## Contact

Add your professional email or LinkedIn profile here if you want recruiters to contact you.
