# Function Name Predictor (AI System)

## Overview
This project builds a lightweight AI system that predicts function names based on structured metadata inputs such as:
- Number of parameters
- Parameter types
- Operation type

The system demonstrates an end-to-end machine learning pipeline from data generation to inference.

---

## Project Structure

```
function_name_predictor/
│
├── api/                # API for serving predictions (optional)
├── data/               # Generated dataset
│   └── dataset.csv
├── models/             # Saved trained model
├── notebooks/          # (Optional) experimentation
├── src/                # Core source code
│   ├── dataset.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── inference.py
├── requirements.txt
├── README.md
```

---

## Workflow

### 1. Dataset Creation
Synthetic dataset was generated using predefined logic:
- Function names like: `add_numbers`, `sort_list`, `search_element`
- Metadata includes:
  - Number of parameters
  - Parameter types
  - Operation type

## Dataset

The dataset used in this project is generated programmatically.

You can download the dataset here:
https://your-google-drive-link

The dataset contains:
- Number of parameters
- Parameter types
- Return type
- Operation type
- Function name (target)
---

### 2. Data Preprocessing
- Converted categorical data into numerical format
- Used:
  - OneHotEncoder
  - MultiLabelBinarizer
- Prepared feature matrix and target labels

---

### 3. Model Training
- Model used: **XGBoost Classifier**
- Split dataset into train/test
- Trained model and saved using `pickle`

---

### 4. Evaluation
- Used classification metrics
- Model predicts correct function names based on metadata

---

### 5. Inference
- Takes new input metadata
- Applies same preprocessing
- Predicts function name
- Outputs confidence score

Example:
```
Prediction: add_numbers
Confidence: 0.94
```

---

## How to Run

### Step 1: Install dependencies
```
pip install -r requirements.txt
```

### Step 2: Generate dataset
```
python src/dataset.py
```

### Step 3: Preprocess data
```
python src/preprocessing.py
```

### Step 4: Train model
```
python src/train.py
```

### Step 5: Run inference
```
python src/inference.py
```

---

## Technologies Used
- Python
- Pandas
- Scikit-learn
- XGBoost

---

## Key Highlights
- End-to-end ML pipeline
- Lightweight and deployable design
- Structured feature engineering
- Real-time inference capability

---

## Future Improvements
- API deployment using FastAPI
- Hyperparameter tuning
- Real-world dataset integration

---