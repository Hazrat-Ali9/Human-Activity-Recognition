# Human Activity Recognition (HAR) Using Machine Learning

---

## Overview

**Human Activity Recognition (HAR)** is a Machine Learning project concept designed to identify and classify human physical activities using data collected from motion sensors.

The system analyzes motion patterns from smartphone or wearable-device sensors, such as accelerometers and gyroscopes, to recognize activities including:

- Walking
- Walking Upstairs
- Walking Downstairs
- Sitting
- Standing
- Laying

The primary objective is to transform raw motion signals into meaningful features and train machine learning models that can distinguish between different human activities.

This project explores the intersection of:

- Artificial Intelligence
- Machine Learning
- Sensor Data Processing
- Time-Series Analysis
- Pattern Recognition
- Feature Engineering
- Human Motion Analysis

> **Project status:** This repository is currently being established as a Human Activity Recognition project. The architecture, code examples, and workflow below are proposed implementation guidance. Actual model performance and implementation details should be added after experimentation.

---

## Project Objectives

- Understand human movement using sensor-based data.
- Process accelerometer and gyroscope signals.
- Explore time-series and statistical features.
- Perform exploratory data analysis.
- Build machine learning classification pipelines.
- Compare multiple classification algorithms.
- Evaluate model performance using appropriate metrics.
- Explore real-time activity recognition as a future extension.

---

# System Architecture

## 1. High-Level Architecture

The proposed architecture follows a structured machine learning pipeline, from sensor data collection to activity prediction.

```mermaid
flowchart TD
    A["Smartphone / Wearable Sensors"]

    subgraph DATA["Data Acquisition Layer"]
        B["Accelerometer Data"]
        C["Gyroscope Data"]
    end

    subgraph PROCESSING["Signal Processing Layer"]
        D["Data Collection"]
        E["Noise Filtering"]
        F["Segmentation / Windowing"]
        G["Data Normalization"]
    end

    subgraph FEATURES["Feature Engineering Layer"]
        H["Time-Domain Features"]
        I["Frequency-Domain Features"]
        J["Statistical Features"]
    end

    subgraph ML["Machine Learning Layer"]
        K["Train / Validation Split"]
        L["Model Training"]
        M["Hyperparameter Tuning"]
    end

    subgraph OUTPUT["Prediction Layer"]
        N["Activity Classification"]
        O["Performance Evaluation"]
        P["Activity Prediction"]
    end

    A --> B
    A --> C
    B --> D
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    G --> I
    G --> J
    H --> K
    I --> K
    J --> K
    K --> L
    L --> M
    M --> N
    N --> O
    N --> P
```

### Architecture Components

| Layer               | Responsibility                                       |
| ------------------- | ---------------------------------------------------- |
| Data Acquisition    | Collect motion data from sensors                     |
| Signal Processing   | Clean, filter, and segment sensor signals            |
| Feature Engineering | Extract meaningful motion characteristics            |
| Model Training      | Train and optimize classification algorithms         |
| Evaluation          | Measure classification performance                   |
| Prediction          | Identify the activity represented by new sensor data |

## 2. Recommended Project Structure

```text
Human-Activity-Recognition/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_signal_analysis.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_model_evaluation.ipynb
│
├── src/
│   ├── data/
│   │   ├── load_data.py
│   │   └── preprocessing.py
│   │
│   ├── features/
│   │   ├── time_features.py
│   │   └── frequency_features.py
│   │
│   ├── models/
│   │   ├── train.py
│   │   ├── predict.py
│   │   └── evaluate.py
│   │
│   └── visualization/
│       └── plots.py
│
├── models/
│   └── .gitkeep
│
├── tests/
│   ├── test_preprocessing.py
│   └── test_features.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

# Dataset

## Recommended Dataset: UCI Human Activity Recognition Using Smartphones

A suitable starting point is the **UCI Human Activity Recognition Using Smartphones Dataset**.

Dataset source:

[UCI Machine Learning Repository — Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

This dataset contains smartphone sensor measurements collected from human participants performing different physical activities.

### Sensor Measurements

| Sensor                | Description                         |
| --------------------- | ----------------------------------- |
| Body Accelerometer    | Measures linear acceleration        |
| Gravity Accelerometer | Measures gravitational acceleration |
| Body Gyroscope        | Measures angular velocity           |
| Time-Series Signals   | Captures motion over time           |

### Activity Classes

| Class | Activity           |
| ----- | ------------------ |
| 1     | Walking            |
| 2     | Walking Upstairs   |
| 3     | Walking Downstairs |
| 4     | Sitting            |
| 5     | Standing           |
| 6     | Laying             |

The dataset provides predefined training and test partitions. Preserve these partitions when reproducing the original benchmark.

---

# Machine Learning Workflow

## 1. Data Loading

Load the sensor measurements and activity labels.

```python
import pandas as pd

X_train = pd.read_csv(
    "data/raw/X_train.txt",
    sep=r"\s+",
    header=None
)

y_train = pd.read_csv(
    "data/raw/y_train.txt",
    header=None,
    names=["activity"]
)

X_test = pd.read_csv(
    "data/raw/X_test.txt",
    sep=r"\s+",
    header=None
)

y_test = pd.read_csv(
    "data/raw/y_test.txt",
    header=None,
    names=["activity"]
)

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
```

*This example assumes the downloaded dataset has been extracted into the indicated directory.*

## 2. Exploratory Data Analysis

EDA helps identify activity distributions, sensor patterns, and relationships between features.

```python
import matplotlib.pyplot as plt
import seaborn as sns

activity_counts = y_train["activity"].value_counts().sort_index()

plt.figure(figsize=(10, 5))

sns.barplot(
    x=activity_counts.index,
    y=activity_counts.values
)

plt.title("Human Activity Distribution")
plt.xlabel("Activity Class")
plt.ylabel("Number of Samples")
plt.show()
```

### EDA Objectives

- Analyze activity class distribution.
- Inspect sensor measurement ranges.
- Identify feature correlations.
- Visualize motion patterns.
- Detect missing or invalid observations.
- Compare sensor behavior across activity classes.

---

# Signal Processing and Feature Engineering

Human motion is represented through changing sensor signals. Effective preprocessing and feature extraction are important for identifying activity patterns.

## 1. Sensor Signal Processing

Typical processing steps include:

- Noise reduction.
- Signal filtering.
- Sensor-axis analysis.
- Signal normalization.
- Fixed-size window segmentation.
- Handling missing or invalid measurements.

## 2. Time-Domain Features

Time-domain features describe the statistical properties of sensor signals.

Examples include:

- Mean
- Standard deviation
- Variance
- Minimum and maximum
- Median
- Signal magnitude
- Root Mean Square (RMS)

```python
import numpy as np

def extract_time_features(signal):
    return {
        "mean": np.mean(signal),
        "std": np.std(signal),
        "variance": np.var(signal),
        "minimum": np.min(signal),
        "maximum": np.max(signal),
        "rms": np.sqrt(np.mean(signal ** 2))
    }
```

## 3. Frequency-Domain Features

Frequency-domain analysis helps capture periodic motion patterns.

Common approaches:

- Fast Fourier Transform (FFT)
- Spectral energy
- Dominant frequency
- Frequency entropy
- Spectral statistics

```python
import numpy as np

def extract_frequency_features(signal):
    spectrum = np.abs(np.fft.rfft(signal))

    frequencies = np.fft.rfftfreq(
        len(signal),
        d=1.0
    )

    dominant_frequency = frequencies[
        np.argmax(spectrum)
    ]

    spectral_energy = np.sum(spectrum ** 2)

    return {
        "dominant_frequency": dominant_frequency,
        "spectral_energy": spectral_energy
    }
```

*The sampling interval `d` must be set to the actual interval between sensor measurements for physically meaningful frequency values.*

## 4. Feature Scaling

Feature scaling can improve the behavior of algorithms that are sensitive to feature magnitude.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)
```

Fit preprocessing transformations on training data only to avoid data leakage.

---

# Machine Learning Models

The project can compare multiple algorithms to understand which approaches work best for activity classification.

## Recommended Algorithms

| Algorithm              | Purpose                                    |
| ---------------------- | ------------------------------------------ |
| Logistic Regression    | Baseline multiclass classifier             |
| K-Nearest Neighbors    | Similarity-based classification            |
| Support Vector Machine | Effective classification in feature spaces |
| Decision Tree          | Interpretable decision rules               |
| Random Forest          | Ensemble-based classification              |
| Gradient Boosting      | Sequential ensemble learning               |
| XGBoost                | Advanced gradient-boosted trees            |
| Neural Networks        | Learn more complex feature relationships   |

## 1. Logistic Regression

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(
    X_train_scaled,
    y_train.values.ravel()
)

predictions = model.predict(X_test_scaled)
```

## 2. Random Forest

```python
from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(
    X_train,
    y_train.values.ravel()
)

rf_predictions = rf_model.predict(X_test)
```

Random Forest can model nonlinear relationships and interactions between sensor features.

## 3. Support Vector Machine

```python
from sklearn.svm import SVC

svm_model = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale"
)

svm_model.fit(
    X_train_scaled,
    y_train.values.ravel()
)

svm_predictions = svm_model.predict(X_test_scaled)
```

SVM is a useful candidate for high-dimensional sensor feature classification.

---

# Model Evaluation

Model evaluation measures how reliably the system identifies physical activities.

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Per-class performance

```python
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

accuracy = accuracy_score(
    y_test,
    predictions
)

print("Accuracy:", accuracy)

print(
    classification_report(
        y_test,
        predictions
    )
)
```

## Confusion Matrix

```python
import matplotlib.pyplot as plt
import seaborn as sns

matrix = confusion_matrix(
    y_test,
    predictions
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    matrix,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Human Activity Recognition - Confusion Matrix")
plt.xlabel("Predicted Activity")
plt.ylabel("Actual Activity")
plt.show()
```

## Model Comparison

After training all candidate models, compare their performance using the same evaluation split.

| Model               | Accuracy | Precision | Recall | F1-score |
| ------------------- | -------: | --------: | -----: | -------: |
| Logistic Regression |      TBD |       TBD |    TBD |      TBD |
| KNN                 |      TBD |       TBD |    TBD |      TBD |
| SVM                 |      TBD |       TBD |    TBD |      TBD |
| Decision Tree       |      TBD |       TBD |    TBD |      TBD |
| Random Forest       |      TBD |       TBD |    TBD |      TBD |
| Gradient Boosting   |      TBD |       TBD |    TBD |      TBD |

*Results are intentionally marked TBD until experiments have been executed. Do not report placeholder metrics as actual model performance.*

---

# Activity Prediction

Once a model has been trained, it can classify new sensor feature vectors.

```python
activity_labels = {
    1: "Walking",
    2: "Walking Upstairs",
    3: "Walking Downstairs",
    4: "Sitting",
    5: "Standing",
    6: "Laying"
}

def predict_activity(model, features):
    prediction = model.predict(features)

    activity_id = int(prediction[0])

    return activity_labels.get(
        activity_id,
        "Unknown Activity"
    )
```

Example:

```python
# Example only: input must contain the same
# features and preprocessing used during training.

predicted_activity = predict_activity(
    rf_model,
    X_test.iloc[[0]]
)

print("Predicted Activity:", predicted_activity)
```

---

# Optional Real-Time Recognition Architecture

A future extension could integrate smartphone or wearable sensors with a trained model to recognize activities continuously.

```mermaid
flowchart TD
    A["Smartphone / Wearable Device"]
    B["Accelerometer and Gyroscope"]
    C["Sensor Data Stream"]
    D["Sliding Window Buffer"]
    E["Preprocessing Pipeline"]
    F["Feature Extraction"]
    G["Trained ML Model"]
    H["Predicted Activity"]
    I["Dashboard / Mobile UI"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
```

Potential technologies:

- Python
- FastAPI
- React or Next.js
- Android sensor APIs
- PostgreSQL
- WebSockets

This is an optional future architecture, not a claim that real-time sensor streaming is already implemented.

---

# Technology Stack

| Category                 | Technologies        |
| ------------------------ | ------------------- |
| Programming Language     | Python              |
| Data Processing          | NumPy, Pandas       |
| Visualization            | Matplotlib, Seaborn |
| Machine Learning         | Scikit-learn        |
| Signal Processing        | SciPy               |
| Deep Learning (Optional) | TensorFlow, PyTorch |
| Development Environment  | Jupyter Notebook    |
| Version Control          | Git, GitHub         |

---

# Installation and Setup

## Prerequisites

- Python 3.9+
- pip
- Git
- Jupyter Notebook

## Clone Repository

```bash
git clone https://github.com/Hazrat-Ali9/Human-Activity-Recognition.git

cd Human-Activity-Recognition
```

## Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn
pip install scikit-learn scipy jupyter
```

Optional deep learning dependencies:

```bash
pip install tensorflow
```

## Download Dataset

Download the UCI HAR dataset:

[https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

Extract the files into:

```text
data/raw/
```

## Run Jupyter Notebook

```bash
jupyter notebook
```

Run the notebooks in the following order:

1. Data exploration
2. Signal analysis
3. Feature engineering
4. Model training
5. Model evaluation

---

# Reproducibility and Engineering Practices

To make experiments reliable:

- Fix random seeds where applicable.
- Keep training and test data separated.
- Fit scalers and feature transformations only on training data.
- Preserve subject-level separation when creating custom splits.
- Record model parameters and evaluation metrics.
- Save trained models with their preprocessing objects.
- Document dataset versions and sources.
- Add automated tests for preprocessing and prediction.

**Important:** The original UCI dataset includes predefined training and test partitions. Avoid randomly mixing overlapping windows or samples from the same participant across custom splits when evaluating generalization to unseen people.

---

# Limitations and Responsible Use

Human Activity Recognition has several practical limitations:

1. **Sensor placement:** Different device positions can change motion signals.
2. **Individual variation:** People perform the same activity differently.
3. **Environmental variation:** Real-world conditions may differ from controlled datasets.
4. **Activity similarity:** Some activities can produce similar sensor patterns.
5. **Sampling quality:** Missing or noisy sensor measurements can reduce reliability.
6. **Dataset generalization:** Strong benchmark performance does not guarantee performance across devices or populations.

This project is intended for educational and research purposes. Activity predictions should not be treated as medical diagnoses or as the sole basis for safety-critical decisions.

---

# Future Improvements

- [ ] Implement complete sensor data preprocessing.
- [ ] Add time-domain feature extraction.
- [ ] Add frequency-domain feature extraction.
- [ ] Train and compare baseline ML algorithms.
- [ ] Explore CNN and LSTM architectures.
- [ ] Add subject-independent evaluation.
- [ ] Perform hyperparameter optimization.
- [ ] Add model explainability.
- [ ] Build an activity prediction API.
- [ ] Develop a real-time mobile integration.
- [ ] Create an interactive activity visualization dashboard.
- [ ] Add unit tests and experiment tracking.
- [ ] Document reproducible benchmark results.

---

# References

1. [UCI Machine Learning Repository — Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
2. [Scikit-learn Documentation](https://scikit-learn.org/stable/)
3. [NumPy Documentation](https://numpy.org/doc/)
4. [SciPy Documentation](https://docs.scipy.org/doc/scipy/)
5. [TensorFlow Documentation](https://www.tensorflow.org/)

---

# Author

**Hazrat Ali**

Software Engineer | Full-Stack Developer | AI/ML Researcher

Interested in Machine Learning, Artificial Intelligence, Data Science, Software Engineering, and intelligent systems.

### Connect With Me

- **GitHub:** [@Hazrat-Ali9](https://github.com/Hazrat-Ali9)
- **Portfolio:** [hazratali.dev](https://hazratali.dev/)
- **LinkedIn:** [Hazrat Ali](https://www.linkedin.com/in/hazratali9/)
- **Kaggle:** [hazratali9](https://www.kaggle.com/hazratali9)
- **LeetCode:** [Hazrat-Ali9](https://leetcode.com/u/Hazrat-Ali9/)

---

## Support the Project

If you find this project useful, consider giving the repository a ⭐.

