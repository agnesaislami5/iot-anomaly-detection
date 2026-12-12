# IoT Anomaly Detection Using Machine Learning

## Overview

This project uses machine learning to detect unusual patterns in industrial IoT sensor data. It applies the Isolation Forest algorithm to identify potential anomalies related to equipment failures.

## Objectives

- Analyze industrial sensor data.
- Detect unusual sensor readings.
- Identify potential equipment failures.
- Evaluate model performance.

## Dataset

The project uses the `factory_sensor_simulator_2040.csv` dataset, containing industrial sensor data. The target variable is `Failure_Within_7_Days`.

## Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- Isolation Forest

## Methods

- Data loading and preprocessing.
- Handling missing values.
- Feature scaling using StandardScaler.
- Training an Isolation Forest model.
- Evaluation using a confusion matrix and classification report.
- Saving detected anomalies to a CSV file.

## Project Structure

```text
iot-anomaly-detection/
│
├── factory_sensor_simulator_2040.csv
├── iot_anomaly_results.csv
└── main.py
```

## Execution

Install the required libraries:

```bash
pip install pandas numpy scikit-learn
```

Run the project:

```bash
python main.py
```
