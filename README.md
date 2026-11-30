# Water-Quality-Classification-Using-PySpark
A Big Data and Machine Learning project using PySpark and Apache Spark MLlib to classify water samples as safe or unsafe using a Decision Tree Classifier.

## Project Overview

Water Quality Classification is a Big Data and Machine Learning project that predicts whether a water sample is safe or unsafe for drinking based on its physical and chemical properties.

This project uses **Apache Spark and PySpark** for data processing and **Spark MLlib** to build a Decision Tree classification model. The dataset contains 3,276 water samples with nine input features and one target variable, Potability.

## Objectives

- Analyse the Water Potability dataset.
- Identify and handle missing values.
- Perform data preprocessing using PySpark.
- Apply machine learning classification using Decision Tree.
- Predict whether water samples are safe or unsafe.
- Evaluate model performance using accuracy and a confusion matrix.
- Identify important features influencing predictions.

## Technologies Used

- Python
- Apache Spark 3.5.9
- PySpark
- Spark MLlib
- Pandas
- Matplotlib

## Dataset Description

The Water Potability dataset contains **3,276 records and 10 columns**.

### Input Features

| Feature | Description |
|---|---|
| pH | Measures acidity or alkalinity |
| Hardness | Measures mineral hardness |
| Solids | Total dissolved solids |
| Chloramines | Chloramine concentration |
| Sulfate | Sulfate concentration |
| Conductivity | Electrical conductivity |
| Organic Carbon | Organic carbon content |
| Trihalomethanes | Disinfection by-products |
| Turbidity | Measures water clarity |

### Target Variable

**Potability**
- `0` – Unsafe Water
- `1` – Safe Water

## Project Workflow

1. **Dataset Loading:** Loaded the CSV dataset using PySpark.
2. **Data Exploration:** Examined the dataset structure, features and missing values.
3. **Data Preprocessing:** Identified missing values in pH, Sulfate and Trihalomethanes.
4. **Missing Value Handling:** Applied mean imputation using Spark MLlib's Imputer, fitted on training data only.
5. **Train-Test Split:** Divided the dataset into 80% training data and 20% testing data.
6. **Feature Assembly:** Used VectorAssembler to combine input features into a feature vector.
7. **Model Training:** Built a Decision Tree Classifier using Spark MLlib.
8. **Model Evaluation:** Evaluated predictions using accuracy and a confusion matrix.
9. **Feature Analysis:** Examined feature importance to understand the contribution of individual features.

## Machine Learning Algorithm

### Decision Tree Classifier

A supervised machine learning algorithm used to classify water samples into safe and unsafe categories.

**Model Configuration:**
- Algorithm: Decision Tree Classifier
- Maximum Depth: 5
- Random Seed: 42
- Input Features: 9

## Results and Performance

The Decision Tree model achieved the following result:

**Model Accuracy: 63.56%**

### Confusion Matrix

| Actual / Predicted | Unsafe (0) | Safe (1) |
|---|---:|---:|
| Unsafe (0) | 344 | 20 |
| Safe (1) | 199 | 38 |

### Feature Importance

The most influential features identified by the trained model were:

1. Sulfate – 0.2866
2. pH – 0.2233
3. Hardness – 0.2142
4. Solids – 0.1245

Sulfate had the highest feature importance, followed by pH and Hardness.

### Key Observation

The model performed better than an always-unsafe prediction baseline, but its ability to identify safe water samples was limited. Further improvements are required before considering real-world use.

## Project Outcomes

- Processed 3,276 water quality records using PySpark.
- Handled missing numerical values using mean imputation.
- Implemented a machine learning classification pipeline using Spark MLlib.
- Achieved 63.56% testing accuracy.
- Analysed classification performance through a confusion matrix.
- Identified important features influencing model predictions.

## Future Enhancements

- Experiment with Random Forest and other classification algorithms.
- Perform hyperparameter tuning and cross-validation.
- Apply techniques to handle class imbalance.
- Use larger and more diverse water quality datasets.
- Develop a real-time water quality monitoring system.
- Integrate an interactive dashboard for data visualization.

## Conclusion

This project demonstrates the use of Apache Spark, PySpark and Machine Learning for water quality classification. It provides an end-to-end workflow covering data preprocessing, model training, prediction and evaluation.

The results establish a baseline for further experimentation and improvement in water quality prediction.
**Domain:** Big Data / Cluster Computing  
**Author:** Pamidi Lakshmi Geethika  
**University:** Lovely Professional University
