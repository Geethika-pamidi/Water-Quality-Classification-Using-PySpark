# Water-Quality-Classification-Using-PySpark
A Big Data and Machine Learning project using PySpark and Apache Spark MLlib to classify water samples as safe or unsafe using a Decision Tree Classifier.

An end-to-end Big Data and Machine Learning project that analyses water quality measurements, classifies water samples as Safe or Unsafe using Apache Spark MLlib, and presents the findings through an interactive analytics dashboard.

## Project Overview

Water quality assessment involves analysing multiple physical and chemical parameters to understand whether a water sample is potable. This project uses **Apache Spark and PySpark** to preprocess water quality data and build a Decision Tree classification model.

An interactive dashboard was also developed to explore the dataset, understand patterns between Safe and Unsafe samples, identify missing values and outliers, and visualize the recorded machine learning model results.

## Project Objectives

- Explore and analyse water quality measurements.
- Handle missing values using mean imputation.
- Process data using PySpark.
- Build a Decision Tree classification model using Spark MLlib.
- Evaluate model performance using accuracy and a confusion matrix.
- Identify important features influencing model predictions.
- Develop an interactive dashboard for data exploration and result visualization.

## Technologies Used

- Python
- Apache Spark 3.5.9
- PySpark
- Spark MLlib
- Pandas
- Matplotlib
- HTML, CSS and JavaScript
- Plotly.js

## Dataset Description

The Water Potability dataset contains **3,276 water samples and 10 columns**, including nine water quality measurements and one target variable.

| Feature | Description |
|---|---|
| pH | Acidity or alkalinity of water |
| Hardness | Water hardness |
| Solids | Total dissolved solids |
| Chloramines | Chloramine concentration |
| Sulfate | Sulfate concentration |
| Conductivity | Electrical conductivity |
| Organic_carbon | Organic carbon concentration |
| Trihalomethanes | Trihalomethane concentration |
| Turbidity | Water clarity measurement |
| Potability | Target variable |

**Target variable:**
- 0 – Unsafe
- 1 – Safe

**Dataset distribution:**
- Unsafe samples: 1,998 (60.99%)
- Safe samples: 1,278 (39.01%)

## Project Workflow

1. **Data Loading:** Loaded the CSV dataset using PySpark.
2. **Data Exploration:** Examined the schema, records, class distribution and missing values.
3. **Data Preprocessing:** Identified missing values in pH, Sulfate and Trihalomethanes.
4. **Missing Value Handling:** Applied mean imputation using PySpark Imputer, fitted only on the training data.
5. **Data Splitting:** Divided the dataset into 80% training and 20% testing data using random seed 42.
6. **Feature Engineering:** Used VectorAssembler to combine input features into a feature vector.
7. **Model Training:** Trained a Decision Tree Classifier using Spark MLlib.
8. **Model Evaluation:** Evaluated predictions using accuracy and a confusion matrix.
9. **Visualization:** Created charts and an interactive dashboard to present analytical findings.

## Machine Learning Model

**Algorithm:** Decision Tree Classifier

Configuration:
- Maximum depth: 5
- Random seed: 42
- Input features: 9
- Training records: 2,675
- Testing records: 601
- Tree depth: 5
- Number of nodes: 43

### Model Performance

| Metric | Result |
|---|---:|
| Test Accuracy | 63.56% |
| Majority-Class Baseline | 60.57% |
| Unsafe Recall | 94.5% |
| Safe Recall | 16.0% |

### Confusion Matrix

| Actual / Predicted | Unsafe | Safe |
|---|---:|---:|
| Unsafe | 344 | 20 |
| Safe | 199 | 38 |

The model identifies most Unsafe samples but has difficulty identifying Safe samples. Its accuracy is only about three percentage points above the majority-class baseline, so it should be considered a baseline model rather than a production-ready water safety assessment system.

## Interactive Analytics Dashboard

An interactive dashboard was developed using HTML, CSS, JavaScript and Plotly.js.

### 1. Data Explorer

Provides interactive exploration of the water quality dataset.

**Interactive Filters:**
- Potability: All, Safe and Unsafe
- pH Range: Within 6.5–8.5, acidic, alkaline and missing
- Turbidity: 5 NTU or below and above 5 NTU
- Data Completeness: Complete records, missing values and feature-specific missing values

**Key Performance Indicators:**
- Filtered Samples
- Safe Water Share
- Records with Missing Values
- Mean pH

**Visualizations:**
- Potability Distribution
- Feature Distribution by Class
- Class Separation by Feature
- Missing Values by Feature

**Additional Analysis:**
- Dynamic insights based on selected filters
- Outlier Review List showing the top 15 most extreme readings

### 2. Model Results

Displays the recorded results of the PySpark Decision Tree model.

**Key Metrics:**
- Test Accuracy
- Majority-Class Baseline
- Safe-Class Recall
- Decision Tree Depth and Node Count

**Visualizations:**
- Confusion Matrix
- Feature Importance
- Class-wise Precision, Recall and F1-score
- Accuracy versus Baseline

The model results are based on the recorded PySpark test run and remain independent of the Data Explorer filters.

## Key Findings

- The dataset contains more Unsafe samples than Safe samples.
- Missing values are mainly present in Sulfate, pH and Trihalomethanes.
- Sulfate, pH and Hardness are the top three features by Decision Tree importance.
- The model achieves 63.56% test accuracy.
- Safe-class recall is low, indicating scope for further model improvement.

## Future Enhancements

- Experiment with Random Forest and other classification algorithms.
- Perform hyperparameter tuning and cross-validation.
- Explore techniques to address class imbalance.
- Improve Safe-class recall and overall model performance.
- Extend the project to larger water quality datasets.
- Explore real-time water quality monitoring and prediction.

## Conclusion

This project demonstrates an end-to-end Big Data and Machine Learning workflow using PySpark, from data preprocessing and model training to evaluation and interactive visualization.

The interactive dashboard makes it easier to explore water quality patterns and understand model performance. The current Decision Tree is a baseline model, and further improvements are needed before it could be considered for practical water safety applications.
