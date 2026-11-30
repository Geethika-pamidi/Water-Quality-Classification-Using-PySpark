
import os
import warnings

warnings.filterwarnings("ignore")

import pandas as pd
import matplotlib.pyplot as plt

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.ml.feature import Imputer, VectorAssembler
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator


# ==================================================
# 1. CREATE SPARK SESSION
# ==================================================

spark = SparkSession.builder \
    .appName("Water Quality Classification") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

print("\n======================================")
print(" WATER QUALITY CLASSIFICATION PROJECT")
print("======================================")

print("Spark Version:", spark.version)


# ==================================================
# 2. LOAD DATASET
# ==================================================

dataset_path = r"C:\Users\GEETHIKA PAMIDI\OneDrive\Desktop\cluster project\water_potability.csv"

output_path = r"C:\Users\GEETHIKA PAMIDI\OneDrive\Desktop\cluster project\outputs"

os.makedirs(output_path, exist_ok=True)

data = spark.read.csv(
    dataset_path,
    header=True,
    inferSchema=True
)

print("\n1. DATASET LOADED SUCCESSFULLY")

print("Total Rows:", data.count())
print("Total Columns:", len(data.columns))

data.printSchema()

data.show(5, truncate=False)


# ==================================================
# 3. CHECK MISSING VALUES
# ==================================================

print("\n2. MISSING VALUES BEFORE CLEANING")

for column in data.columns:

    missing_count = data.filter(
        col(column).isNull()
    ).count()

    print(column, ":", missing_count)


# ==================================================
# 4. SPLIT DATA INTO TRAINING AND TESTING
# ==================================================

print("\n3. SPLITTING DATASET")

feature_columns = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity"
]

train_data, test_data = data.randomSplit(
    [0.8, 0.2],
    seed=42
)

print("Training Rows:", train_data.count())
print("Testing Rows:", test_data.count())


# ==================================================
# 5. HANDLE MISSING VALUES
# ==================================================

print("\n4. HANDLING MISSING VALUES")

imputer = Imputer(
    inputCols=feature_columns,
    outputCols=[c + "_filled" for c in feature_columns]
).setStrategy("mean")

imputer_model = imputer.fit(train_data)

train_data = imputer_model.transform(train_data)
test_data = imputer_model.transform(test_data)

filled_columns = [
    c + "_filled" for c in feature_columns
]

print("Missing values handled using mean imputation.")


# ==================================================
# 6. PREPARE TARGET LABEL
# ==================================================

print("\n5. PREPARING TARGET LABEL")

train_data = train_data.withColumn(
    "label",
    col("Potability").cast("double")
)

test_data = test_data.withColumn(
    "label",
    col("Potability").cast("double")
)

print("0 = Unsafe Water")
print("1 = Safe Water")

print("\nTraining Data Label Distribution:")

train_data.groupBy("label").count().show()


# ==================================================
# 7. FEATURE ASSEMBLY
# ==================================================

print("\n6. FEATURE ASSEMBLY")

assembler = VectorAssembler(
    inputCols=filled_columns,
    outputCol="features"
)

train_data = assembler.transform(train_data)
test_data = assembler.transform(test_data)

print("Features assembled successfully.")


# ==================================================
# 8. TRAIN DECISION TREE CLASSIFIER
# ==================================================

print("\n7. TRAINING DECISION TREE CLASSIFIER")

dt = DecisionTreeClassifier(
    labelCol="label",
    featuresCol="features",
    maxDepth=5,
    seed=42
)

model = dt.fit(train_data)

print("Decision Tree Model Trained Successfully!")

print("Tree Depth:", model.depth)
print("Number of Nodes:", model.numNodes)


# ==================================================
# 9. MAKE PREDICTIONS
# ==================================================

print("\n8. MAKING PREDICTIONS")

predictions = model.transform(test_data)

predictions.select(
    "label",
    "prediction"
).show(10)


# ==================================================
# 10. MODEL ACCURACY
# ==================================================

print("\n9. MODEL EVALUATION")

evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)

accuracy = evaluator.evaluate(predictions)

print("Model Accuracy: {:.2f}%".format(accuracy * 100))


# ==================================================
# 11. CONFUSION MATRIX
# ==================================================

print("\n10. CONFUSION MATRIX")

prediction_pd = predictions.select(
    "label",
    "prediction"
).toPandas()

confusion_matrix = pd.crosstab(
    prediction_pd["label"],
    prediction_pd["prediction"],
    rownames=["Actual"],
    colnames=["Predicted"],
    dropna=False
).reindex(
    index=[0.0, 1.0],
    columns=[0.0, 1.0],
    fill_value=0
)

confusion_matrix.index = ["Unsafe", "Safe"]
confusion_matrix.columns = ["Unsafe", "Safe"]

print("\n             Predicted")
print("             Unsafe    Safe")

print(
    "Actual Unsafe  {:<8} {:<8}".format(
        confusion_matrix.loc["Unsafe", "Unsafe"],
        confusion_matrix.loc["Unsafe", "Safe"]
    )
)

print(
    "       Safe    {:<8} {:<8}".format(
        confusion_matrix.loc["Safe", "Unsafe"],
        confusion_matrix.loc["Safe", "Safe"]
    )
)

confusion_matrix.to_csv(
    os.path.join(output_path, "confusion_matrix.csv")
)

# Confusion Matrix Visualization

plt.figure(figsize=(6, 5))

plt.imshow(confusion_matrix.values)

plt.title("Water Quality Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks([0, 1], ["Unsafe", "Safe"])
plt.yticks([0, 1], ["Unsafe", "Safe"])

for i in range(2):
    for j in range(2):

        plt.text(
            j,
            i,
            str(confusion_matrix.iloc[i, j]),
            ha="center",
            va="center",
            fontsize=13
        )

plt.colorbar()
plt.tight_layout()

plt.savefig(
    os.path.join(output_path, "confusion_matrix.png")
)

plt.show()


# ==================================================
# 12. FEATURE IMPORTANCE
# ==================================================

print("\n11. FEATURE IMPORTANCE")

importance_pd = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": model.featureImportances.toArray()
})

importance_pd = importance_pd.sort_values(
    by="Importance",
    ascending=False
)

print(importance_pd.to_string(index=False))

importance_pd.to_csv(
    os.path.join(output_path, "feature_importance.csv"),
    index=False
)

# Feature Importance Visualization

plt.figure(figsize=(10, 6))

plt.barh(
    importance_pd["Feature"],
    importance_pd["Importance"]
)

plt.title("Feature Importance - Decision Tree")
plt.xlabel("Importance Score")
plt.ylabel("Water Quality Features")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    os.path.join(output_path, "feature_importance.png")
)

plt.show()


# ==================================================
# 13. EXPORT CLEANED DATASET
# ==================================================

print("\n12. EXPORTING CLEANED DATASET")

# Get actual mean values from the fitted imputer

mean_values = imputer_model.surrogateDF.first().asDict()

cleaned_data = data

for feature in feature_columns:

    mean_value = mean_values[feature]

    cleaned_data = cleaned_data.withColumn(
        feature,
        when(
            col(feature).isNull(),
            mean_value
        ).otherwise(col(feature))
    )

cleaned_pd = cleaned_data.toPandas()

cleaned_pd.to_csv(
    os.path.join(output_path, "cleaned_water_quality.csv"),
    index=False
)

print("Cleaned dataset exported successfully.")


# ==================================================
# 14. EXPORT PREDICTIONS
# ==================================================

print("\n13. EXPORTING PREDICTIONS")

prediction_export = prediction_pd.copy()

prediction_export["Actual"] = prediction_export["label"].map({
    0.0: "Unsafe",
    1.0: "Safe"
})

prediction_export["Predicted"] = prediction_export["prediction"].map({
    0.0: "Unsafe",
    1.0: "Safe"
})

prediction_export.to_csv(
    os.path.join(output_path, "water_quality_predictions.csv"),
    index=False
)

print("Predictions exported successfully.")


# ==================================================
# 15. SAVE MODEL METRICS
# ==================================================

print("\n14. SAVING MODEL METRICS")

metrics = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Tree Depth",
        "Number of Nodes"
    ],

    "Value": [
        accuracy * 100,
        model.depth,
        model.numNodes
    ]
})

metrics.to_csv(
    os.path.join(output_path, "model_metrics.csv"),
    index=False
)

print("Model metrics exported successfully.")


# ==================================================
# 16. FINAL PROJECT SUMMARY
# ==================================================

print("\n======================================")
print("           PROJECT SUMMARY")
print("======================================")

print("Dataset: Water Potability Dataset")

print("Total Records:", data.count())

print("Training Records:", train_data.count())

print("Testing Records:", test_data.count())

print("Algorithm: Decision Tree Classifier")

print("Accuracy: {:.2f}%".format(accuracy * 100))

print("\nOutput Files Saved In:")
print(output_path)

print("\nPROJECT EXECUTED SUCCESSFULLY!")

print("======================================")


# ==================================================
# 17. STOP SPARK SESSION
# ==================================================

spark.stop()

print("\nSpark Session Stopped.")
