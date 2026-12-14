import pandas as pd
import numpy as np

# Load the datasets
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

#Check dataset dimensions
print("Training dataset shape:", train_df.shape)
print("Testing dataset shape:", test_df.shape)

# Display first five rows
print("\nTraining dataset:")
print(train_df.head())

print("\nTesting dataset:")
print(test_df.head())

# Check missing values
print("\nMissing values in training dataset:")
print(train_df.isnull().sum())

print("\nMissing values in testing dataset:")
print(test_df.isnull().sum())

#Check duplicate records
print("\nTraining duplicated:", train_df.duplicated().sum())
print("\nTesting duplicates:", test_df.duplicated().sum())

# Make copies of the original datasets
train_df = train_df.copy()
test_df = test_df.copy()

# Fill missing Age values using training median
age_median = train_df["Age"].median()

train_df["Age"] = train_df["Age"].fillna(age_median)
test_df["Age"] = test_df["Age"].fillna(age_median)
# Fill missing Embarked values using training mode
embarked_mode = train_df["Embarked"].mode()[0]

train_df["Embarked"] = train_df["Embarked"].fillna(embarked_mode)
test_df["Embarked"] = test_df["Embarked"].fillna(embarked_mode)

# Fill missing Fare values using training median
fare_median = train_df["Fare"].median()

train_df["Fare"] = train_df["Fare"].fillna(fare_median)
test_df["Fare"] = test_df["Fare"].fillna(fare_median)

# Create CabinKnown feature
train_df["CabinKnown"] = train_df["Cabin"].notna().astype(int)
test_df["CabinKnown"] = test_df["Cabin"].notna().astype(int)

# Drop original Cabin column
train_df.drop(columns=["Cabin"], inplace=True)
test_df.drop(columns=["Cabin"], inplace=True)

# Check missing values again
print("Training missing values:")
print(train_df.isnull().sum())

print("\nTesting missing values:")
print(test_df.isnull().sum())

# Create FamilySize feature
train_df["FamilySize"] = train_df["SibSp"] + train_df["Parch"] + 1
test_df["FamilySize"] = test_df["SibSp"] + test_df["Parch"] + 1

# Create IsAlone feature
train_df["IsAlone"] = (train_df["FamilySize"] == 1).astype(int)
test_df["IsAlone"] = (test_df["FamilySize"] == 1).astype(int)

# Display the new features
print(train_df[["SibSp", "Parch", "FamilySize", "IsAlone"]].head(10))


# Extract titles from passenger names
train_df["Title"] = train_df["Name"].str.extract(r",\s*([^.]*)\.")
test_df["Title"] = test_df["Name"].str.extract(r",\s*([^.]*)\.")

# Remove extra spaces
train_df["Title"] = train_df["Title"].str.strip()
test_df["Title"] = test_df["Title"].str.strip()

# Display the extracted titles
print(train_df[["Name", "Title"]].head(10))

# Count the different titles
print("\nTitle counts:")
print(train_df["Title"].value_counts())

# keep common titles and group the rest as Rare
common_titles = ["Mr", "Miss", "Mrs", "Master"]

train_df["Title"] = train_df["Title"].apply(
    lambda x: x if x in common_titles else "Rare"
)

test_df["Title"] = test_df["Title"].apply(
    lambda x: x if x in common_titles else "Rare"
)

# Display updates title counts
print(train_df["Title"].value_counts())

print ("\nTesting title count:")
print(test_df["Title"].value_counts())


# Display all engineered features
print("Training dataset:")
print(train_df[["FamilySize", "IsAlone", "Title", "CabinKnown"]].head(10))

print("\nTesting dataset:")
print(test_df[["FamilySize", "IsAlone", "Title", "CabinKnown"]].head(10))

# Check dataset shapes
print("\nTraining dataset shape:", train_df.shape)
print("Testing dataset shape:", test_df.shape)

# Seperate features (X) and target (y)
X = train_df.drop(
    columns=["Survived", "PassengerId", "Name", "Ticket"]
)

y = train_df["Survived"]

# Split data into training and validation sets
from sklearn.model_selection import train_test_split

X_train, X_val, y_train, y_val = train_test_split(
  X,
      y,
      test_size=0.2,
      random_state=42,
      stratify=y  
)

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)
print("Training target:", y_train.shape)
print("Validation target:", y_val.shape)


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Identify numerical and categorical columns
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

# Prepare numerical columns
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Prepare categorical columns
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both preprocessing steps
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

print("Numerical features:", numeric_features)
print("Categorical features:", categorical_features)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Create the three models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
}

#train each model
trained_models = {}

for name, model in models.items():
    
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])
    
    pipeline.fit(X_train, y_train)
    
    trained_models[name] = pipeline
    
    print(name, "trained successfully!")
    
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

results = []

for name, model in trained_models.items():
    
    #make predictions on validation data
    predictions = model.predict(X_val)
    
    #Calculate evaluation metrics
    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(y_val, predictions)
    recall = recall_score(y_val, predictions)
    f1 = f1_score(y_val, predictions)
    
    results.append({
         "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })
    
    # Display comparison table
    results_df = pd.DataFrame(results)#
    
    print(results_df.round(3))
    
    
"""
MODEL EVALUATION SUMMARY

Three machine learning models were trained and evaluated
using the Titanic dataset.

Logistic Regression achieved the best performance:
Accuracy: 83.2%
Precision: 80.0%
Recall: 75.4%
F1-Score: 77.6%

Random Forest achieved 79.9% accuracy,
while Decision Tree achieved 78.2%.

Logistic Regression is currently the best-performing
model based on the validation results.
Further tuning will be performed before selecting
the final model.
"""


from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

print("GridSearchCV imported successfully!")


# Define the Random Forest parameter grid
param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [5, 10, None],
    "model__min_samples_split": [2, 5],
    "model__min_samples_leaf": [1, 2]
}

print("Parameter grid created successfully!")


# Create Random Forest pipeline
rf_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

# Set up GridSearchCV
grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1,
    verbose=1
)

# Train using GridSearchCV
grid_search.fit(X_train, y_train)

print("Best parameters:", grid_search.best_params_)
print("Best cross-validation F1-score:", grid_search.best_score_)


# Get the best tuned Random Forest model
best_rf_model = grid_search.best_estimator_

# Make predictions on validation data
tuned_predictions = best_rf_model.predict(X_val)

# Calculate evaluation metrics
tuned_accuracy = accuracy_score(y_val, tuned_predictions)
tuned_precision = precision_score(y_val, tuned_predictions)
tuned_recall = recall_score(y_val, tuned_predictions)
tuned_f1 = f1_score(y_val, tuned_predictions)

print("TUNED RANDOM FOREST RESULTS")
print("Accuracy:", round(tuned_accuracy, 3))
print("Precision:", round(tuned_precision, 3))
print("Recall:", round(tuned_recall, 3))
print("F1-Score:", round(tuned_f1, 3))


import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve

print("Learning curve tools imported successfully!")


# Generate learning curve for tuned Random Forest
train_sizes, train_scores, validation_scores = learning_curve(
    estimator=best_rf_model,
    X=X_train,
    y=y_train,
    cv=5,
    scoring="f1",
    train_sizes=[0.1, 0.3, 0.5, 0.7, 1.0],
    n_jobs=-1
)

# Calculate average scores
train_mean = train_scores.mean(axis=1)
validation_mean = validation_scores.mean(axis=1)

# Plot learning curve
plt.figure(figsize=(8, 5))

plt.plot(train_sizes, train_mean, marker="o", label="Training F1-score")
plt.plot(train_sizes, validation_mean, marker="o", label="Validation F1-score")

plt.xlabel("Number of Training Samples")
plt.ylabel("F1-score")
plt.title("Learning Curve - Tuned Random Forest")
plt.legend()
plt.grid()

plt.show()


"""
LEARNING CURVE ANALYSIS

The learning curve shows that the training F1-score
decreases as more training samples are introduced,
while the validation F1-score increases.

The gap between the training and validation scores
becomes smaller, suggesting that overfitting reduces
as the model receives more data.

The validation score eventually stabilises around
0.75 to 0.76, indicating reasonable generalisation.

The model still shows some overfitting, but its
performance on unseen data is fairly consistent.
"""

# Select the best tuned Random Forest
final_model = grid_search.best_estimator_

# Train using the complete labelled dataset
final_model.fit(X, y)

print("Final Random Forest trained successfully!")


# Prepare the test dataset using the same features as training
X_test = test_df[X.columns]

# Predict passenger survival
test_predictions = final_model.predict(X_test)

# Display predictions
print("First 10 predictions:")
print(test_predictions[:10])

print("\nTotal predictions:", len(test_predictions))


# Create submission dataframe
submission = pd.DataFrame({
    "PassengerId": test_df["PassengerId"],
    "Survived": test_predictions
})

# Save submission file
submission.to_csv("submission.csv", index=False)

# Display submission preview
print(submission.head(10))

print("\nSubmission shape:", submission.shape)
print("Submission file created successfully!")


"""
KAGGLE SUBMISSION RESULTS

The tuned Random Forest model was used to generate
predictions for the 418 passengers in the Kaggle
test dataset.

The predictions were saved in submission.csv
and successfully submitted to the Titanic
Machine Learning competition.

Kaggle public leaderboard score: 0.77511
(77.511%).

This completed the model submission stage
of the Titanic Survival Predictor project.
"""

# ==========================================
# FINAL PROJECT EVALUATION REPORT
# ==========================================

KAGGLE_PUBLIC_SCORE = 0.77511

print("\n")
print("=" * 65)
print("       TITANIC SURVIVAL PREDICTOR")
print("             EVALUATION REPORT")
print("=" * 65)

# Project information
print("\n1. PROJECT INFORMATION")
print("-" * 65)
print("Project: Titanic Survival Prediction")
print("Dataset: Kaggle Titanic Dataset")
print("Training records:", len(train_df))
print("Testing records:", len(test_df))
print("Models trained: Logistic Regression, Decision Tree, Random Forest")

# Model comparison
print("\n2. MODEL PERFORMANCE COMPARISON")
print("-" * 65)

report_results = results_df.copy()

# Add tuned Random Forest to the comparison
report_results = pd.concat([
    report_results,
    pd.DataFrame([{
        "Model": "Tuned Random Forest",
        "Accuracy": tuned_accuracy,
        "Precision": tuned_precision,
        "Recall": tuned_recall,
        "F1-Score": tuned_f1
    }])
], ignore_index=True)

print(report_results.round(3).to_string(index=False))

# Hyperparameter tuning
print("\n3. RANDOM FOREST HYPERPARAMETER TUNING")
print("-" * 65)
print("Method: GridSearchCV")
print("Cross-validation folds: 5")
print("Parameter combinations tested:", len(grid_search.cv_results_["params"]))
print("Best parameters:", grid_search.best_params_)
print("Best cross-validation F1-score:",
      round(grid_search.best_score_, 3))

# Learning curve findings
print("\n4. LEARNING CURVE ANALYSIS")
print("-" * 65)
print("The training F1-score decreased as more training")
print("samples were introduced.")
print("The validation F1-score increased and stabilised")
print("around 0.75 to 0.76.")
print("The gap between both scores reduced, suggesting")
print("less overfitting as the training data increased.")

# Kaggle results
print("\n5. KAGGLE SUBMISSION RESULTS")
print("-" * 65)
print("Submission file: submission.csv")
print("Predictions generated:", len(submission))
print("Kaggle public leaderboard score:", KAGGLE_PUBLIC_SCORE)
print("Kaggle percentage score:",
      round(KAGGLE_PUBLIC_SCORE * 100, 2), "%")

# Final conclusion
print("\n6. PROJECT CONCLUSION")
print("-" * 65)
print("Logistic Regression achieved the highest validation")
print("F1-score of 0.776 among the original models.")
print("Tuned Random Forest achieved a validation F1-score")
print("of 0.767 after GridSearchCV optimisation.")
print("The tuned Random Forest was used for the Kaggle")
print("submission, achieving a public score of 0.77511.")

print("\n" + "=" * 65)
print("          END OF EVALUATION REPORT")
print("=" * 65)
