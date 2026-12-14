import pandas as pd

# Load the Titanic dataset
df = pd.read_csv("train.csv")

#Display the first five rows
print(df.head())

# display dataset information
print(df.info())

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

# Select features
X = df[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']].copy()

# Select target#
y = df['Survived']

# Fill missing Age values
X['Age'] = X['Age'].fillna(X['Age'].median())

# Convert Sex into number 
X['Sex'] = LabelEncoder().fit_transform(X['Sex'])

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Decision Tree Model
model = DecisionTreeClassifier(max_depth=3, random_state=42)

#Train the model
model.fit(X_train, y_train)

#Check accuracy
print("Training accuracy:", model.score(X_train, y_train))
print("Testing accuracy:", model.score(X_test, y_test))

import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

# Visualize the Decision tree
plt.figure(figsize=(20, 20))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=['Did Not Survive', 'Survived'],
    filled=True,
    rounded=True
)

plt.title("Titanic Survival Decision Tree - Max Depth 3")
plt.show()


#1. The model first considers a passenger's sex when predicting whether they survived the Titanic disaster.
#2. It then examines other factors, including passenger class, age, fare and family relationships.
#3. These decisions help the model identify patterns in the passenger data and predict whether someone survived.

# Create a deeper Decision tree
deep_model = DecisionTreeClassifier(
    max_depth=10,
    random_state=42
)

# train the deeper model
deep_model.fit(X_train, y_train)

# Check accuracy
print("Depth 10 Training accuracy:", deep_model.score(X_train, y_train))
print("Depth 10 Testing accuracy:", deep_model.score(X_test, y_test))

# Visualise the deeper Decision tree
plt.figure(figsize=(20, 10))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=['Did not survive', 'Survived'],
    filled=True,
    rounded=True
)

plt.title("Titanic Survival Decision Tree - Max Depth 10")
plt.show()

"""
ACTIVITY 2 CONCLUSION

I trained two Decision Tree models using the Titanic dataset,
with maximum depths of 3 and 10.

The depth 3 model achieved 83.43% training accuracy and
79.89% testing accuracy, while the depth 10 model achieved
92.70% training accuracy and 78.77% testing accuracy.

I would choose the depth 3 model because it has a smaller
difference between training and testing accuracy, suggesting
better generalisation and less overfitting.
"""