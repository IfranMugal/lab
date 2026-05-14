# ============================================================
# DATA SCIENCE PRACTICALS - ASSIGNMENT 1 TO 11
# All codes are kept one after another.
# Run only the assignment you need, because many assignments use same variable names.
# In Jupyter, run one assignment block at a time.
# ============================================================


# ============================================================
# ASSIGNMENT 1: DATA WRANGLING I
# ============================================================

import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# Dataset URL from UCI repository
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"

# Iris dataset has no column names, so we define them manually
columns = ["Sepal_Length", "Sepal_Width", "Petal_Length", "Petal_Width", "Species"]

# Load dataset into pandas DataFrame
df = pd.read_csv(url, names=columns)

# Display first 5 records
print(df.head())

# Check number of rows and columns
print(df.shape)

# Check datatype of each column
print(df.dtypes)

# Gives mean, std, min, max, percentiles etc.
print(df.describe())

# Check missing values column-wise
print(df.isnull().sum())

# Numeric columns list
numeric_cols = ["Sepal_Length", "Sepal_Width", "Petal_Length", "Petal_Width"]

# Fill missing numeric values with mean
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].mean())

# Fill missing categorical values with mode
df["Species"] = df["Species"].fillna(df["Species"].mode()[0])

# Convert float column to integer as example of type conversion
df["Petal_Length_Int"] = df["Petal_Length"].astype(int)

# MinMaxScaler converts values into range 0 to 1
scaler = MinMaxScaler()

df_normalized = df.copy()

# Normalize only numeric columns
df_normalized[numeric_cols] = scaler.fit_transform(df[numeric_cols])

print(df_normalized.head())

# LabelEncoder converts categorical species names into numbers
le = LabelEncoder()

df_encoded = df.copy()

df_encoded["Species"] = le.fit_transform(df_encoded["Species"])

print(df_encoded.head())

print(dict(zip(le.classes_, le.transform(le.classes_))))



# ============================================================
# ASSIGNMENT 2: DATA WRANGLING II
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

# Create academic performance dataset manually
data = {
    "Math_Score": [78, 85, np.nan, 95, 66, 72, 88, 500, 76, 81],
    "Reading_Score": [80, 79, 90, 85, np.nan, 70, 95, 100, 73, 77],
    "Writing_Score": [75, 82, 91, np.nan, 65, 69, 92, 98, 70, 74],
    "Placement_Score": [85, 90, 92, 96, 70, 75, 93, 99, 72, 80],
    "Club_Join_Year": [2019, 2020, 2018, 2021, 2019, 2018, 2020, 2021, 2019, 2020],
    "Placement_Offer_Count": [2, 3, 4, 5, 1, 2, 4, 6, 1, 2],
    "Gender": ["Male", "Female", "Female", "Male", "Male", "Female", "Male", "Female", "Male", "Female"]
}

df = pd.DataFrame(data)

print(df)

# Check missing values
print(df.isnull().sum())

# Fill missing numeric values using mean
for col in ["Math_Score", "Reading_Score", "Writing_Score"]:
    df[col] = df[col].fillna(df[col].mean())

print(df)

# Convert Gender into numeric form
le = LabelEncoder()

df["Gender"] = le.fit_transform(df["Gender"])

print(df)

# Boxplot helps visually detect outliers
df.boxplot(column=["Math_Score", "Reading_Score", "Writing_Score", "Placement_Score"])
plt.title("Boxplot for Outlier Detection")
plt.show()

# Calculate Q1 and Q3 for IQR method
Q1 = df["Math_Score"].quantile(0.25)
Q3 = df["Math_Score"].quantile(0.75)

# IQR = Q3 - Q1
IQR = Q3 - Q1

# Lower and upper boundaries for outlier detection
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

# Display outliers
print(df[(df["Math_Score"] < lower) | (df["Math_Score"] > upper)])

# Replace outliers with median because median is not affected much by outliers
median_value = df["Math_Score"].median()

df["Math_Score"] = np.where(
    (df["Math_Score"] < lower) | (df["Math_Score"] > upper),
    median_value,
    df["Math_Score"]
)

print(df)

# Convert joining year into duration
current_year = 2025

df["Duration"] = current_year - df["Club_Join_Year"]

# Log transformation reduces skewness
df["Log_Placement_Score"] = np.log10(df["Placement_Score"])

print(df)

# Histogram before log transformation
df["Placement_Score"].plot(kind="hist", title="Before Log Transformation")
plt.show()

# Histogram after log transformation
df["Log_Placement_Score"].plot(kind="hist", title="After Log Transformation")
plt.show()



# ============================================================
# ASSIGNMENT 3: DESCRIPTIVE STATISTICS
# ============================================================

import pandas as pd
import numpy as np

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"

columns = ["Sepal_Length", "Sepal_Width", "Petal_Length", "Petal_Width", "Species"]

# Load Iris dataset
df = pd.read_csv(url, names=columns)

print(df.head())

# Group data according to species
grouped = df.groupby("Species")

# Mean for each species
print(grouped.mean())

# Median for each species
print(grouped.median())

# Minimum value for each species
print(grouped.min())

# Maximum value for each species
print(grouped.max())

# Standard deviation for each species
print(grouped.std())

# Mode gives most frequent values
print(df.mode())

# describe gives count, mean, std, min, max, percentiles
print(df.describe())

# Statistics for each species separately
print(df[df["Species"] == "Iris-setosa"].describe())

print(df[df["Species"] == "Iris-versicolor"].describe())

print(df[df["Species"] == "Iris-virginica"].describe())

# Convert column to numpy array
sepal_array = np.array(df["Sepal_Length"])

print(sepal_array)

print(max(sepal_array))

print(min(sepal_array))



# ============================================================
# ASSIGNMENT 4: LINEAR REGRESSION
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Fetch Boston Housing dataset from OpenML
boston = fetch_openml(name="boston", version=1, as_frame=True)

# Convert dataset into DataFrame
df = boston.frame

print(df.head())

# Check missing values
print(df.isnull().sum())

# MEDV is target variable, remaining columns are input features
X = df.drop("MEDV", axis=1)

y = df["MEDV"]

# Split data into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Linear Regression model
model = LinearRegression()

# Train model on training data
model.fit(X_train, y_train)

# Predict house prices for testing data
y_pred = model.predict(X_test)

# Mean Squared Error
mse = mean_squared_error(y_test, y_pred)

# Root Mean Squared Error
rmse = np.sqrt(mse)

# Mean Absolute Error
mae = mean_absolute_error(y_test, y_pred)

# R2 score shows goodness of fit
r2 = r2_score(y_test, y_pred)

print("MSE:", mse)
print("RMSE:", rmse)
print("MAE:", mae)
print("R2 Score:", r2)

# Intercept of regression line
print(model.intercept_)

# Coefficients of all features
print(model.coef_)

# Plot actual vs predicted values
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Prices")
plt.show()



# ============================================================
# ASSIGNMENT 5: LOGISTIC REGRESSION
# ============================================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, classification_report

# Create small Social Network Ads type dataset
data = {
    "Age": [19, 35, 26, 27, 19, 27, 32, 25, 35, 45, 46, 48, 47, 29, 49],
    "EstimatedSalary": [19000, 20000, 43000, 57000, 76000, 58000, 150000, 33000, 65000, 131000, 120000, 90000, 23000, 83000, 28000],
    "Purchased": [0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 1]
}

df = pd.DataFrame(data)

print(df)

# Age and EstimatedSalary are independent variables
X = df[["Age", "EstimatedSalary"]]

# Purchased is dependent/target variable
y = df["Purchased"]

# Split dataset into train and test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

# StandardScaler brings features to same scale
scaler = StandardScaler()

# fit_transform learns mean/std and scales training data
X_train = scaler.fit_transform(X_train)

# transform uses same scaling on test data
X_test = scaler.transform(X_test)

# Create Logistic Regression model
model = LogisticRegression()

# Train model
model.fit(X_train, y_train)

# Predict classes
y_pred = model.predict(X_test)

# Confusion matrix shows TP, TN, FP, FN
cm = confusion_matrix(y_test, y_pred)

print(cm)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Precision:", precision_score(y_test, y_pred, zero_division=0))

print("Recall:", recall_score(y_test, y_pred, zero_division=0))

print(classification_report(y_test, y_pred, zero_division=0))



# ============================================================
# ASSIGNMENT 6: NAIVE BAYES CLASSIFICATION
# ============================================================

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, classification_report

# Load Iris dataset
iris = load_iris()

# Features
X = iris.data

# Target classes
y = iris.target

print(iris.feature_names)

print(iris.target_names)

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

# GaussianNB is used for continuous numeric features
model = GaussianNB()

# Train Naive Bayes model
model.fit(X_train, y_train)

# Predict classes
y_pred = model.predict(X_test)

# Create confusion matrix
cm = confusion_matrix(y_test, y_pred)

print(cm)

# Accuracy = correct predictions / total predictions
print("Accuracy:", accuracy_score(y_test, y_pred))

# Macro precision gives average precision across all classes
print("Precision:", precision_score(y_test, y_pred, average="macro"))

# Macro recall gives average recall across all classes
print("Recall:", recall_score(y_test, y_pred, average="macro"))

# Error rate = 1 - accuracy
print("Error Rate:", 1 - accuracy_score(y_test, y_pred))

print(classification_report(y_test, y_pred))



# ============================================================
# ASSIGNMENT 7: TEXT ANALYTICS USING NLP AND TF-IDF
# ============================================================

import nltk

from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag
from sklearn.feature_extraction.text import TfidfVectorizer

# Download required NLTK packages
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("averaged_perceptron_tagger")
nltk.download("averaged_perceptron_tagger_eng")
nltk.download("wordnet")

# Sample text document
text = """
Natural Language Processing is an important field of Artificial Intelligence.
It helps computers understand human language.
Text analytics is widely used in chatbots, spam filtering and sentiment analysis.
"""

print(text)

# Sentence tokenization splits paragraph into sentences
sentences = sent_tokenize(text)

print(sentences)

# Word tokenization splits text into words
words = word_tokenize(text)

print(words)

# POS tagging gives grammar role of each word
pos_tags = pos_tag(words)

print(pos_tags)

# Load English stopwords like is, am, are, the, a, an
stop_words = set(stopwords.words("english"))

filtered_words = []

# Remove stopwords and punctuation
for word in words:
    if word.lower() not in stop_words and word.isalpha():
        filtered_words.append(word)

print(filtered_words)

# PorterStemmer reduces words to root form
stemmer = PorterStemmer()

stemmed_words = []

for word in filtered_words:
    stemmed_words.append(stemmer.stem(word))

print(stemmed_words)

# Lemmatizer converts words into meaningful base form
lemmatizer = WordNetLemmatizer()

lemmatized_words = []

for word in filtered_words:
    lemmatized_words.append(lemmatizer.lemmatize(word))

print(lemmatized_words)

# TfidfVectorizer converts text into TF-IDF numeric representation
vectorizer = TfidfVectorizer()

# fit_transform learns vocabulary and calculates TF-IDF
tfidf_matrix = vectorizer.fit_transform([text])

print(vectorizer.get_feature_names_out())

print(tfidf_matrix.toarray())



# ============================================================
# ASSIGNMENT 8: DATA VISUALIZATION I
# ============================================================

import seaborn as sns
import matplotlib.pyplot as plt

# Load built-in Titanic dataset
dataset = sns.load_dataset("titanic")

print(dataset.head())

print(dataset.isnull().sum())

# Histogram shows distribution of fare
sns.histplot(dataset["fare"], kde=False, bins=10)
plt.title("Histogram of Fare")
plt.show()

# Countplot shows count of each gender
sns.countplot(x="sex", data=dataset)
plt.title("Passenger Count by Gender")
plt.show()

# Barplot shows average age by gender
sns.barplot(x="sex", y="age", data=dataset)
plt.title("Average Age by Gender")
plt.show()

# Scatterplot shows relationship between age and fare
sns.scatterplot(x="age", y="fare", hue="survived", data=dataset)
plt.title("Age vs Fare")
plt.show()

# Violin plot shows distribution and density
sns.violinplot(x="sex", y="age", hue="survived", data=dataset)
plt.title("Violin Plot of Age by Gender and Survival")
plt.show()

# Swarmplot shows individual data points
sns.swarmplot(x="sex", y="age", data=dataset)
plt.title("Swarm Plot of Age by Gender")
plt.show()

# Correlation matrix for numeric columns
corr = dataset.corr(numeric_only=True)

# Heatmap visualizes correlation values
sns.heatmap(corr, annot=True)
plt.title("Correlation Heatmap")
plt.show()



# ============================================================
# ASSIGNMENT 9: DATA VISUALIZATION II - BOXPLOT
# ============================================================

import seaborn as sns
import matplotlib.pyplot as plt

# Load Titanic dataset
dataset = sns.load_dataset("titanic")

print(dataset.head())

# Boxplot of age according to gender and survival
sns.boxplot(
    x="sex",
    y="age",
    hue="survived",
    data=dataset
)

plt.title("Age Distribution by Gender and Survival")
plt.xlabel("Gender")
plt.ylabel("Age")
plt.show()

print("Boxplot shows median, quartiles, spread and outliers.")
print("hue='survived' separates survived and non-survived passengers.")
print("Outliers are shown as points outside whiskers.")



# ============================================================
# ASSIGNMENT 10: IRIS FEATURE TYPES, HISTOGRAMS AND BOXPLOTS
# ============================================================

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Load Iris dataset from sklearn
iris = load_iris()

# Convert feature data into DataFrame
df = pd.DataFrame(
    data=iris.data,
    columns=iris.feature_names
)

# Convert numeric target values 0,1,2 into species names
df["species"] = pd.Categorical.from_codes(
    iris.target,
    iris.target_names
)

print(df.head())

# Display datatype of every feature
print(df.dtypes)

print("Sepal and petal measurements are numeric float values.")
print("Species is nominal/categorical.")

# Store numeric feature names
features = iris.feature_names

# Create 2x2 grid for histograms
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

fig.suptitle("Histograms of Iris Features")

# Convert 2D axes array into 1D list for easy loop
axes = axes.flatten()

# Plot histogram for each feature
for i, col in enumerate(features):
    sns.histplot(df[col], kde=True, ax=axes[i])
    axes[i].set_title("Histogram of " + col)

plt.tight_layout()
plt.show()

# Create 2x2 grid for boxplots
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

fig.suptitle("Boxplots of Iris Features")

axes = axes.flatten()

# Plot boxplot of each feature species-wise
for i, col in enumerate(features):
    sns.boxplot(
        x="species",
        y=col,
        data=df,
        hue="species",
        ax=axes[i],
        legend=False
    )

    axes[i].set_title("Boxplot of " + col)

plt.tight_layout()
plt.show()

print("Sepal width usually shows the most noticeable outliers.")
print("Petal length and petal width clearly separate Iris-setosa from other species.")
print("Boxplots help identify median, quartiles, spread and outliers.")



# ============================================================
# ASSIGNMENT 11: IMPALA DATABASE OPERATIONS
# SQLite used locally for executable practice
# ============================================================

import sqlite3

# Real Impala needs Hadoop + Impala cluster.
# SQLite is used here to run database commands locally.
conn = sqlite3.connect("practice.db")

# Cursor executes SQL queries and fetches results
cursor = conn.cursor()

print("Connected to Database")

# In real Impala, commands would be:
# CREATE DATABASE IF NOT EXISTS EmployeeDB;
# USE EmployeeDB;

# Create Employees table if it does not already exist
create_table_query = """
CREATE TABLE IF NOT EXISTS Employees (
    EmpID INTEGER PRIMARY KEY,
    Name VARCHAR(100),
    Department VARCHAR(50),
    Salary DECIMAL(10,2)
)
"""

cursor.execute(create_table_query)

print("Table Created")

# Delete previous data so rerunning code does not duplicate rows
cursor.execute("DELETE FROM Employees")

# Insert query with placeholders
insert_query = """
INSERT INTO Employees (EmpID, Name, Department, Salary)
VALUES (?, ?, ?, ?)
"""

# Data to insert into table
data = [
    (101, "Pranav", "Data Science", 85000.00),
    (102, "Aditi", "Engineering", 92000.00),
    (103, "Rohan", "Data Science", 78000.00),
    (104, "Sneha", "HR", 60000.00)
]

# executemany inserts multiple rows at once
cursor.executemany(insert_query, data)

# commit permanently saves changes
conn.commit()

print("Data Inserted")

# Select all rows from table
cursor.execute("SELECT * FROM Employees")

print("All Employees:")

# fetchall gets all selected records
for row in cursor.fetchall():
    print(row)

# WHERE filters rows based on condition
cursor.execute("SELECT Name, Salary FROM Employees WHERE Department = 'Data Science'")

print("Data Science Employees:")

for row in cursor.fetchall():
    print(row)

# GROUP BY groups rows department-wise and AVG calculates average salary
cursor.execute("SELECT Department, AVG(Salary) FROM Employees GROUP BY Department")

print("Average Salary Department-wise:")

for row in cursor.fetchall():
    print("Department:", row[0], "Average Salary:", row[1])

# Close cursor and connection
cursor.close()

conn.close()

print("Connection Closed")
