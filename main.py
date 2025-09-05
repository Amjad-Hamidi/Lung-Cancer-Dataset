import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import boxcox

# 1- Load Dataset
df = pd.read_csv("./Lung Cancer_dirty.csv")

# remove extra column if present (Unnamed: 0)
if 'Unnamed: 0' in df.columns:
    df.drop(columns=['Unnamed: 0'], inplace=True)

# --------------------------------------------------
# Introduction
print("=== Introduction ===")
print("This project analyzes a Lung Cancer dataset using Python to identify missing, noisy, and inconsistent data.")

# --------------------------------------------------
# Dataset Description
print("\n=== Dataset Description ===")
print(f"Number of rows: {df.shape[0]}")
print(f"Number of columns: {df.shape[1]}")
print("\nColumn types:\n", df.dtypes)

# --------------------------------------------------
# Head of Dataset
print("\n=== Head Of DataSet ===")
print(df.head(8))
# --------------------------------------------------
# Tail of Dataset
print("\n=== Tail Of Dataset ===")
print(df.tail(8))

# --------------------------------------------------
# Attributes Samples (3 few rows)
print("\n=== Attributes Samples ===")
print(df.sample(3))

# --------------------------------------------------
# Understanding the Dataset
print("\n=== Understanding the Dataset ===")
print(df.describe(include='all'))

# Central tendency for numeric columns
print("\nMean Values (numeric only):\n", df.select_dtypes(include=[np.number]).mean())

# Skewness for numeric columns
print("\nSkewness (numeric only):\n", df.select_dtypes(include=[np.number]).skew())

# Biasing: Distribution of categorical values
print("\nValue Counts for Categorical Columns:")
for col in df.select_dtypes(include=['object']).columns:
    print(f"\n{col}:\n", df[col].value_counts().head())

# --------------------------------------------------
# Problems in the Dataset
print("\n=== Problems in the Dataset ===")

# Missing values
missing = df.isnull().sum()
print("\nMissing Values per Column:\n", missing[missing > 0])

# Duplicates with their indexes
duplicates = df[df.duplicated(keep=False)]

if not duplicates.empty:
    print(f"\nNumber of duplicate rows (including all repeats): {duplicates.shape[0]}")
    grouped = duplicates.groupby(list(df.columns)).apply(lambda x: list(x.index))
    print("\n=== Duplicate Rows and Their Indexes ===")
    for row_values, idx_list in grouped.items():
        print(f"Row: {row_values}\nIndexes: {idx_list}\n")
else:
    print("\nNo duplicate rows found.")

# Noisy Data: check anomalies
print("\n=== Noisy Data Samples ===")
for col in df.select_dtypes(include=['object']).columns:
    noisy_values = df[df[col].astype(str).str.contains("b'|\\?|Unknown|abcd", na=False)]
    if not noisy_values.empty:
        print(f"\nColumn: {col}\n", noisy_values.head(10))

# Inconsistent Data: Negative/Unrealistic values
print("\n=== Inconsistent Values ===")
age_issues = df[(df['age'] < 0) | (df['age'] > 120)]
bmi_issues = df[(df['bmi'] < 10) | (df['bmi'] > 80)]
print("\nInvalid Ages:\n", age_issues.head(10))
print("\nInvalid BMI:\n", bmi_issues.head(10))

# Outliers detection (simple)
for col in ["age", "bmi", "cholesterol_level"]:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    print("IQR for", col, "is", iqr)
    outliers = df[(df[col] < (q1 - 1.5 * iqr)) | (df[col] > (q3 + 1.5 * iqr))]
    print(f"\nOutliers in {col}: {outliers.shape[0]}")
    if outliers.shape[0] > 0:
        print(outliers[[col]].head(10))  


# --------------------------------------------------
# Visualization Section
print("\n=== Visualization of Outliers with Boxplots ===")

# Boxplot for Age
sns.boxplot(x=df["age"])
plt.title("Boxplot of Age")
plt.show()

# Boxplot for BMI
sns.boxplot(x=df["bmi"])
plt.title("Boxplot of BMI")
plt.show()

# Boxplot for Cholesterol
sns.boxplot(x=df["cholesterol_level"])
plt.title("Boxplot of Cholesterol Level")
plt.show()

# Boxplot by Gender for Cholesterol (example categorical split)
sns.boxplot(x="gender", y="cholesterol_level", data=df)
plt.title("Cholesterol Level by Gender")
plt.show()

print("\n=== End of Project ===")

# Show the DataFrame
print(df.info())

# Describe the DataFrame
print(df.describe())

# Display the number of unique values in each column
print(df.nunique())


# Bloxplot for age column
df['age'].hist(bins=50)
plt.title('Histogram for Age')
plt.show()

# Skewness for age
print('Skewness for age: ', df['age'].skew())


# Check for null values
print(df.isnull().sum())

# Check for duplicates
print('Number of duplicate rows: ', df.duplicated().sum())


# Check for invalid values
invalid_ages = df[df['age'] < 0]
print('Invalid age values:\n', invalid_ages)

invalid_bmi = df[(df['bmi'] <= 0) | (df['bmi'] > 100)]
print('Invalid BMI values:\n', invalid_bmi)

# Before filling missing values
print("Before filling:")
print(df.isnull().sum())
# Filling missing values
df['age'] = df['age'].fillna(df['age'].mean())
df['bmi'] = df['bmi'].fillna(df['bmi'].mean())
df['cholesterol_level'] = df['cholesterol_level'].fillna(df['cholesterol_level'].mean())
df['gender'] = df['gender'].fillna(df['gender'].mode()[0])
df['smoking_status'] = df['smoking_status'].fillna(df['smoking_status'].mode()[0])
# After filling missing values
print("\nAfter filling:")
print(df.isnull().sum())



# Remove duplicate rows
print("\nBefore removing duplicates:", df.duplicated().sum())
df = df.drop_duplicates()
print("After removing duplicates:", df.duplicated().sum())


# Function to cap outliers using IQR
def cap_outliers(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return np.where(series < lower, lower, np.where(series > upper, upper, series))

for col in ['age', 'bmi', 'cholesterol_level']:
    df[col] = cap_outliers(df[col])

# Check skewness before
print("\nSkewness before:")
print(df[['age', 'bmi', 'cholesterol_level']].skew())

# Apply transformation (only on positive values)
df['cholesterol_level'], _ = boxcox(df['cholesterol_level'] + 1)

# Check skewness after
print("\nSkewness after:")
print(df[['age', 'bmi', 'cholesterol_level']].skew())

