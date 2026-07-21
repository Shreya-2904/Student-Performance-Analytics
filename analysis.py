import pandas as pd

# Load dataset
df = pd.read_csv("data/StudentPerformanceFactors.csv")

print("\n========== FIRST 5 ROWS ==========\n")
print(df.head())

print("\n========== DATASET SHAPE ==========\n")
print(df.shape)

print("\n========== COLUMN NAMES ==========\n")
print(df.columns)

print("\n========== DATASET INFO ==========\n")
df.info()

print("\n========== STATISTICAL SUMMARY ==========\n")
print(df.describe())

print("\n========== MISSING VALUES ==========\n")

missing_values = df.isnull().sum()

missing_percentage = (missing_values / len(df)) * 100

missing_df = pd.DataFrame({
    "Missing Values": missing_values,
    "Percentage": missing_percentage
})

print(missing_df[missing_df["Missing Values"] > 0])

print("\n========== DUPLICATE ROWS ==========\n")

duplicates = df.duplicated().sum()

print(f"Number of duplicate rows: {duplicates}")

print("\n========== DATA TYPES ==========\n")

print(df.dtypes)