import pandas as pd
from pandas.api.types import is_string_dtype

# Load dataset
df = pd.read_csv("data/StudentPerformanceFactors.csv")

print("Shape before preprocessing:", df.shape)

# Fill missing values in all string columns
for column in df.columns:
    if is_string_dtype(df[column]):
        df[column] = df[column].fillna(df[column].mode()[0])

print("\nMissing Values After Filling:\n")
print(df.isnull().sum())

# Save cleaned dataset
df.to_csv("data/student_cleaned.csv", index=False)

print("\n✅ Cleaned dataset saved successfully!")