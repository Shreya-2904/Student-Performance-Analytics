import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load dataset
df = pd.read_csv("data/StudentPerformanceFactors.csv")
# Distribution of Exam Scores
plt.figure(figsize=(8,5))
plt.hist(df["Exam_Score"], bins=20)
plt.title("Distribution of Exam Scores")
plt.xlabel("Exam Score")
plt.ylabel("Number of Students")
plt.savefig("screenshots/exam_score_distribution.png")
plt.show()

# Relationship between Hours Studied and Exam Score
plt.figure(figsize=(8,5))

plt.scatter(df["Hours_Studied"], df["Exam_Score"])

plt.title("Hours Studied vs Exam Score")
plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")
plt.savefig("screenshots/hours_vs_score.png")
plt.show()

# Relationship between Attendance and Exam Score
plt.figure(figsize=(8,5))
plt.scatter(df["Attendance"], df["Exam_Score"])
plt.title("Attendance vs Exam Score")
plt.xlabel("Attendance")
plt.ylabel("Exam Score")
plt.savefig("screenshots/attendance_vs_score.png")
plt.show()

# Gender Distribution
gender_counts = df["Gender"].value_counts()
plt.figure(figsize=(5,5))
plt.bar(gender_counts.index, gender_counts.values)
plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.savefig("screenshots/gender_distribution.png")
plt.show()

# Correlation between numerical features

numerical_df = df.select_dtypes(include=["int64", "float64"])
correlation_matrix = numerical_df.corr()
print("\nCorrelation Matrix:\n")
print("\nCorrelation with Exam Score:\n")
print(
    correlation_matrix["Exam_Score"]
    .sort_values(ascending=False)
)