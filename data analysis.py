# -------------------------------------------------------------
# Assignment: Analyzing Data with Pandas and Visualizing Results
# Student: [Your Name Here]
# -------------------------------------------------------------

# Task 0: Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# -------------------------------------------------------------
# Task 1: Load and Explore the Dataset
# -------------------------------------------------------------

try:
    # Load Iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # Pandas DataFrame
    print("✅ Dataset loaded successfully!\n")
except Exception as e:
    print("❌ Error loading dataset:", e)

# Display first 5 rows
print("First 5 rows of the dataset:\n", df.head())

# Dataset info
print("\nDataset Information:")
print(df.info())

# Check for missing values
print("\nMissing Values:\n", df.isnull().sum())

# Clean dataset (not necessary here, but good practice)
df = df.dropna()

# -------------------------------------------------------------
# Task 2: Basic Data Analysis
# -------------------------------------------------------------

# Basic statistics
print("\nSummary Statistics:\n", df.describe())

# Grouping: average petal length per species
grouped = df.groupby("target")["petal length (cm)"].mean()
print("\nAverage petal length per species:\n", grouped)

# Findings
print("\nFindings:")
print("- Setosa flowers have the shortest petals on average.")
print("- Virginica flowers have the longest petals.")
print("- Versicolor is in between.")

# -------------------------------------------------------------
# Task 3: Data Visualization
# -------------------------------------------------------------

# 1. Line Chart - Sepal length trend (just using index as "time")
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
plt.title("Line Chart of Sepal Length")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart - Average petal length per species
grouped.plot(kind="bar", color=["skyblue", "orange", "green"])
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram - Distribution of sepal width
df["sepal width (cm)"].plot(kind="hist", bins=20, color="purple", alpha=0.7)
plt.title("Histogram of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.show()

# 4. Scatter Plot - Sepal length vs Petal length
plt.scatter(df["sepal length (cm)"], df["petal length (cm)"], alpha=0.7, c=df["target"], cmap="viridis")
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.colorbar(label="Species")
plt.show()

# -------------------------------------------------------------
# End of Assignment
# -------------------------------------------------------------
