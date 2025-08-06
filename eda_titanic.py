import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("titanic.csv")
print("First 5 rows:\n", df.head())

# Dataset Info
print("\nDataset Info:")
df.info()

# Missing Values
print("\nMissing Values:\n", df.isnull().sum())

# Summary Stats
print("\nSummary Statistics:\n", df.describe())

# Histogram
df.hist(figsize=(12, 8))
plt.tight_layout()
plt.show()

# Boxplot: Age by Pclass
sns.boxplot(x='Pclass', y='Age', data=df)
plt.title("Boxplot: Age vs Pclass")
plt.show()

# Correlation Heatmap
correlation = df.corr()
sns.heatmap(correlation, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# Skewness
print("\nSkewness:\n", df.skew())
