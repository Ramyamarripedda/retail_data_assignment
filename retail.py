import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# -----------------------------
# Create Synthetic Dataset
# -----------------------------

np.random.seed(42)

categories = ['Electronics', 'Clothing', 'Groceries']

data = {
    "date": pd.date_range(start="2025-01-01", periods=45),
    "category": np.random.choice(categories, 45),
    "units_sold": np.random.randint(5, 100, 45),
    "revenue": np.random.randint(1000, 50000, 45),
    "discount_pct": np.random.randint(0, 40, 45)
}

df = pd.DataFrame(data)

print(df.head())

# -----------------------------
# Plot 1: Histogram of units_sold
# -----------------------------

def plot_units_histogram(df):
    plt.figure(figsize=(8,5))

    sns.histplot(
        data=df,
        x='units_sold',
        bins=20,
        kde=True
    )

    plt.title('Distribution of Units Sold')
    plt.xlabel('Units Sold')
    plt.ylabel('Frequency')

    plt.show()


# -----------------------------
# Plot 2: Histogram by Category
# -----------------------------

def plot_units_histogram_hue(df):
    plt.figure(figsize=(8,5))

    sns.histplot(
        data=df,
        x='units_sold',
        hue='category',
        bins=20,
        kde=True
    )

    plt.title('Units Sold Distribution by Category')
    plt.xlabel('Units Sold')
    plt.ylabel('Frequency')

    plt.show()


# -----------------------------
# Plot 3: Box Plot of Revenue
# -----------------------------

def plot_revenue_boxplot(df):
    plt.figure(figsize=(8,5))

    sns.boxplot(
        data=df,
        x='category',
        y='revenue'
    )

    plt.title('Revenue Distribution by Category')
    plt.xlabel('Category')
    plt.ylabel('Revenue')

    plt.show()


# -----------------------------
# Plot 4: Scatter Plot
# -----------------------------

def plot_scatter(df):
    plt.figure(figsize=(8,5))

    sns.scatterplot(
        data=df,
        x='units_sold',
        y='revenue',
        hue='category'
    )

    plt.title('Units Sold vs Revenue')
    plt.xlabel('Units Sold')
    plt.ylabel('Revenue')

    plt.show()


# -----------------------------
# Compute IQR Outlier Bounds
# -----------------------------

def compute_outlier_bounds(df):

    Q1 = df['revenue'].quantile(0.25)
    Q3 = df['revenue'].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    print(f"Q1: {Q1}")
    print(f"Q3: {Q3}")
    print(f"IQR: {IQR}")

    print(
        f"Revenue outlier bounds → Lower: {lower_bound:.2f}, Upper: {upper_bound:.2f}"
    )


# -----------------------------
# Main Execution
# -----------------------------

if __name__ == "__main__":

    plot_units_histogram(df)

    plot_units_histogram_hue(df)

    plot_revenue_boxplot(df)

    plot_scatter(df)

    compute_outlier_bounds(df)