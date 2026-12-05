import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

file1 = "Unemployment in India.csv"
file2 = "Unemployment_Rate_upto_11_2020.csv"

def read_and_clean(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df

df1 = read_and_clean(file1)
df2 = read_and_clean(file2)

if "Region.1" in df2.columns and "Area" not in df2.columns:
    df2 = df2.rename(columns={"Region.1": "Geographic Region"})

if "Area" not in df1.columns and "Area" not in df2.columns:
    if "Region" in df1.columns:
        df1 = df1.rename(columns={"Region": "Area"})
    if "Region" in df2.columns:
        df2 = df2.rename(columns={"Region": "Area"})

for df in (df1, df2):
    if "Date" not in df.columns and "date" in df.columns:
        df["Date"] = pd.to_datetime(df["date"], errors="coerce")
    elif "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"].astype("string").str.strip(), format="%d-%m-%Y", errors="coerce")
    else:
        possible = [c for c in df.columns if "date" in c.lower()]
        if possible:
            df["Date"] = pd.to_datetime(df[possible[0]], errors="coerce")
        else:
            raise KeyError(f"No date column found in {df.columns.tolist()}")

needed = "Estimated Unemployment Rate (%)"
if needed not in df1.columns and "Estimated Unemployment Rate (%)" in df2.columns:
    pass

df1 = df1.dropna(subset=["Date"])
df2 = df2.dropna(subset=["Date"])

common_cols = set(df1.columns) & set(df2.columns)
use_cols = list(common_cols & set([
    "Date",
    "Area",
    "Frequency",
    "Estimated Unemployment Rate (%)",
    "Estimated Employed",
    "Estimated Labour Participation Rate (%)",
    "longitude",
    "latitude"
]))
if "Estimated Unemployment Rate (%)" not in use_cols:
    for col in df1.columns:
        if "Unemployment" in col:
            use_cols.append(col)
            break

df = pd.concat([df1, df2], ignore_index=True, sort=False)
df.columns = df.columns.str.strip()
if "Region" in df.columns and "Area" not in df.columns:
    df = df.rename(columns={"Region": "Area"})

if "Estimated Unemployment Rate (%)" not in df.columns:
    unemployment_col = [c for c in df.columns if "Unemployment" in c]
    if unemployment_col:
        df = df.rename(columns={unemployment_col[0]: "Estimated Unemployment Rate (%)"})
    else:
        raise KeyError("No unemployment rate column found")

df = df.dropna(subset=["Estimated Unemployment Rate (%)", "Date"])
df = df.sort_values("Date").reset_index(drop=True)
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month_name().str.slice(0,3)

print("Dataset loaded:", df.shape)
print(df[["Date", "Area", "Estimated Unemployment Rate (%)"]].head())

plt.figure(figsize=(12,5))
overall = df.groupby("Date")["Estimated Unemployment Rate (%)"].mean()
plt.plot(overall.index, overall.values, linewidth=1.5)
plt.title("Average of Dataset Observations: Unemployment Rate Over Time")
plt.xlabel("Date")
plt.ylabel("Estimated Unemployment Rate (%)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

if "Area" in df.columns:
    top_areas = df.groupby("Region")["Estimated Unemployment Rate (%)"].mean().sort_values(ascending=False).head(10)
    plt.figure(figsize=(10,6))
    top_areas.plot(kind="bar")
    plt.title("Top 10 States and Regions by Average Unemployment Rate")
    plt.ylabel("Average Estimated Unemployment Rate (%)")
    plt.tight_layout()
    plt.show()

plt.figure(figsize=(12,6))
sns.lineplot(data=df, x="Date", y="Estimated Unemployment Rate (%)", hue="Region", estimator="mean", legend=False)
plt.title("Region-wise Trend (many lines shown)")
plt.xlabel("Date")
plt.ylabel("Estimated Unemployment Rate (%)")
plt.tight_layout()
plt.show()

plt.figure(figsize=(10,5))
sns.histplot(df["Estimated Unemployment Rate (%)"], bins=30, kde=True)
plt.title("Distribution of Estimated Unemployment Rate")
plt.xlabel("Estimated Unemployment Rate (%)")
plt.tight_layout()
plt.show()

yearly = df.groupby("Year")["Estimated Unemployment Rate (%)"].mean()
plt.figure(figsize=(10,5))
yearly.plot(marker="o")
plt.title("Yearly Average Unemployment Rate")
plt.xlabel("Year")
plt.ylabel("Estimated Unemployment Rate (%)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

pivot = df.pivot_table(index="Year", columns="Region", values="Estimated Unemployment Rate (%)", aggfunc="mean")
if pivot.shape[1] <= 30:
    plt.figure(figsize=(12,8))
    sns.heatmap(pivot, cmap="viridis", cbar_kws={"label":"Unemployment Rate (%)"})
    plt.title("Heatmap: Year vs Region (Avg Unemployment Rate)")
    plt.tight_layout()
    plt.show()

corr_df = df.select_dtypes(include=[np.number]).corr()
if not corr_df.empty:
    plt.figure(figsize=(8,6))
    sns.heatmap(corr_df, annot=True, fmt=".2f")
    plt.title("Correlation (numeric columns)")
    plt.tight_layout()
    plt.show()

output_summary = {
    "rows": len(df),
    "columns": df.shape[1],
    "start_date": df["Date"].min(),
    "end_date": df["Date"].max(),
    "regions_count": df["Region"].nunique() if "Region" in df.columns else None
}
print("Summary:", output_summary)

df.to_csv("unemployment_combined_cleaned.csv", index=False)
print("Cleaned merged file written: unemployment_combined_cleaned.csv")
