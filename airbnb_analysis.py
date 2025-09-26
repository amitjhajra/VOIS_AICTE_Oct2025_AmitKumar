
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


# 1. Load Dataset

file_path = "1730285881-Airbnb_Open_Data.xlsx" 
df = pd.read_excel(file_path, sheet_name="in")

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())


# 2. Data Cleaning

# Fill missing 'reviews per month' with 0 if present
if 'reviews per month' in df.columns:
    df['reviews per month'] = df['reviews per month'].fillna(0)

essential_cols = [c for c in ['host name', 'name'] if c in df.columns]
df.dropna(subset=essential_cols, inplace=True)


for col in ['country code', 'license']:
    if col in df.columns:
        df.drop(col, axis=1, inplace=True)

# Price cleaning
def clean_price(value):
    s = str(value)
    s = s.replace('$', '').replace(',', '')
    return pd.to_numeric(s, errors='coerce')

if 'price' in df.columns:
    df['price'] = df['price'].apply(clean_price)
    df.dropna(subset=['price'], inplace=True)

# Convert availability and reviews columns
if 'availability 365' in df.columns:
    df['availability 365'] = pd.to_numeric(df['availability 365'], errors='coerce')
    df['estimated occupancy'] = 365 - df['availability 365']

if 'number of reviews' in df.columns:
    df['number of reviews'] = pd.to_numeric(df['number of reviews'], errors='coerce').fillna(0).astype(int)

if 'last review' in df.columns:
    df['last review'] = pd.to_datetime(df['last review'], errors='coerce')


# 3. Output folder for plots

plots_dir = "airbnb_plots"
os.makedirs(plots_dir, exist_ok=True)

# 4. Exploratory Data Analysis


# (A) Listings by Borough
if 'neighbourhood group' in df.columns:
    plt.figure(figsize=(10,6))
    sns.countplot(y='neighbourhood group', data=df,
                  order=df['neighbourhood group'].value_counts().index)
    plt.title("Number of Airbnb Listings in Each Borough")
    plt.xlabel("Number of Listings")
    plt.ylabel("Borough")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "listings_by_borough.png"))
    plt.show()

# (B) Distribution of Room Types
if 'room type' in df.columns:
    plt.figure(figsize=(10,6))
    sns.countplot(x='room type', data=df,
                  order=df['room type'].value_counts().index)
    plt.title("Distribution of Room Types")
    plt.xlabel("Room Type")
    plt.ylabel("Number of Listings")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "room_type_distribution.png"))
    plt.show()

# (C) Price Distribution (log scale)
if 'price' in df.columns:
    plt.figure(figsize=(12,6))
    sns.histplot(df['price'], bins=50, kde=True, log_scale=True)
    plt.title("Distribution of Airbnb Listing Prices (Log Scale)")
    plt.xlabel("Price (USD)")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "price_distribution.png"))
    plt.show()

# (D) Price vs Neighbourhood (boxplot + average)
if 'price' in df.columns and 'neighbourhood' in df.columns:
    top_nbhd = df['neighbourhood'].value_counts().nlargest(15).index.tolist()
    df_top = df[df['neighbourhood'].isin(top_nbhd)]

    plt.figure(figsize=(12,6))
    sns.boxplot(x="neighbourhood", y="price", data=df_top, showfliers=False)
    plt.title("Price Distribution across Top 15 Neighbourhoods")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "price_by_neighbourhood.png"))
    plt.show()

    avg_price = df.groupby('neighbourhood')['price'].mean().dropna().sort_values(ascending=False).head(20)
    plt.figure(figsize=(12,6))
    avg_price.plot(kind="bar")
    plt.title("Top 20 Neighbourhoods by Average Price")
    plt.ylabel("Average Price")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "avg_price_by_neighbourhood.png"))
    plt.show()

# (E) Reviews vs Occupancy
if 'number of reviews' in df.columns and 'estimated occupancy' in df.columns:
    sub = df[['number of reviews','estimated occupancy']].dropna()
    corr = sub['number of reviews'].corr(sub['estimated occupancy'])
    plt.figure(figsize=(8,6))
    plt.scatter(sub['number of reviews'], sub['estimated occupancy'], alpha=0.4, s=10)
    plt.title(f"Reviews vs Occupancy (corr={corr:.2f})")
    plt.xlabel("Number of Reviews")
    plt.ylabel("Estimated Occupancy (365 - availability 365)")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "reviews_vs_occupancy.png"))
    plt.show()
    print("Correlation (reviews vs occupancy):", corr)

# (F) Top 20 Neighbourhoods by Number of Listings
if 'neighbourhood' in df.columns:
    counts = df['neighbourhood'].value_counts().head(20)
    plt.figure(figsize=(12,6))
    counts.plot(kind="bar")
    plt.title("Top 20 Neighbourhoods by Number of Listings")
    plt.ylabel("Number of Listings")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "top20_neighbourhood_counts.png"))
    plt.show()

# (G) Seasonality (reviews by month)
if 'last review' in df.columns:
    df_reviews = df.dropna(subset=['last review']).copy()
    df_reviews['review month'] = df_reviews['last review'].dt.month
    month_counts = df_reviews['review month'].value_counts().sort_index()
    plt.figure(figsize=(10,5))
    month_counts.plot(marker="o")
    plt.title("Reviews by Month (Seasonality Proxy)")
    plt.xlabel("Month (1=Jan)")
    plt.ylabel("Number of Reviews")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "reviews_by_month.png"))
    plt.show()

# (H) Price vs Number of Reviews (extra insight)
if 'price' in df.columns and 'number of reviews' in df.columns:
    subset = df[(df['price']>0) & (df['price']<1000)]
    plt.figure(figsize=(8,6))
    plt.scatter(subset['price'], subset['number of reviews'], alpha=0.4, s=10)
    plt.title("Price vs Number of Reviews (Price < 1000 USD)")
    plt.xlabel("Price")
    plt.ylabel("Number of Reviews")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "price_vs_reviews.png"))
    plt.show()

print("\n✅ Analysis complete. All plots saved in:", plots_dir)
