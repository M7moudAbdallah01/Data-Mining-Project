from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "dataset" / "merged_movies-1.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "processed_data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = OUTPUT_DIR / "movie_cleaned.csv"


print("=" * 60)
print("MOVIE RECOMMENDATION - DATA PREPROCESSING")
print("=" * 60)

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}\n"
        "Make sure merged_movies-1.csv is inside the dataset folder."
    )

df = pd.read_csv(DATASET_PATH)

print("\n[1] Dataset loaded successfully!")
print(f"Rows: {df.shape[0]:,}")
print(f"Columns: {df.shape[1]}")

#outlier detection 
invalid_ratings = df[
    (df["rating"] < 0.5) |
    (df["rating"] > 5.0)
]

valid_rating_values = [
    0.5, 1.0, 1.5, 2.0, 2.5,
    3.0, 3.5, 4.0, 4.5, 5.0
]

unexpected_ratings = df[
    ~df["rating"].isin(valid_rating_values)
]

print("\nOUTLIER DETECTION")
print("Invalid ratings:", len(invalid_ratings))
print("Unexpected rating values:", len(unexpected_ratings))
print("No valid ratings were removed as outliers.")

# Dataset Information

print("\n[2] Column Names and Data Types:")
print(df.dtypes)
print("\n[3] Dataset Preview:")
print(df.head())


# Check Missing Values

print("\n[4] Missing Values:")
missing_values = df.isnull().sum()
print(missing_values)
print(f"\nTotal missing values: {missing_values.sum():,}")

#Check Duplicates

print("\n[5] Duplicate Records:")

duplicate_count = df.duplicated().sum()

print(f"Full duplicate rows: {duplicate_count:,}")

# Check whether a user rated the same movie more than once
duplicate_user_movies = df.duplicated(
    subset=["userId", "movieId"]
).sum()

print(
    "Repeated user-movie pairs: "
    f"{duplicate_user_movies:,}"
)


# Dataset Analysis

print("\n[6] Dataset Statistics:")
print(f"Unique Users: {df['userId'].nunique():,}")
print(f"Unique Movies: {df['movieId'].nunique():,}")
print(f"Unique Movie Titles: {df['title'].nunique():,}")
print("\nRating Distribution:")
print(df["rating"].value_counts().sort_index())



print("\n[7] Data Cleaning:")

original_rows = len(df)

# Remove exact duplicate rows
df = df.drop_duplicates()

# Remove rows missing essential information
required_columns = [
    "userId",
    "movieId",
    "rating",
    "title"
]

df = df.dropna(subset=required_columns)

# Clean text columns
df["title"] = df["title"].astype(str).str.strip()

if "genres" in df.columns:
    df["genres"] = (
        df["genres"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )

cleaned_rows = len(df)

print(f"Rows before cleaning: {original_rows:,}")
print(f"Rows after cleaning: {cleaned_rows:,}")
print(f"Rows removed: {original_rows - cleaned_rows:,}")




# Prepare  Columns

required_project_columns = [
    "userId",
    "movieId",
    "rating",
    "title"
]

if "genres" in df.columns:
    required_project_columns.append("genres")

df = df[required_project_columns].copy()

print("\n[8] Selected Project Columns:")
print(df.columns.tolist())

df.to_csv(OUTPUT_PATH, index=False)

print("\n[9] Cleaned Dataset Saved Successfully!")
print(f"Output file: {OUTPUT_PATH}")
print("\n" + "=" * 60)
print("=" * 60)
print(f"Final Rows: {len(df):,}")
print(f"Final Columns: {len(df.columns)}")
print(f"Unique Users: {df['userId'].nunique():,}")
print(f"Unique Movies: {df['movieId'].nunique():,}")

liked_movies = df[df["rating"] >= 4]

print("\nMovies with Rating >= 4:")
print(f"Liked Movie Ratings: {len(liked_movies):,}")
print(f"Users with liked movies: {liked_movies['userId'].nunique():,}")
print(f"Unique liked movies: {liked_movies['movieId'].nunique():,}")
print("\nPreprocessing completed successfully!")
print("=" * 60)