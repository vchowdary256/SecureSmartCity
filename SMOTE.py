import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from collections import Counter


# ==========================================================
# 1. Configuration
# ==========================================================

INPUT_FILE = "Sensor_Alarm_Dataset.csv"

OUTPUT_DIR = "SMOTE_Results"

TARGET_COLUMN = "Alarm Type"

TEST_SIZE = 0.20
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================================
# 2. Load CSV Dataset
# ==========================================================

df = pd.read_csv(INPUT_FILE)

print("\n========== ORIGINAL DATASET ==========")

print("Dataset Shape:", df.shape)

print("\nDataset Columns:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())


# ==========================================================
# 3. Handle Missing Values
# ==========================================================

# Remove duplicate records
df = df.drop_duplicates()

# Remove rows with missing target labels
df = df.dropna(subset=[TARGET_COLUMN])

# Separate numerical and categorical columns
numerical_columns = df.select_dtypes(
    include=[np.number]
).columns.tolist()

categorical_columns = df.select_dtypes(
    include=["object", "category"]
).columns.tolist()

# Exclude target column
if TARGET_COLUMN in numerical_columns:
    numerical_columns.remove(TARGET_COLUMN)

if TARGET_COLUMN in categorical_columns:
    categorical_columns.remove(TARGET_COLUMN)

# Fill numerical missing values
for col in numerical_columns:
    df[col] = df[col].fillna(df[col].median())

# Fill categorical missing values
for col in categorical_columns:
    df[col] = df[col].fillna(
        df[col].mode()[0]
    )


# ==========================================================
# 4. Encode Categorical Features
# ==========================================================

X = df.drop(columns=[TARGET_COLUMN]).copy()

y = df[TARGET_COLUMN].copy()

# One-hot encoding for categorical features
X = pd.get_dummies(
    X,
    columns=X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist(),
    dtype=int
)

# Encode target labels
label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)


# ==========================================================
# 5. Split Training and Testing Data
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y_encoded,

    test_size=TEST_SIZE,

    random_state=RANDOM_STATE,

    stratify=y_encoded

)


# ==========================================================
# 6. Feature Normalization
# ==========================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)


# ==========================================================
# 7. Original Class Distribution
# ==========================================================

print("\n========== BEFORE SMOTE ==========")

before_distribution = Counter(y_train)

for class_id, count in sorted(before_distribution.items()):

    label = label_encoder.inverse_transform(
        [class_id]
    )[0]

    print(label, ":", count)


# ==========================================================
# 8. SMOTE Balancing
# ==========================================================

minority_counts = Counter(y_train)

# Adapt k_neighbors for small minority classes
minimum_samples = min(minority_counts.values())

if minimum_samples < 2:

    raise ValueError(
        "SMOTE requires at least 2 training samples "
        "in every class. Collect more samples or "
        "consider RandomOverSampler."
    )

k_neighbors = min(5, minimum_samples - 1)

smote = SMOTE(

    sampling_strategy="auto",

    random_state=RANDOM_STATE,

    k_neighbors=k_neighbors

)

X_train_balanced, y_train_balanced = smote.fit_resample(

    X_train_scaled,

    y_train

)


# ==========================================================
# 9. Balanced Class Distribution
# ==========================================================

print("\n========== AFTER SMOTE ==========")

after_distribution = Counter(y_train_balanced)

for class_id, count in sorted(after_distribution.items()):

    label = label_encoder.inverse_transform(
        [class_id]
    )[0]

    print(label, ":", count)


# ==========================================================
# 10. Save Balanced Training Dataset
# ==========================================================

balanced_df = pd.DataFrame(

    X_train_balanced,

    columns=X.columns

)

balanced_df[TARGET_COLUMN] = label_encoder.inverse_transform(
    y_train_balanced
)

balanced_df.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "SMOTE_Balanced_Training.csv"
    ),

    index=False

)


# ==========================================================
# 11. Save Testing Dataset (Unbalanced Original Distribution)
# ==========================================================

testing_df = pd.DataFrame(

    X_test_scaled,

    columns=X.columns

)

testing_df[TARGET_COLUMN] = label_encoder.inverse_transform(
    y_test
)

testing_df.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "Original_Testing.csv"
    ),

    index=False

)


# ==========================================================
# 12. Plot Before and After SMOTE
# ==========================================================

class_names = label_encoder.classes_

before_counts = [
    before_distribution.get(i, 0)
    for i in range(len(class_names))
]

after_counts = [
    after_distribution.get(i, 0)
    for i in range(len(class_names))
]

x = np.arange(len(class_names))

width = 0.35

plt.figure(figsize=(12, 6))

plt.bar(
    x - width / 2,
    before_counts,
    width,
    label="Before SMOTE"
)

plt.bar(
    x + width / 2,
    after_counts,
    width,
    label="After SMOTE"
)

plt.xlabel(
    "Class Labels",
    fontweight="bold",
    fontname="Times New Roman"
)

plt.ylabel(
    "Number of Samples",
    fontweight="bold",
    fontname="Times New Roman"
)

plt.title(
    "Class Distribution Before and After SMOTE",
    fontweight="bold",
    fontname="Times New Roman"
)

plt.xticks(
    x,
    class_names,
    rotation=45
)

plt.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, 1.15),
    ncol=2
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "SMOTE_Class_Distribution.png"
    ),
    dpi=300
)

plt.close()


# ==========================================================
# 13. Save Class Distribution Report
# ==========================================================

report = pd.DataFrame({

    "Class": class_names,

    "Before_SMOTE": before_counts,

    "After_SMOTE": after_counts

})

report.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "SMOTE_Class_Report.csv"
    ),

    index=False

)


# ==========================================================
# 14. Final Results
# ==========================================================

print("\n========== SMOTE COMPLETED ==========")

print("Original Dataset:", df.shape)

print("Training Dataset Before SMOTE:", X_train.shape)

print("Training Dataset After SMOTE:", X_train_balanced.shape)

print("Testing Dataset:", X_test.shape)

print("\nGenerated Files:")

print("1. SMOTE_Balanced_Training.csv")

print("2. Original_Testing.csv")

print("3. SMOTE_Class_Distribution.png")

print("4. SMOTE_Class_Report.csv")

print("\nResults saved in:", OUTPUT_DIR)
