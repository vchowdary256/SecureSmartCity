import os
import json
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.special import dawsn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_auc_score
)

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, GRU, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical

warnings.filterwarnings("ignore")

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

INPUT_FILE = "Intrusion_Detection.csv"

# Optional source dataset for transfer learning.
# Use None when a separate source dataset is unavailable.
SOURCE_FILE = None

TARGET_COLUMN = "Label"

OUTPUT_DIR = "GSBDOSTLRU_Results"

TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20

SEQUENCE_LENGTH = 10

POPULATION_SIZE = 5
SBO_ITERATIONS = 5

EPOCHS = 20
BATCH_SIZE = 64

RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)


# ==========================================================
# 2. SUISH ACTIVATION FUNCTION
# ==========================================================

# Provisional smooth Swish-like implementation.
# Replace this equation with your formally defined
# Suish activation function if it differs.

@tf.keras.utils.register_keras_serializable()
def suish_activation(x):
    return x * tf.math.sigmoid(1.5 * x)


# ==========================================================
# 3. DATA PREPROCESSING
# ==========================================================

def load_and_prepare_data(file_path, target_column):

    df = pd.read_csv(file_path)

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.drop_duplicates()

    df = df.dropna(subset=[target_column])

    # Separate features and target
    X = df.drop(columns=[target_column]).copy()
    y = df[target_column].astype(str).copy()

    # Remove identifiers if present.
    # Add other identifier columns here if required.
    possible_ids = [
        "Flow ID", "Flow_ID", "Source IP",
        "Destination IP", "Timestamp"
    ]

    for col in possible_ids:
        if col in X.columns:
            # Keep Timestamp if it is needed for temporal ordering.
            if col != "Timestamp":
                X = X.drop(columns=[col])

    # Convert timestamp into numerical components if available.
    for col in X.columns:
        if "timestamp" in col.lower():
            dt = pd.to_datetime(X[col], errors="coerce")
            if dt.notna().any():
                X[col + "_hour"] = dt.dt.hour
                X[col + "_minute"] = dt.dt.minute
                X[col + "_second"] = dt.dt.second
                X = X.drop(columns=[col])

    # Encode categorical features.
    X = pd.get_dummies(X, dummy_na=True)

    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    # Median imputation
    X = X.fillna(X.median()).fillna(0)

    # Encode target labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    return X.astype(np.float32), y_encoded, label_encoder


# ==========================================================
# 4. CREATE TEMPORAL SEQUENCES
# ==========================================================

def create_sequences(X, y, sequence_length):

    X_sequences = []
    y_sequences = []

    for i in range(len(X) - sequence_length + 1):

        X_sequences.append(
            X[i:i + sequence_length]
        )

        # Label assigned to the final time step.
        y_sequences.append(
            y[i + sequence_length - 1]
        )

    return np.asarray(X_sequences), np.asarray(y_sequences)


# ==========================================================
# 5. DAWSON FUNCTION MODULATION
# ==========================================================

def dawson_modulation(value):

    value = np.clip(value, -5, 5)

    return dawsn(value)


# ==========================================================
# 6. GRU MODEL
# ==========================================================

def build_gsbdostlru(input_shape, num_classes,
                     units, dropout_rate, learning_rate):

    model = Sequential([
        Input(shape=input_shape),

        GRU(
            units=units,
            return_sequences=True,
            activation="tanh"
        ),

        BatchNormalization(),

        Dropout(dropout_rate),

        GRU(
            units=max(16, units // 2),
            return_sequences=False
        ),

        Dense(
            64,
            activation=suish_activation
        ),

        Dropout(dropout_rate),

        Dense(
            num_classes,
            activation="softmax"
        )
    ])

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=learning_rate
    )

    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ==========================================================
# 7. SECRETARY BIRD OPTIMIZATION WITH DAWSON MODULATION
# ==========================================================

# Search dimensions:
# [learning rate, GRU units, dropout]

LOWER_BOUND = np.array([0.0001, 32, 0.10])
UPPER_BOUND = np.array([0.01, 128, 0.50])


def decode_solution(solution):

    learning_rate = float(solution[0])
    units = int(round(solution[1] / 8) * 8)
    dropout = float(solution[2])

    units = max(16, min(units, 128))

    return learning_rate, units, dropout


def evaluate_solution(solution, X_train, y_train,
                      X_val, y_val, num_classes):

    lr, units, dropout = decode_solution(solution)

    tf.keras.backend.clear_session()

    model = build_gsbdostlru(
        input_shape=X_train.shape[1:],
        num_classes=num_classes,
        units=units,
        dropout_rate=dropout,
        learning_rate=lr
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )

    history = model.fit(
        X_train,
        to_categorical(y_train, num_classes),
        validation_data=(
            X_val,
            to_categorical(y_val, num_classes)
        ),
        epochs=8,
        batch_size=BATCH_SIZE,
        verbose=0,
        callbacks=[early_stop]
    )

    predictions = model.predict(
        X_val, verbose=0
    )

    predicted_labels = np.argmax(predictions, axis=1)

    score = f1_score(
        y_val,
        predicted_labels,
        average="macro",
        zero_division=0
    )

    return score


def gsbdos_optimization(X_train, y_train,
                        X_val, y_val, num_classes):

    population = np.random.uniform(
        LOWER_BOUND,
        UPPER_BOUND,
        size=(POPULATION_SIZE, 3)
    )

    fitness = np.zeros(POPULATION_SIZE)

    convergence_curve = []

    # Initial fitness evaluation
    for i in range(POPULATION_SIZE):

        fitness[i] = evaluate_solution(
            population[i],
            X_train, y_train,
            X_val, y_val,
            num_classes
        )

    best_index = np.argmax(fitness)

    best_solution = population[best_index].copy()
    best_fitness = fitness[best_index]

    # SBO-inspired hunting and escaping search.
    for iteration in range(SBO_ITERATIONS):

        for i in range(POPULATION_SIZE):

            current = population[i].copy()

            r1 = np.random.rand(3)
            r2 = np.random.rand(3)

            # Hunting movement towards the best solution
            hunting = (
                current +
                r1 * (best_solution - current)
            )

            # Escaping movement for exploration
            random_solution = np.random.uniform(
                LOWER_BOUND,
                UPPER_BOUND
            )

            escaping = (
                current +
                r2 * (random_solution - current)
            )

            # Dawson Function modulation
            modulation = dawson_modulation(
                np.random.uniform(-2, 2, size=3)
            )

            # Iteration-dependent exploration factor
            progress = (iteration + 1) / SBO_ITERATIONS

            exploration_factor = 1.0 - progress

            candidate = (
                hunting
                + exploration_factor * modulation
                * (escaping - hunting)
            )

            candidate = np.clip(
                candidate,
                LOWER_BOUND,
                UPPER_BOUND
            )

            candidate_fitness = evaluate_solution(
                candidate,
                X_train, y_train,
                X_val, y_val,
                num_classes
            )

            if candidate_fitness > fitness[i]:

                population[i] = candidate
                fitness[i] = candidate_fitness

            if candidate_fitness > best_fitness:

                best_fitness = candidate_fitness
                best_solution = candidate.copy()

        convergence_curve.append(best_fitness)

        print(
            f"SBO Iteration {iteration + 1}/{SBO_ITERATIONS} "
            f"| Best Validation F1: {best_fitness:.4f}"
        )

    return best_solution, best_fitness, convergence_curve


# ==========================================================
# 8. LOAD DATASET
# ==========================================================

print("\nLoading intrusion detection dataset...")

X, y, label_encoder = load_and_prepare_data(
    INPUT_FILE,
    TARGET_COLUMN
)

print("Dataset shape:", X.shape)
print("Number of classes:", len(label_encoder.classes_))
print("Classes:", list(label_encoder.classes_))


# ==========================================================
# 9. TRAIN / TEST SPLIT
# ==========================================================

X_train_raw, X_test_raw, y_train_raw, y_test_raw = (
    train_test_split(
        X.values,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )
)

# Fit scaler using training data only.
scaler = StandardScaler()

X_train_raw = scaler.fit_transform(X_train_raw)
X_test_raw = scaler.transform(X_test_raw)

# Create validation subset from training data.
X_train_raw, X_val_raw, y_train_raw, y_val_raw = (
    train_test_split(
        X_train_raw,
        y_train_raw,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train_raw
    )
)


# ==========================================================
# 10. TEMPORAL SEQUENCE GENERATION
# ==========================================================

X_train, y_train = create_sequences(
    X_train_raw, y_train_raw, SEQUENCE_LENGTH
)

X_val, y_val = create_sequences(
    X_val_raw, y_val_raw, SEQUENCE_LENGTH
)

X_test, y_test = create_sequences(
    X_test_raw, y_test_raw, SEQUENCE_LENGTH
)

if min(len(X_train), len(X_val), len(X_test)) == 0:
    raise ValueError(
        "Insufficient records for the selected sequence length. "
        "Reduce SEQUENCE_LENGTH."
    )

NUM_CLASSES = len(label_encoder.classes_)

print("Training sequences:", X_train.shape)
print("Validation sequences:", X_val.shape)
print("Testing sequences:", X_test.shape)


# ==========================================================
# 11. TRANSFER LEARNING
# ==========================================================

def perform_transfer_learning(model, source_file):

    if source_file is None:
        print(
            "\nNo separate source dataset provided. "
            "The model will be trained directly on the target dataset."
        )
        return model

    print("\nPreparing source dataset for transfer learning...")

    # The source dataset must have compatible features,
    # target labels, and class mappings.
    X_source, y_source, source_encoder = load_and_prepare_data(
        source_file,
        TARGET_COLUMN
    )

    if list(source_encoder.classes_) != list(label_encoder.classes_):
        raise ValueError(
            "Source and target datasets must use the same class labels "
            "for this classification transfer-learning implementation."
        )

    if list(X_source.columns) != list(X.columns):
        raise ValueError(
            "Source and target feature columns differ. "
            "Align the columns before transfer learning."
        )

    X_source = scaler.transform(X_source.values)

    X_source_seq, y_source_seq = create_sequences(
        X_source,
        y_source,
        SEQUENCE_LENGTH
    )

    if len(X_source_seq) == 0:
        raise ValueError("Insufficient source dataset sequences.")

    print("Source pretraining started...")

    model.fit(
        X_source_seq,
        to_categorical(y_source_seq, NUM_CLASSES),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1
    )

    print("Source knowledge transferred.")

    return model


# ==========================================================
# 12. SBO OPTIMIZATION
# ==========================================================

print("\nStarting GSBDOSTLRU optimization...")

best_solution, best_fitness, convergence = (
    gsbdos_optimization(
        X_train, y_train,
        X_val, y_val,
        NUM_CLASSES
    )
)

best_lr, best_units, best_dropout = decode_solution(
    best_solution
)

print("\nOptimal hyperparameters:")
print("Learning rate:", best_lr)
print("GRU units:", best_units)
print("Dropout:", best_dropout)
print("Best validation F1:", best_fitness)


# ==========================================================
# 13. FINAL MODEL TRAINING
# ==========================================================

tf.keras.backend.clear_session()

model = build_gsbdostlru(
    input_shape=X_train.shape[1:],
    num_classes=NUM_CLASSES,
    units=best_units,
    dropout_rate=best_dropout,
    learning_rate=best_lr
)

# Optional source-domain pretraining
model = perform_transfer_learning(
    model,
    SOURCE_FILE
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

print("\nFinal target-domain training started...")

history = model.fit(
    X_train,
    to_categorical(y_train, NUM_CLASSES),
    validation_data=(
        X_val,
        to_categorical(y_val, NUM_CLASSES)
    ),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop],
    verbose=1
)


# ==========================================================
# 14. TESTING
# ==========================================================

print("\nTesting GSBDOSTLRU model...")

probabilities = model.predict(
    X_test,
    verbose=0
)

y_pred = np.argmax(probabilities, axis=1)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

macro_f1 = f1_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

print("\n========== GSBDOSTLRU RESULTS ==========")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")
print(f"Macro F1  : {macro_f1:.4f}")

print("\nClassification Report:")

report = classification_report(
    y_test,
    y_pred,
    target_names=label_encoder.classes_,
    zero_division=0
)

print(report)


# ==========================================================
# 15. SAVE RESULTS
# ==========================================================

metrics = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "Macro_F1": macro_f1,
    "Best_Learning_Rate": best_lr,
    "Best_GRU_Units": best_units,
    "Best_Dropout": best_dropout,
    "Best_Validation_F1": best_fitness
}

pd.DataFrame([metrics]).to_csv(
    os.path.join(OUTPUT_DIR, "GSBDOSTLRU_Metrics.csv"),
    index=False
)

model.save(
    os.path.join(OUTPUT_DIR, "GSBDOSTLRU_Model.keras")
)

import joblib

joblib.dump(
    scaler,
    os.path.join(OUTPUT_DIR, "GSBDOSTLRU_Scaler.pkl")
)

joblib.dump(
    label_encoder,
    os.path.join(OUTPUT_DIR, "GSBDOSTLRU_LabelEncoder.pkl")
)

with open(
    os.path.join(OUTPUT_DIR, "GSBDOSTLRU_Hyperparameters.json"),
    "w"
) as file:
    json.dump(
        {
            "learning_rate": best_lr,
            "gru_units": best_units,
            "dropout": best_dropout,
            "sequence_length": SEQUENCE_LENGTH
        },
        file,
        indent=4
    )


# ==========================================================
# 16. CONFUSION MATRIX
# ==========================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(9, 7))

plt.imshow(cm, interpolation="nearest")
plt.title("GSBDOSTLRU Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.xticks(
    range(NUM_CLASSES),
    label_encoder.classes_,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(NUM_CLASSES),
    label_encoder.classes_
)

plt.colorbar()
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "GSBDOSTLRU_Confusion_Matrix.png"),
    dpi=300
)

plt.close()


# ==========================================================
# 17. TRAINING ACCURACY AND LOSS
# ==========================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("GSBDOSTLRU Training Accuracy")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(OUTPUT_DIR, "GSBDOSTLRU_Accuracy.png"),
    dpi=300
)

plt.close()


plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("GSBDOSTLRU Training Loss")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(OUTPUT_DIR, "GSBDOSTLRU_Loss.png"),
    dpi=300
)

plt.close()


# ==========================================================
# 18. SBO CONVERGENCE GRAPH
# ==========================================================

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, len(convergence) + 1),
    convergence,
    marker="o",
    label="Best Validation F1"
)

plt.xlabel("SBO Iteration")
plt.ylabel("Fitness")
plt.title("DF-Guided SBO Convergence Curve")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(OUTPUT_DIR, "GSBDOSTLRU_SBO_Convergence.png"),
    dpi=300
)

plt.close()


print("\n========================================")
print("GSBDOSTLRU TRAINING COMPLETED")
print("========================================")
print("Results saved in:", OUTPUT_DIR)
