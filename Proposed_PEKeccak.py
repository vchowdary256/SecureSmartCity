import os
import json
import time
import hashlib
import tracemalloc
import psutil
import numpy as np
import pandas as pd

from collections import Counter
from pathlib import Path
from Crypto.Hash import keccak


# ==========================================================
# PEKeccak: Permutation Entropy-based Keccak Hashing
# ==========================================================

INPUT_FILE = "Sensor_Log.csv"

OUTPUT_DIR = "PEKeccak_Results"

EMBEDDING_DIMENSION = 5
TIME_DELAY = 1

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ----------------------------------------------------------
# 1. Permutation Entropy Calculation
# ----------------------------------------------------------

def permutation_entropy(data, dimension=5, delay=1):

    data = np.asarray(data, dtype=np.float64)

    n = len(data)

    if dimension < 2 or delay < 1:
        raise ValueError("Invalid embedding parameters.")

    number_of_patterns = n - (dimension - 1) * delay

    if number_of_patterns <= 0:
        raise ValueError("Insufficient data for PE calculation.")

    pattern_counts = Counter()

    for i in range(number_of_patterns):

        embedded_vector = data[
            i:i + dimension * delay:delay
        ]

        # Stable ordinal ranking
        ordinal_pattern = tuple(
            np.argsort(embedded_vector, kind="stable")
        )

        pattern_counts[ordinal_pattern] += 1

    probabilities = np.array(
        list(pattern_counts.values()),
        dtype=np.float64
    ) / number_of_patterns

    pe = -np.sum(
        probabilities * np.log2(probabilities)
    )

    maximum_entropy = np.log2(
        np.math.factorial(dimension)
    ) if hasattr(np, "math") else np.log2(
        __import__("math").factorial(dimension)
    )

    normalized_pe = pe / maximum_entropy

    return float(pe), float(normalized_pe)


# ----------------------------------------------------------
# 2. Keccak-256 Hash Generation
# ----------------------------------------------------------

def keccak_hash(data):

    start_time = time.perf_counter()

    keccak_obj = keccak.new(digest_bits=256)

    keccak_obj.update(data)

    digest = keccak_obj.hexdigest()

    end_time = time.perf_counter()

    hash_time = (end_time - start_time) * 1000

    return digest, hash_time


# ----------------------------------------------------------
# 3. Memory Consumption Measurement
# ----------------------------------------------------------

def get_memory_usage():

    process = psutil.Process(os.getpid())

    memory_mb = process.memory_info().rss / (1024 * 1024)

    return memory_mb


# ----------------------------------------------------------
# 4. PEKeccak Processing
# ----------------------------------------------------------

def pe_keccak_processing(data):

    print("\n========== PEKECCAK PROCESSING ==========")

    # Measure initial memory
    initial_memory = get_memory_usage()

    tracemalloc.start()

    # Step 1: Permutation Entropy
    start_pe = time.perf_counter()

    numeric_data = np.frombuffer(
        data,
        dtype=np.uint8
    ).astype(np.float64)

    pe, normalized_pe = permutation_entropy(
        numeric_data,
        EMBEDDING_DIMENSION,
        TIME_DELAY
    )

    end_pe = time.perf_counter()

    pe_time = (end_pe - start_pe) * 1000

    # Step 2: Keccak-256 hashing
    digest, hash_time = keccak_hash(data)

    # Step 3: Memory measurement
    current_memory, peak_memory = tracemalloc.get_traced_memory()

    tracemalloc.stop()

    final_memory = get_memory_usage()

    memory_difference = max(
        0,
        final_memory - initial_memory
    )

    peak_python_memory = peak_memory / (1024 * 1024)

    # Step 4: Throughput
    data_size_mb = len(data) / (1024 * 1024)

    throughput = (
        data_size_mb / (hash_time / 1000)
        if hash_time > 0 else 0
    )

    # Step 5: Results
    results = {

        "Algorithm": "PEKeccak",

        "Keccak_Algorithm": "Keccak-256",

        "Input_Size_Bytes": len(data),

        "PE_Value": pe,

        "Normalized_PE": normalized_pe,

        "Embedding_Dimension": EMBEDDING_DIMENSION,

        "Time_Delay": TIME_DELAY,

        "PE_Computation_Time_ms": pe_time,

        "Hash_Generation_Time_ms": hash_time,

        "Hash_Throughput_MBps": throughput,

        "Memory_Usage_MB": memory_difference,

        "Peak_Python_Memory_MB": peak_python_memory,

        "Keccak_Hash": digest

    }

    return results


# ----------------------------------------------------------
# 5. Generate On-Chain Anchoring Record
# ----------------------------------------------------------

def generate_anchoring_record(results):

    anchoring_record = {

        "Transaction_Type": "Sensor_Log_Hash_Anchoring",

        "Hash_Algorithm": "Keccak-256",

        "Hash_Value": results["Keccak_Hash"],

        "Input_Size_Bytes": results["Input_Size_Bytes"],

        "Permutation_Entropy": results["PE_Value"],

        "Normalized_Permutation_Entropy":
            results["Normalized_PE"],

        "Timestamp": time.strftime(
            "%Y-%m-%d %H:%M:%S",
            time.gmtime()
        ),

        "Verification_Status": "Pending_Blockchain_Anchoring"

    }

    output_file = os.path.join(
        OUTPUT_DIR,
        "PEKeccak_OnChain_Anchoring.json"
    )

    with open(output_file, "w") as file:

        json.dump(
            anchoring_record,
            file,
            indent=4
        )

    print("\nOn-chain anchoring record generated.")

    return anchoring_record


# ----------------------------------------------------------
# 6. Hash Verification
# ----------------------------------------------------------

def verify_keccak_hash(original_data, stored_hash):

    recalculated_hash, _ = keccak_hash(original_data)

    if recalculated_hash == stored_hash:

        print("\nHash Verification: SUCCESS")

        return True

    else:

        print("\nHash Verification: FAILED")

        return False


# ----------------------------------------------------------
# 7. Tampering Detection
# ----------------------------------------------------------

def tampering_detection(original_data, stored_hash):

    modified_data = original_data + b"TAMPERED_DATA"

    modified_hash, _ = keccak_hash(modified_data)

    print("\n========== TAMPERING DETECTION ==========")

    print("Original Hash:", stored_hash)

    print("Modified Hash:", modified_hash)

    if stored_hash != modified_hash:

        print("Tampering Detected: YES")

        return True

    print("Tampering Detected: NO")

    return False


# ----------------------------------------------------------
# 8. Save Performance Results
# ----------------------------------------------------------

def save_results(results):

    output_csv = os.path.join(
        OUTPUT_DIR,
        "PEKeccak_Performance.csv"
    )

    pd.DataFrame([results]).to_csv(
        output_csv,
        index=False
    )

    print("\nPerformance results saved:", output_csv)


# ----------------------------------------------------------
# 9. Main Execution
# ----------------------------------------------------------

if __name__ == "__main__":

    print("\n========================================")
    print(" PERMUTATION ENTROPY - KECCAK (PEKECCAK)")
    print("========================================")

    # Load sensor log CSV
    if not os.path.exists(INPUT_FILE):

        raise FileNotFoundError(
            f"Input CSV not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print("\nOriginal Sensor Log:")
    print(df.head())

    print("\nDataset Shape:", df.shape)

    # Read exact CSV bytes for hashing
    original_data = Path(INPUT_FILE).read_bytes()

    # PEKeccak processing
    results = pe_keccak_processing(original_data)

    print("\n========== PEKECCAK RESULTS ==========")

    for key, value in results.items():

        print(f"{key}: {value}")

    # Generate anchoring record
    anchoring_record = generate_anchoring_record(
        results
    )

    # Verify hash
    verification = verify_keccak_hash(
        original_data,
        results["Keccak_Hash"]
    )

    # Tampering detection
    tampering = tampering_detection(
        original_data,
        results["Keccak_Hash"]
    )

    # Save performance results
    save_results(results)

    print("\n========== FINAL OUTPUT ==========")

    print("Hash Verification:", verification)

    print("Tampering Detection:", tampering)

    print("PEKeccak Processing Completed Successfully.")
