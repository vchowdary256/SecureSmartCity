import os
import json
import base64
import hashlib
import time

import pandas as pd

from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey
)
from cryptography.hazmat.primitives import serialization
from cryptography.exceptions import InvalidSignature


# ==========================================================
# PRDSA: Polynomial Rolling Digital Signature Algorithm
# ==========================================================

# Polynomial Rolling parameters
POLYNOMIAL_BASE = 257
MODULO_PRIME = (2 ** 127) - 1

# Protocol identifier
DOMAIN = b"PRDSA-SENSOR-LOG-V1"


# ----------------------------------------------------------
# 1. Polynomial Rolling Hash Generation
# ----------------------------------------------------------

def polynomial_rolling_hash(message):

    hash_value = 0

    for byte in message:

        hash_value = (
            hash_value * POLYNOMIAL_BASE + byte + 1
        ) % MODULO_PRIME

    return hash_value


# ----------------------------------------------------------
# 2. Incremental Polynomial Rolling Update
# ----------------------------------------------------------

def incremental_rolling_hash(previous_hash, new_data):

    hash_value = previous_hash

    for byte in new_data:

        hash_value = (
            hash_value * POLYNOMIAL_BASE + byte + 1
        ) % MODULO_PRIME

    return hash_value


# ----------------------------------------------------------
# 3. Cryptographic SHA-256 Hash Generation
# ----------------------------------------------------------

def generate_sha256(message):

    return hashlib.sha256(message).digest()


# ----------------------------------------------------------
# 4. Private and Public Key Generation
# ----------------------------------------------------------

def generate_key_pair():

    private_key = Ed25519PrivateKey.generate()

    public_key = private_key.public_key()

    return private_key, public_key


# ----------------------------------------------------------
# 5. Save Keys
# ----------------------------------------------------------

def save_keys(private_key, public_key):

    private_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption()
    )

    public_bytes = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo
    )

    Path("PRDSA_Private_Key.pem").write_bytes(private_bytes)

    Path("PRDSA_Public_Key.pem").write_bytes(public_bytes)


# ----------------------------------------------------------
# 6. Load Private Key
# ----------------------------------------------------------

def load_private_key(filename):

    return serialization.load_pem_private_key(
        Path(filename).read_bytes(),
        password=None
    )


# ----------------------------------------------------------
# 7. Load Public Key
# ----------------------------------------------------------

def load_public_key(filename):

    return serialization.load_pem_public_key(
        Path(filename).read_bytes()
    )


# ----------------------------------------------------------
# 8. Generate PRDSA Signing Payload
# ----------------------------------------------------------

def create_signing_payload(message):

    pr_hash = polynomial_rolling_hash(message)

    sha_hash = generate_sha256(message)

    payload = (
        DOMAIN
        + len(message).to_bytes(8, "big")
        + pr_hash.to_bytes(16, "big")
        + sha_hash
    )

    return pr_hash, sha_hash, payload


# ----------------------------------------------------------
# 9. Digital Signature Generation
# ----------------------------------------------------------

def generate_signature(message, private_key):

    pr_hash, sha_hash, payload = create_signing_payload(
        message
    )

    start_time = time.perf_counter()

    signature = private_key.sign(payload)

    end_time = time.perf_counter()

    signing_time = (end_time - start_time) * 1000

    signature_details = {

        "Algorithm": "PRDSA",

        "Polynomial_Base": POLYNOMIAL_BASE,

        "Modulo_Prime": str(MODULO_PRIME),

        "Polynomial_Rolling_Hash": str(pr_hash),

        "SHA256_Hash": sha_hash.hex(),

        "Signature": base64.b64encode(
            signature
        ).decode("ascii"),

        "Message_Length": len(message),

        "Signing_Time_ms": signing_time

    }

    return signature_details


# ----------------------------------------------------------
# 10. Digital Signature Verification
# ----------------------------------------------------------

def verify_signature(message, signature_details, public_key):

    try:

        start_time = time.perf_counter()

        # Recalculate polynomial hash and SHA-256
        pr_hash, sha_hash, payload = create_signing_payload(
            message
        )

        # Compare stored and calculated values
        if pr_hash != int(
            signature_details["Polynomial_Rolling_Hash"]
        ):
            return False, 0.0

        if sha_hash.hex() != signature_details["SHA256_Hash"]:
            return False, 0.0

        if len(message) != signature_details["Message_Length"]:
            return False, 0.0

        signature = base64.b64decode(
            signature_details["Signature"],
            validate=True
        )

        # Public key signature verification
        public_key.verify(signature, payload)

        end_time = time.perf_counter()

        verification_time = (
            end_time - start_time
        ) * 1000

        return True, verification_time

    except (
        InvalidSignature,
        ValueError,
        TypeError,
        KeyError
    ):

        return False, 0.0


# ----------------------------------------------------------
# 11. Sign Sensor Log File
# ----------------------------------------------------------

def sign_sensor_log(input_file, signature_file, private_key):

    message = Path(input_file).read_bytes()

    signature_details = generate_signature(
        message, private_key
    )

    with open(signature_file, "w") as file:

        json.dump(
            signature_details,
            file,
            indent=4
        )

    print("\nSensor log signed successfully.")

    print(
        "Polynomial Hash:",
        signature_details["Polynomial_Rolling_Hash"]
    )

    print(
        "SHA-256:",
        signature_details["SHA256_Hash"]
    )

    print(
        "Signature Generation Time:",
        round(signature_details["Signing_Time_ms"], 6),
        "ms"
    )

    return signature_details


# ----------------------------------------------------------
# 12. Verify Sensor Log File
# ----------------------------------------------------------

def verify_sensor_log(input_file, signature_file, public_key):

    message = Path(input_file).read_bytes()

    with open(signature_file, "r") as file:

        signature_details = json.load(file)

    valid, verification_time = verify_signature(
        message,
        signature_details,
        public_key
    )

    print("\n========== SIGNATURE VERIFICATION ==========")

    if valid:

        print("Digital Signature: VALID")

        print("Sensor Log Authentication: SUCCESS")

        print("Data Integrity: VERIFIED")

    else:

        print("Digital Signature: INVALID")

        print("Sensor Log Authentication: FAILED")

        print("Possible Data Tampering Detected")

    print(
        "Verification Time:",
        round(verification_time, 6),
        "ms"
    )

    return valid, verification_time


# ----------------------------------------------------------
# 13. Incremental Sensor Log Authentication Demonstration
# ----------------------------------------------------------

def incremental_demo(message):

    first_part = message[:len(message) // 2]

    second_part = message[len(message) // 2:]

    first_hash = polynomial_rolling_hash(first_part)

    updated_hash = incremental_rolling_hash(
        first_hash, second_part
    )

    complete_hash = polynomial_rolling_hash(message)

    print("\n========== INCREMENTAL HASH TEST ==========")

    print("Initial Hash:", first_hash)

    print("Updated Hash:", updated_hash)

    print("Complete Hash:", complete_hash)

    print("Incremental Update Verified:",
          updated_hash == complete_hash)


# ----------------------------------------------------------
# 14. Main Execution
# ----------------------------------------------------------

if __name__ == "__main__":

    print("\n==========================================")
    print(" PRDSA SENSOR LOG AUTHENTICATION SYSTEM")
    print("==========================================")

    # Generate key pair
    private_key, public_key = generate_key_pair()

    save_keys(private_key, public_key)

    print("\nPublic and Private Keys Generated.")

    # Create sample sensor log
    sensor_data = {

        "Sensor_ID": [101, 102, 103, 104, 105],

        "Timestamp": [
            "2026-11-19 10:00:00",
            "2026-11-19 10:01:00",
            "2026-11-19 10:02:00",
            "2026-11-19 10:03:00",
            "2026-11-19 10:04:00"
        ],

        "Temperature": [32.5, 33.1, 32.8, 34.2, 33.6],

        "Humidity": [65.2, 64.8, 66.1, 63.5, 65.7],

        "Sensor_Status": [
            "Normal", "Normal", "Normal", "Warning", "Normal"
        ]
    }

    df = pd.DataFrame(sensor_data)

    df.to_csv("Original_Sensor_Log.csv", index=False)

    print("\nOriginal Sensor Log:")
    print(df)

    # Read sensor log
    message = Path("Original_Sensor_Log.csv").read_bytes()

    # Incremental hash demonstration
    incremental_demo(message)

    # Generate digital signature
    signature_details = sign_sensor_log(
        "Original_Sensor_Log.csv",
        "PRDSA_Signature.json",
        private_key
    )

    # Reload public key
    loaded_public_key = load_public_key(
        "PRDSA_Public_Key.pem"
    )

    # Verify original sensor log
    valid, verification_time = verify_sensor_log(
        "Original_Sensor_Log.csv",
        "PRDSA_Signature.json",
        loaded_public_key
    )

    # Demonstrate tampering detection
    print("\n========== TAMPERING TEST ==========")

    tampered_data = message + b"\n101,2026-11-19 10:05:00,99,20,Modified"

    Path("Tampered_Sensor_Log.csv").write_bytes(
        tampered_data
    )

    tampered_valid, _ = verify_sensor_log(
        "Tampered_Sensor_Log.csv",
        "PRDSA_Signature.json",
        loaded_public_key
    )

    print("\nOriginal Data Authentication:", valid)

    print("Tampered Data Authentication:", tampered_valid)

    print("\n========== PRDSA COMPLETED ==========")
