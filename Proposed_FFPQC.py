import os
import hmac
import hashlib
import struct
from pathlib import Path


# ==========================================================
# FFPQC: Feistel Function-based Post-Quantum Cryptography
# ==========================================================

BLOCK_SIZE = 16          # 128-bit block
HALF_SIZE = 8            # 64-bit half
KEY_SIZE = 32             # 256-bit master key
NUM_ROUNDS = 16
MAGIC = b"FFPQC01\x00"


# ----------------------------------------------------------
# 1. Secret Key Generation
# ----------------------------------------------------------

def generate_secret_key():
    """Generate a cryptographically secure 256-bit key."""
    return os.urandom(KEY_SIZE)


# ----------------------------------------------------------
# 2. Key Derivation
# ----------------------------------------------------------

def hkdf(master_key, salt, info, length=32):
    """HKDF-style key derivation using HMAC-SHA256."""

    prk = hmac.new(salt, master_key, hashlib.sha256).digest()

    output = b""
    previous = b""
    counter = 1

    while len(output) < length:
        previous = hmac.new(
            prk,
            previous + info + bytes([counter]),
            hashlib.sha256
        ).digest()

        output += previous
        counter += 1

    return output[:length]


def generate_round_keys(encryption_key):
    """Generate independent round keys."""

    return [
        hmac.new(
            encryption_key,
            b"FFPQC-ROUND-" + struct.pack(">I", i),
            hashlib.sha256
        ).digest()
        for i in range(NUM_ROUNDS)
    ]


# ----------------------------------------------------------
# 3. Nonlinear Feistel Round Function
# ----------------------------------------------------------

def feistel_function(right_half, round_key):

    # Key-dependent nonlinear transformation
    value = hmac.new(
        round_key,
        right_half,
        hashlib.sha256
    ).digest()

    # Substitution-like nonlinear processing
    substituted = bytes(
        ((b * 7) ^ (b >> 2) ^ 0xA5) & 0xFF
        for b in value[:HALF_SIZE]
    )

    # Bit permutation using cyclic rotation
    permuted = bytes(
        ((b << 3) | (b >> 5)) & 0xFF
        for b in substituted
    )

    return permuted


# ----------------------------------------------------------
# 4. Feistel Block Encryption
# ----------------------------------------------------------

def feistel_encrypt_block(block, round_keys):

    if len(block) != BLOCK_SIZE:
        raise ValueError("Input block must be 16 bytes.")

    left = block[:HALF_SIZE]
    right = block[HALF_SIZE:]

    for round_key in round_keys:

        f_value = feistel_function(right, round_key)

        new_left = right

        new_right = bytes(
            a ^ b for a, b in zip(left, f_value)
        )

        left = new_left
        right = new_right

    return left + right


# ----------------------------------------------------------
# 5. Feistel Block Decryption
# ----------------------------------------------------------

def feistel_decrypt_block(block, round_keys):

    if len(block) != BLOCK_SIZE:
        raise ValueError("Input block must be 16 bytes.")

    left = block[:HALF_SIZE]
    right = block[HALF_SIZE:]

    for round_key in reversed(round_keys):

        previous_right = left

        f_value = feistel_function(
            previous_right, round_key
        )

        previous_left = bytes(
            a ^ b for a, b in zip(right, f_value)
        )

        left = previous_left
        right = previous_right

    return left + right


# ----------------------------------------------------------
# 6. CTR Mode Encryption / Decryption
# ----------------------------------------------------------

def ctr_transform(data, encryption_key, nonce):

    if len(nonce) != 8:
        raise ValueError("Nonce must contain 8 bytes.")

    round_keys = generate_round_keys(encryption_key)

    output = bytearray()

    for counter, start in enumerate(
        range(0, len(data), BLOCK_SIZE)
    ):

        if counter >= 2**64:
            raise ValueError("Counter limit exceeded.")

        counter_block = nonce + struct.pack(">Q", counter)

        keystream = feistel_encrypt_block(
            counter_block, round_keys
        )

        chunk = data[start:start + BLOCK_SIZE]

        encrypted_chunk = bytes(
            a ^ b for a, b in zip(chunk, keystream)
        )

        output.extend(encrypted_chunk)

    return bytes(output)


# ----------------------------------------------------------
# 7. Encryption
# ----------------------------------------------------------

def encrypt_data(plaintext, master_key):

    if len(master_key) != KEY_SIZE:
        raise ValueError("Master key must be 256 bits.")

    nonce = os.urandom(8)

    encryption_key = hkdf(
        master_key, nonce, b"FFPQC-Encryption"
    )

    authentication_key = hkdf(
        master_key, nonce, b"FFPQC-Authentication"
    )

    ciphertext = ctr_transform(
        plaintext, encryption_key, nonce
    )

    # Authenticate header and ciphertext
    header = MAGIC + nonce

    tag = hmac.new(
        authentication_key,
        header + ciphertext,
        hashlib.sha256
    ).digest()

    return header + ciphertext + tag


# ----------------------------------------------------------
# 8. Decryption
# ----------------------------------------------------------

def decrypt_data(encrypted_data, master_key):

    if len(master_key) != KEY_SIZE:
        raise ValueError("Master key must be 256 bits.")

    minimum_length = len(MAGIC) + 8 + 32

    if len(encrypted_data) < minimum_length:
        raise ValueError("Invalid encrypted data.")

    magic = encrypted_data[:len(MAGIC)]

    if magic != MAGIC:
        raise ValueError("Invalid FFPQC file format.")

    nonce_start = len(MAGIC)
    nonce_end = nonce_start + 8

    nonce = encrypted_data[nonce_start:nonce_end]

    ciphertext = encrypted_data[nonce_end:-32]
    received_tag = encrypted_data[-32:]

    encryption_key = hkdf(
        master_key, nonce, b"FFPQC-Encryption"
    )

    authentication_key = hkdf(
        master_key, nonce, b"FFPQC-Authentication"
    )

    header = MAGIC + nonce

    expected_tag = hmac.new(
        authentication_key,
        header + ciphertext,
        hashlib.sha256
    ).digest()

    # Verify integrity before decryption
    if not hmac.compare_digest(
        received_tag, expected_tag
    ):
        raise ValueError(
            "Authentication failed! Incorrect key or modified data."
        )

    plaintext = ctr_transform(
        ciphertext, encryption_key, nonce
    )

    return plaintext


# ----------------------------------------------------------
# 9. File Encryption
# ----------------------------------------------------------

def encrypt_file(input_file, output_file, key):

    with open(input_file, "rb") as file:
        plaintext = file.read()

    encrypted_data = encrypt_data(plaintext, key)

    with open(output_file, "wb") as file:
        file.write(encrypted_data)

    print("File encrypted successfully:", output_file)


# ----------------------------------------------------------
# 10. File Decryption
# ----------------------------------------------------------

def decrypt_file(input_file, output_file, key):

    with open(input_file, "rb") as file:
        encrypted_data = file.read()

    plaintext = decrypt_data(encrypted_data, key)

    with open(output_file, "wb") as file:
        file.write(plaintext)

    print("File decrypted successfully:", output_file)


# ----------------------------------------------------------
# 11. Main Execution
# ----------------------------------------------------------

if __name__ == "__main__":

    print("\n========== FFPQC SYSTEM ==========")

    # Generate 256-bit secret key
    secret_key = generate_secret_key()

    # Save the key separately
    with open("FFPQC_Secret.key", "wb") as file:
        file.write(secret_key)

    print("\nSecret key generated successfully.")
    print("Key size:", len(secret_key) * 8, "bits")

    # Original input data
    original_text = (
        b"FFPQC ensures secure data transmission "
        b"through multi-round Feistel encryption."
    )

    print("\nOriginal Data:")
    print(original_text.decode("utf-8"))

    # Encryption
    encrypted_data = encrypt_data(
        original_text, secret_key
    )

    print("\nEncrypted Data (Hexadecimal):")
    print(encrypted_data.hex())

    # Decryption
    decrypted_data = decrypt_data(
        encrypted_data, secret_key
    )

    print("\nDecrypted Data:")
    print(decrypted_data.decode("utf-8"))

    # Verification
    print("\n========== VERIFICATION ==========")

    if original_text == decrypted_data:
        print("Encryption and Decryption: SUCCESS")
        print("Data Integrity: VERIFIED")
    else:
        print("Encryption and Decryption: FAILED")

    # Demonstration of file encryption
    Path("Original_Data.txt").write_bytes(original_text)

    encrypt_file(
        "Original_Data.txt",
        "Encrypted_Data.ffpqc",
        secret_key
    )

    decrypt_file(
        "Encrypted_Data.ffpqc",
        "Decrypted_Data.txt",
        secret_key
    )

    print("\nFFPQC PROCESS COMPLETED.")
