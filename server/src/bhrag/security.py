from __future__ import annotations

import hashlib
import secrets


def generate_salt() -> str:
    return secrets.token_hex(16)


def hash_passphrase(passphrase: str, salt: str) -> str:
    payload = f"{salt}:{passphrase}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_passphrase(passphrase: str, salt: str, expected_hash: str) -> bool:
    return hash_passphrase(passphrase, salt) == expected_hash
