import os
import hmac
import hashlib
import cv2
import numpy as np
from app.config import SECRET_KEY

MAGIC_HEADER = b"SWENC1:"

def _derive_keys(secret: str, salt: bytes):
    dk = hashlib.pbkdf2_hmac("sha256", secret.encode("utf-8"), salt, 10000, dklen=64)
    return dk[:32], dk[32:]

def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hashlib.sha256(enc_key + nonce + counter.to_bytes(4, "big")).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])

def encrypt_bytes(data: bytes, secret: str = SECRET_KEY) -> bytes:
    """Encrypts raw bytes with PBKDF2-derived stream cipher + HMAC-SHA256 authentication."""
    if data.startswith(MAGIC_HEADER):
        return data
    salt = os.urandom(16)
    nonce = os.urandom(16)
    enc_key, mac_key = _derive_keys(secret, salt)
    stream = _keystream(enc_key, nonce, len(data))
    ciphertext = bytes(a ^ b for a, b in zip(data, stream))
    tag = hmac.new(mac_key, salt + nonce + ciphertext, hashlib.sha256).digest()
    return MAGIC_HEADER + salt + nonce + tag + ciphertext

def decrypt_bytes(payload: bytes, secret: str = SECRET_KEY) -> bytes:
    """Transparently decrypts SWENC1-encrypted bytes or returns raw bytes if unencrypted."""
    if not payload.startswith(MAGIC_HEADER):
        return payload
    body = payload[len(MAGIC_HEADER):]
    if len(body) < 64:
        raise ValueError("Corrupted encrypted snapshot payload")
    salt = body[:16]
    nonce = body[16:32]
    tag = body[32:64]
    ciphertext = body[64:]
    enc_key, mac_key = _derive_keys(secret, salt)
    expected_tag = hmac.new(mac_key, salt + nonce + ciphertext, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected_tag):
        raise ValueError("Snapshot authentication tag mismatch")
    stream = _keystream(enc_key, nonce, len(ciphertext))
    return bytes(a ^ b for a, b in zip(ciphertext, stream))

def save_snapshot_image(filepath, frame_bgr, encrypt_at_rest=False) -> bool:
    """Encodes a BGR OpenCV frame to JPEG and writes to disk (encrypted if enabled)."""
    if frame_bgr is None or frame_bgr.size == 0:
        return False
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return False
    raw_bytes = buf.tobytes()
    out_bytes = encrypt_bytes(raw_bytes) if encrypt_at_rest else raw_bytes
    os.makedirs(os.path.dirname(str(filepath)), exist_ok=True)
    with open(filepath, "wb") as f:
        f.write(out_bytes)
    return True

def read_snapshot_bytes(filepath) -> bytes:
    """Reads snapshot file from disk and transparently decrypts if encrypted at rest."""
    with open(filepath, "rb") as f:
        data = f.read()
    return decrypt_bytes(data)

def read_snapshot_image(filepath):
    """Reads and decodes a snapshot image from disk (supporting both plain JPEG and encrypted at rest)."""
    if not os.path.exists(filepath):
        return None
    try:
        raw = read_snapshot_bytes(filepath)
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return cv2.imread(str(filepath))
