"""INSECURE plaintext scoring server on 127.0.0.1:5556, for Wireshark comparison ONLY.
Same framing as server.py (8-byte big-endian length + payload). The request is the 122 feature values as
readable ASCII text ("0.0,1.0,0.5,..."); the reply is the plaintext logit as ASCII. Anyone sniffing the
wire can read everything."""
import os
import socket
import struct
import numpy as np
from data import MODELS

HOST, PORT = "127.0.0.1", int(os.environ.get("HE_IDS_PLAIN_PORT", 5556))  # env override is for tests


def recv_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(min(1 << 20, n - len(buf)))
        if not chunk:
            raise ConnectionError("closed")
        buf += chunk
    return bytes(buf)


def recv_msg(conn):
    (n,) = struct.unpack(">Q", recv_exact(conn, 8))
    return recv_exact(conn, n) if n else b""


def send_msg(conn, data):
    conn.sendall(struct.pack(">Q", len(data)) + data)


def main():
    w = np.load(MODELS / "weights.npy")
    b = float(np.load(MODELS / "bias.npy")[0])
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((HOST, PORT))
        s.listen(1)
        print(f"PLAINTEXT (insecure) server listening on {HOST}:{PORT}", flush=True)
        while True:
            conn, _ = s.accept()
            with conn:
                try:
                    while True:
                        msg = recv_msg(conn)
                        if not msg:
                            break
                        x = np.array(msg.decode().split(","), dtype=float)
                        send_msg(conn, f"{float(x @ w + b):.8f}".encode())
                except (ConnectionError, ValueError):
                    pass


if __name__ == "__main__":
    main()
