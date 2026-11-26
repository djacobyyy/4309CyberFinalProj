"""Minimal TCP server. Protocol: every message = 8-byte big-endian length + payload.
1st message: serialized public context (no secret key). Then loop: encrypted vector -> encrypted score.
A zero-length message ends the session."""
import socket
import struct
import numpy as np
from data import MODELS
from he_inference import Server

HOST, PORT = "127.0.0.1", 5555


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
        print(f"server listening on {HOST}:{PORT}", flush=True)
        while True:
            conn, addr = s.accept()
            with conn:
                try:
                    srv = Server(recv_msg(conn), w, b)
                    print("context received from", addr, flush=True)
                    while True:
                        msg = recv_msg(conn)
                        if not msg:
                            break
                        send_msg(conn, srv.score(msg))
                except ConnectionError:
                    pass
                print("session ended", flush=True)


if __name__ == "__main__":
    main()
