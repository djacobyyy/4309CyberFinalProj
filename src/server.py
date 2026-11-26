"""Minimal TCP server. Protocol: every message = 8-byte big-endian length + payload.
1st message: serialized public context (no secret key). Then loop: encrypted vector -> encrypted score.
A zero-length message ends the session."""
import json
import os
import socket
import struct
import time
import numpy as np
from data import MODELS, ROOT
from he_inference import Server

HOST, PORT = "127.0.0.1", int(os.environ.get("HE_IDS_PORT", 5555))  # env override is for tests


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


STATUS_PATH = ROOT / "results" / "server_status.json"


def write_status(**fields):
    """Tiny status file for the UI. Contains only non-secret facts about what this server holds."""
    STATUS_PATH.parent.mkdir(exist_ok=True)
    STATUS_PATH.write_text(json.dumps({"server_pid": os.getpid(), "updated_at": time.time(), **fields}, indent=2))


def main():
    w = np.load(MODELS / "weights.npy")
    b = float(np.load(MODELS / "bias.npy")[0])
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((HOST, PORT))
        s.listen(1)
        print(f"server listening on {HOST}:{PORT}", flush=True)
        write_status(listening=True, context_received=False)
        while True:
            conn, addr = s.accept()
            with conn:
                try:
                    ctx_bytes = recv_msg(conn)
                    ctx_len = len(ctx_bytes)
                    srv = Server(ctx_bytes, w, b)
                    print("context received from", addr, flush=True)
                    write_status(listening=True, context_received=True, context_bytes=ctx_len,
                                 client=f"{addr[0]}:{addr[1]}", has_secret_key=bool(srv.ctx.has_secret_key()))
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
