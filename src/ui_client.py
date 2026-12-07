"""Client-side logic for the Streamlit UI (no Streamlit imports, so it is testable from a script).
Acts as the real TCP client of server.py (encrypted, port 5555) or server_plain.py (insecure, port 5556)."""
import errno
import json
import os
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data import COLS, DATA, MODELS, ROOT, load_preprocessor
from he_inference import (client_make_context, client_public_context_bytes, client_encrypt,
                          client_decrypt, sigmoid)
from server import HOST, PORT, recv_msg, send_msg, STATUS_PATH

PLAIN_PORT = int(os.environ.get("HE_IDS_PLAIN_PORT", 5556))
SRC = Path(__file__).resolve().parent
LOG_PATH = ROOT / "results" / "ui_server_log.txt"
READABLE = ["protocol_type", "service", "src_bytes", "dst_bytes"]


# ---------------- data ----------------
def load_test_data():
    """Returns raw feature DataFrame (41 cols), model matrix X (122 cols), true binary y, attack-name Series."""
    raw = pd.read_csv(DATA / "KDDTest+.txt", header=None, names=COLS)
    names = raw["label"].astype(str)
    feats = raw.drop(columns=["label", "difficulty"])
    X = load_preprocessor().transform(feats)
    y = (names != "normal").astype(int).to_numpy()
    return feats, X, y, names


def pick_indices(names, n, mode="random", attack=None, rng=None):
    """mode: 'random' | 'normal' | 'attack' | 'specific' (uses `attack` name)."""
    rng = rng or np.random.default_rng()
    if mode == "normal":
        pool = np.flatnonzero(names.to_numpy() == "normal")
    elif mode == "attack":
        pool = np.flatnonzero(names.to_numpy() != "normal")
    elif mode == "specific":
        pool = np.flatnonzero(names.to_numpy() == attack)
    else:
        pool = np.arange(len(names))
    return rng.choice(pool, size=min(n, len(pool)), replace=False)


def load_model():
    return np.load(MODELS / "weights.npy"), float(np.load(MODELS / "bias.npy")[0])


# ---------------- server process management ----------------
_procs = {}  # kind -> Popen, only processes THIS app started
_SCRIPTS = {"he": ("server.py", PORT), "plain": ("server_plain.py", PLAIN_PORT)}


def port_listening(port):
    """True if something is already bound/listening on the port. Probes by trying to bind (no connection is
    made, so it cannot disturb the single-client servers). On Windows a refused loopback connect can take ~2 s,
    which is why connecting is not used."""
    with socket.socket() as s:
        if sys.platform != "win32":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # ignore TIME_WAIT; still fails if listening
        try:
            s.bind((HOST, port))
            return False
        except OSError as e:
            # Only "address in use" means a server holds the port. Other errors (e.g. Windows reserving the
            # port, WinError 10013) must not grey out the Start button; starting will then report the real error.
            return e.errno == errno.EADDRINUSE or getattr(e, "winerror", None) == 10048


def started_by_app(kind):
    p = _procs.get(kind)
    return p is not None and p.poll() is None


def start_server(kind):
    script, port = _SCRIPTS[kind]
    if port_listening(port):
        return "already running"
    LOG_PATH.parent.mkdir(exist_ok=True)
    log = open(LOG_PATH, "ab")
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    _procs[kind] = subprocess.Popen([sys.executable, "-u", str(SRC / script)], cwd=str(SRC),
                                    stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    for _ in range(100):
        if port_listening(port):
            return "started"
        if _procs[kind].poll() is not None:
            return f"server exited with code {_procs[kind].returncode} (see results/ui_server_log.txt)"
        time.sleep(0.1)
    return "timed out waiting for server"


def stop_server(kind):
    """Kills only a server this app started."""
    p = _procs.get(kind)
    if p is None or p.poll() is not None:
        return False
    p.terminate()
    try:
        p.wait(5)
    except subprocess.TimeoutExpired:
        p.kill()
    return True


def read_server_status():
    try:
        return json.loads(STATUS_PATH.read_text())
    except (OSError, ValueError):
        return None


# ---------------- encrypted client ----------------
class ServerUnavailable(Exception):
    pass


class HEClient:
    """Holds the CKKS context (incl. secret key, never sent) and one long-lived TCP session to server.py,
    so the ~35 MB public context is uploaded only once per session."""

    def __init__(self):
        self.ctx = client_make_context()
        self.pub = client_public_context_bytes(self.ctx)
        self.sock = None
        self.upload_s = None
        self.upload_started = None

    @property
    def connected(self):
        return self.sock is not None

    def connect(self):
        self.close()
        try:
            s = socket.create_connection((HOST, PORT), timeout=5)
            s.settimeout(120)
            self.upload_started = time.time()
            t = time.perf_counter()
            send_msg(s, self.pub)
            self.upload_s = time.perf_counter() - t
            self.sock = s
        except OSError as e:
            raise ServerUnavailable(f"Cannot reach the encrypted server on {HOST}:{PORT} ({e}). "
                                    "Click 'Start server' in the sidebar.") from e

    def close(self):
        if self.sock is not None:
            try:
                self.sock.sendall(struct.pack(">Q", 0))
            except OSError:
                pass
            try:
                self.sock.close()
            except OSError:
                pass
        self.sock = None

    def _classify_once(self, x):
        t0 = time.perf_counter()
        enc = client_encrypt(self.ctx, x)
        t_enc = time.perf_counter() - t0
        t1 = time.perf_counter()
        send_msg(self.sock, enc)
        resp = recv_msg(self.sock)
        t_rtt = time.perf_counter() - t1
        t2 = time.perf_counter()
        logit, pred = client_decrypt(self.ctx, resp)
        t_dec = time.perf_counter() - t2
        return {"logit": float(logit), "pred": pred, "prob": float(sigmoid(logit)),
                "t_encrypt": t_enc, "t_rtt": t_rtt, "t_decrypt": t_dec,
                "sent_bytes": 8 + len(enc), "recv_bytes": 8 + len(resp), "ct_size": len(enc),
                "ct_preview": enc[:256], "payload_preview": None}

    def classify(self, x):
        for attempt in (0, 1):
            if not self.connected:
                self.connect()
            try:
                return self._classify_once(x)
            except (OSError, ConnectionError, struct.error):
                self.sock = None  # dead session (server restarted?) -> reconnect once
                if attempt:
                    raise ServerUnavailable("Lost connection to the encrypted server. Is it still running?")


def classify_plain_batch(Xs):
    """INSECURE: sends raw feature values as readable text to server_plain.py. One short connection."""
    out = []
    try:
        s = socket.create_connection((HOST, PLAIN_PORT), timeout=5)
    except OSError as e:
        raise ServerUnavailable(f"Cannot reach the plaintext server on {HOST}:{PLAIN_PORT} ({e}). "
                                "Click 'Start server' for the plaintext server in the sidebar.") from e
    with s:
        s.settimeout(30)
        try:
            for x in Xs:
                payload = ",".join(f"{v:.6f}" for v in x).encode()
                t = time.perf_counter()
                send_msg(s, payload)
                resp = recv_msg(s)
                rtt = time.perf_counter() - t
                logit = float(resp.decode())
                out.append({"logit": logit, "pred": int(logit > 0), "prob": float(sigmoid(logit)),
                            "t_encrypt": 0.0, "t_rtt": rtt, "t_decrypt": 0.0,
                            "sent_bytes": 8 + len(payload), "recv_bytes": 8 + len(resp),
                            "ct_size": len(payload), "ct_preview": payload[:256],
                            "payload_preview": payload[:256].decode()})
            s.sendall(struct.pack(">Q", 0))
        except (OSError, ConnectionError) as e:
            raise ServerUnavailable(f"Lost connection to the plaintext server ({e}).") from e
    return out


def run_batch(client, X, idxs, mode="encrypted", progress=None):
    """Classify the given rows. Returns list of result dicts (one per row)."""
    results = []
    if mode == "plaintext":
        res = classify_plain_batch([X[i] for i in idxs])
        for k, (i, r) in enumerate(zip(idxs, res)):
            r["idx"] = int(i)
            results.append(r)
            if progress:
                progress(k + 1, len(idxs))
        return results
    for k, i in enumerate(idxs):
        r = client.classify(X[i])
        r["idx"] = int(i)
        results.append(r)
        if progress:
            progress(k + 1, len(idxs))
    return results


def hexdump(b, width=16):
    lines = []
    for off in range(0, len(b), width):
        chunk = b[off:off + width]
        lines.append(f"{off:04x}  {chunk.hex(' '):<{width * 3 - 1}}  "
                     + "".join(chr(c) if 32 <= c < 127 else "." for c in chunk))
    return "\n".join(lines)
