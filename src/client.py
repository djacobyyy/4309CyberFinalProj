"""TCP client: encrypts N test records, sends them to server.py, decrypts the returned scores."""
import socket
import struct
import sys
import numpy as np
from data import load_dataset
from he_inference import client_make_context, client_public_context_bytes, client_encrypt, client_decrypt
from server import HOST, PORT, recv_msg, send_msg


def main(n=20):
    _, _, Xte, yte = load_dataset()
    ctx = client_make_context()
    idx = np.random.default_rng(1).choice(len(yte), n, replace=False)
    correct = 0
    with socket.create_connection((HOST, PORT)) as s:
        send_msg(s, client_public_context_bytes(ctx))
        for i in idx:
            send_msg(s, client_encrypt(ctx, Xte[i]))
            logit, pred = client_decrypt(ctx, recv_msg(s))
            correct += pred == yte[i]
            print(f"sample {i}: logit={logit:+.4f} -> {'ATTACK' if pred else 'normal'} (true {'attack' if yte[i] else 'normal'})")
        s.sendall(struct.pack(">Q", 0))
    print(f"accuracy over {n} samples: {correct / n:.3f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
