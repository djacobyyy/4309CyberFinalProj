"""CKKS encrypted logistic-regression inference, split into client and server roles."""
import json
import sys
import time
import numpy as np
import tenseal as ts
from data import load_dataset, MODELS, ROOT


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ---------------- client ----------------
def client_make_context():
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192, coeff_mod_bit_sizes=[60, 40, 40, 60])
    ctx.global_scale = 2 ** 40
    ctx.generate_galois_keys()  # needed for dot (rotations)
    return ctx


def client_public_context_bytes(ctx):
    """Context WITHOUT the secret key: this is all the server ever sees."""
    return ctx.serialize(save_public_key=True, save_secret_key=False,
                         save_galois_keys=True, save_relin_keys=True)


def client_encrypt(ctx, x):
    return ts.ckks_vector(ctx, x.tolist()).serialize()


def client_decrypt(ctx, enc_bytes):
    logit = ts.ckks_vector_from(ctx, enc_bytes).decrypt()[0]
    return logit, int(sigmoid(logit) >= 0.5)


# ---------------- server ----------------
class Server:
    def __init__(self, public_ctx_bytes, weights, bias):
        self.ctx = ts.context_from(public_ctx_bytes)  # no secret key here
        assert not self.ctx.has_secret_key()
        self.w, self.b = weights.tolist(), float(bias)

    def score(self, enc_bytes):
        enc_x = ts.ckks_vector_from(self.ctx, enc_bytes)
        return (enc_x.dot(self.w) + self.b).serialize()


def main(n=500):
    w = np.load(MODELS / "weights.npy")
    b = float(np.load(MODELS / "bias.npy")[0])
    _, _, Xte, yte = load_dataset()
    rng = np.random.default_rng(0)
    idx = rng.choice(len(yte), n, replace=False)

    ctx = client_make_context()
    pub = client_public_context_bytes(ctx)
    server = Server(pub, w, b)
    t_enc = t_cmp = t_dec = 0.0
    ct_sizes, res_sizes, errs, pe, pp = [], [], [], [], []
    for i in idx:
        x = Xte[i]
        t = time.perf_counter(); eb = client_encrypt(ctx, x); t_enc += time.perf_counter() - t
        t = time.perf_counter(); rb = server.score(eb); t_cmp += time.perf_counter() - t
        t = time.perf_counter(); logit, p = client_decrypt(ctx, rb); t_dec += time.perf_counter() - t
        plain_logit = float(x @ w + b)
        errs.append(abs(logit - plain_logit))
        pe.append(p)
        pp.append(int(plain_logit > 0))
        ct_sizes.append(len(eb))
        res_sizes.append(len(rb))
    pe, pp, y = np.array(pe), np.array(pp), yte[idx]
    out = {
        "n_samples": n, "n_features": int(len(w)),
        "ckks_params": {"poly_modulus_degree": 8192, "coeff_mod_bit_sizes": [60, 40, 40, 60], "global_scale_bits": 40},
        "agreement_enc_vs_plain": float((pe == pp).mean()),
        "max_abs_logit_error": float(max(errs)), "mean_abs_logit_error": float(np.mean(errs)),
        "accuracy_encrypted": float((pe == y).mean()), "accuracy_plain_same_samples": float((pp == y).mean()),
        "avg_encrypt_s": t_enc / n, "avg_server_compute_s": t_cmp / n, "avg_decrypt_s": t_dec / n,
        "ciphertext_bytes_request_avg": float(np.mean(ct_sizes)),
        "ciphertext_bytes_response_avg": float(np.mean(res_sizes)),
        "public_context_bytes": len(pub),
        "plaintext_vector_bytes_float64": int(len(w) * 8),
        "expansion_factor_request": float(np.mean(ct_sizes) / (len(w) * 8)),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "encrypted_vs_plain.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 500)
