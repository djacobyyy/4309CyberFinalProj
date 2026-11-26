"""Headless smoke test: starts server(s) via the same code the UI uses, runs encrypted + plaintext paths, stops them.
Run from project root: python src/test_ui_client.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import ui_client as uc

feats, X, y, names = uc.load_test_data()
print("data", X.shape, "attack names:", names.nunique())
print("start he:", uc.start_server("he"))
print("start plain:", uc.start_server("plain"))
try:
    client = uc.HEClient()
    client.connect()
    idxs = uc.pick_indices(names, 6, "specific", "neptune", np.random.default_rng(0))
    res = uc.run_batch(client, X, idxs, "encrypted")
    w, b = uc.load_model()
    for r in res:
        plain = float(X[r["idx"]] @ w + b)
        print(f"enc idx={r['idx']} {names.iloc[r['idx']]:8s} logit={r['logit']:+.4f} plain={plain:+.4f} pred={r['pred']} "
              f"rtt={r['t_rtt']*1000:.0f}ms ct={r['ct_size']}B")
        assert abs(r["logit"] - plain) < 1e-3
    status = uc.read_server_status(); print("server status:", status)
    assert status["has_secret_key"] is False and status["context_bytes"] == len(client.pub)
    # second batch re-uses connection (no re-upload)
    res2 = uc.run_batch(client, X, uc.pick_indices(names, 5, "normal"), "encrypted")
    print("batch2 on same session OK", len(res2))
    pres = uc.run_batch(None, X, idxs, "plaintext")
    for r in pres: print("plain idx", r["idx"], f"{r['logit']:+.4f}", r["payload_preview"][:40])
    client.close()
    # server restart robustness: stop, then classify must raise ServerUnavailable
    client.connect(); uc.stop_server("he")
    try:
        client.classify(X[0]); print("UNEXPECTED success")
    except uc.ServerUnavailable as e:
        print("graceful error OK:", str(e)[:70])
finally:
    uc.stop_server("he"); uc.stop_server("plain")
print("still listening? he", uc.port_listening(5555), "plain", uc.port_listening(5556))
