"""Streamlit UI: Privacy-Preserving Intrusion Detection with Homomorphic Encryption.
Run from the project root:  python -m streamlit run src/app.py"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import ui_client as uc
from data import ROOT

st.set_page_config(page_title="Encrypted Intrusion Detection", page_icon="🛡️", layout="wide")


# ---------------- cached resources ----------------
@st.cache_resource(show_spinner="Loading NSL-KDD test data...")
def get_data():
    return uc.load_test_data()


@st.cache_resource(show_spinner="Generating encryption keys (one time, a few seconds)...")
def get_client():
    return uc.HEClient()


@st.cache_resource
def get_model():
    return uc.load_model()


feats, X, y_true, names = get_data()
client = get_client()
W, B = get_model()

# ---------------- sidebar ----------------
sb = st.sidebar
sb.title("🛡️ Controls")

he_up = client.connected or uc.started_by_app("he") or uc.port_listening(uc.PORT)
sb.subheader("Encrypted server (port 5555)")
sb.markdown("🟢 **Running**" if he_up else "🔴 **Not running**")
c1, c2 = sb.columns(2)
if c1.button("Start server", key="start_he", disabled=he_up, width="stretch"):
    with st.spinner("Starting server..."):
        msg = uc.start_server("he")
    (st.toast if msg == "started" else st.error)(f"Encrypted server: {msg}")
    st.rerun()
if c2.button("Stop server", key="stop_he", disabled=not uc.started_by_app("he"), width="stretch"):
    client.close()
    uc.stop_server("he")
    st.rerun()
if he_up and not uc.started_by_app("he"):
    sb.caption("Started outside this app, so it can only be stopped from where it was started.")
if client.connected:
    sb.caption("Session open: public keys already uploaded. "
               "Disconnect to free the server for the CLI client.")
    if sb.button("Disconnect session", width="stretch"):
        client.close()
        st.rerun()

sb.divider()
sb.subheader("Choose records")
n_rec = sb.slider("Number of records", 1, 50, 10)
filt = sb.selectbox("Filter", ["Random", "Only normal", "Only attacks", "A specific attack type"])
attack_types = names[names != "normal"].value_counts()
specific = None
if filt == "A specific attack type":
    specific = sb.selectbox("Attack type", list(attack_types.index),
                            format_func=lambda a: f"{a} ({attack_types[a]} in test set)")

sb.divider()
plain_mode = sb.toggle("Plaintext mode (INSECURE, for Wireshark comparison)", value=False)
if plain_mode:
    sb.error("INSECURE: raw feature values are sent unencrypted to port 5556. "
             "Anyone sniffing the network can read them.")
    plain_up = uc.port_listening(uc.PLAIN_PORT)
    sb.markdown("🟢 Plaintext server running" if plain_up else "🔴 Plaintext server not running")
    p1, p2 = sb.columns(2)
    if p1.button("Start", key="start_pl", disabled=plain_up, width="stretch"):
        msg = uc.start_server("plain")
        (st.toast if msg == "started" else st.error)(f"Plaintext server: {msg}")
        st.rerun()
    if p2.button("Stop", key="stop_pl", disabled=not uc.started_by_app("plain"), width="stretch"):
        uc.stop_server("plain")
        st.rerun()
go = sb.button("🔒 Encrypt & Classify" if not plain_mode else "⚠️ Send PLAINTEXT & Classify",
               type="primary", width="stretch")

# ---------------- run ----------------
if go:
    mode = "plaintext" if plain_mode else "encrypted"
    mode_key = {"Random": "random", "Only normal": "normal", "Only attacks": "attack",
                "A specific attack type": "specific"}[filt]
    idxs = uc.pick_indices(names, n_rec, mode_key, specific)
    try:
        if mode == "encrypted":
            if not uc.port_listening(uc.PORT) and not client.connected:
                raise uc.ServerUnavailable("The encrypted server is not running. "
                                           "Click 'Start server' in the sidebar, then try again.")
            if not client.connected:
                with st.spinner(f"Uploading public keys ({len(client.pub) / 1e6:.0f} MB, one time)..."):
                    client.connect()
        bar = st.progress(0.0, text="Classifying...")
        results = uc.run_batch(client, X, idxs, mode,
                               progress=lambda k, n: bar.progress(k / n, text=f"Record {k}/{n}"))
        bar.empty()
        verified = None
        if mode == "encrypted":
            st_ = uc.read_server_status()
            verified = bool(st_ and st_.get("context_received") and st_.get("has_secret_key") is False
                            and st_.get("context_bytes") == len(client.pub))
        st.session_state["run"] = {"mode": mode, "results": results, "verified_no_key": verified,
                                   "upload_s": client.upload_s, "ctx_bytes": len(client.pub)}
    except uc.ServerUnavailable as e:
        st.session_state.pop("run", None)
        st.error(f"🔌 {e}")
    except Exception as e:  # keep the demo friendly: never show a traceback
        st.session_state.pop("run", None)
        st.error(f"Something went wrong: {type(e).__name__}: {e}")

# ---------------- tabs ----------------
st.title("Privacy-Preserving Intrusion Detection")
st.caption("A server classifies network connections as ATTACK or NORMAL **without ever seeing the data** "
           "(homomorphic encryption, CKKS via TenSEAL).")
tab_demo, tab_cmp, tab_about = st.tabs(["🔍 Live demo", "⚖️ Plain vs Encrypted", "📘 About / How it works"])


def build_table(run):
    rows = []
    for r in run["results"]:
        i = r["idx"]
        truth = int(y_true[i])
        rows.append({
            "Record": i, "Protocol": feats.at[i, "protocol_type"], "Service": feats.at[i, "service"],
            "Src bytes": int(feats.at[i, "src_bytes"]), "Dst bytes": int(feats.at[i, "dst_bytes"]),
            "True label": names.iloc[i],
            "Verdict": "🚨 ATTACK" if r["pred"] else "✅ NORMAL",
            "Attack probability": round(r["prob"] * 100, 1),
            "Check": "✔ correct" if r["pred"] == truth else "✘ wrong",
        })
    return pd.DataFrame(rows)


def color_verdict(v):
    return ("background-color:#fde2e2;color:#9b1c1c;font-weight:700" if "ATTACK" in v
            else "background-color:#dcf5e3;color:#166534;font-weight:700")


def color_check(v):
    return "color:#166534;font-weight:700" if "correct" in v else "color:#b91c1c;font-weight:700"


with tab_demo:
    run = st.session_state.get("run")
    if not run:
        st.info("👈 Start the server, pick how many records to check, and press **Encrypt & Classify**.")
    else:
        res, enc = run["results"], run["mode"] == "encrypted"
        if enc:
            st.success("🔒 Every record below was **encrypted on this side** before being sent. "
                       "The server never saw the real values or the secret key.")
        else:
            st.error("⚠️ PLAINTEXT MODE (insecure): the server and anyone on the network could read these values.")
        df = build_table(run)
        n = len(df)
        acc = (df["Check"] == "✔ correct").mean()
        tiles = st.columns(6)
        tiles[0].metric("Records checked", n)
        tiles[1].metric("Attacks detected", f"{(df['Verdict'] == '🚨 ATTACK').sum()} / {n}")
        tiles[2].metric("Accuracy vs true labels", f"{acc:.0%}")
        tiles[3].metric("Avg round-trip", f"{np.mean([r['t_rtt'] for r in res]) * 1000:.0f} ms")
        tiles[4].metric("Bytes sent", f"{sum(r['sent_bytes'] for r in res) / 1024:,.0f} KB")
        tiles[5].metric("Bytes received", f"{sum(r['recv_bytes'] for r in res) / 1024:,.0f} KB")
        if enc:
            st.caption(f"Plus a one-time upload of the public keys: {run['ctx_bytes'] / 1e6:.1f} MB "
                       "(sent once per session, not counted above). "
                       "Round-trip = send ciphertext, server computes on it, receive encrypted answer.")

        styled = df.style.map(color_verdict, subset=["Verdict"]).map(color_check, subset=["Check"])
        st.dataframe(styled, hide_index=True, width="stretch",
                     column_config={"Attack probability": st.column_config.ProgressColumn(
                         "Attack probability", min_value=0, max_value=100, format="%.1f%%",
                         help="sigmoid(decrypted score). Above 50% means ATTACK."),
                         "Src bytes": st.column_config.NumberColumn(format="%d"),
                         "Dst bytes": st.column_config.NumberColumn(format="%d")})

        st.subheader("🕵️ What the server sees vs. what the client sees")
        pick = st.selectbox("Inspect record", range(n), format_func=lambda k: (
            f"#{df.at[k, 'Record']}: {df.at[k, 'True label']} -> {df.at[k, 'Verdict']}"))
        r = res[pick]
        i = r["idx"]
        left, right = st.columns(2)
        with left:
            st.markdown("#### 👤 Client sees (readable)")
            st.dataframe(pd.DataFrame({"feature": feats.columns,
                                       "value": feats.iloc[i].astype(str).to_numpy()}),
                         hide_index=True, height=300, width="stretch")
            st.markdown(f"**True label:** `{names.iloc[i]}`  \n"
                        f"**Decrypted score:** `{r['logit']:+.4f}` -> {r['prob']:.1%} attack -> "
                        f"**{df.at[pick, 'Verdict']}**")
        with right:
            if enc:
                st.markdown("#### 🖥️ Server sees (encrypted)")
                st.code(uc.hexdump(r["ct_preview"]), language=None)
                st.caption("First 256 bytes of the ciphertext, as hex.")
                a, b = st.columns(2)
                a.metric("Plaintext size", f"{len(W) * 8} B")
                b.metric("Ciphertext size", f"{r['ct_size'] / 1024:.0f} KB",
                         f"{r['ct_size'] / (len(W) * 8):.0f}x bigger", delta_color="off")
                ver = run["verified_no_key"]
                if ver:
                    st.success("🔑 **Server holds secret key: NO** (reported by the server itself, "
                               "see results/server_status.json)")
                elif ver is False:
                    st.warning("Server holds secret key: could not be verified (status file missing or mismatched).")
            else:
                st.markdown("#### 🖥️ Server sees (PLAINTEXT, insecure)")
                st.code(r["payload_preview"] + " ...", language=None)
                st.error("Every feature value is readable by the server and by anyone sniffing the network.")
                st.metric("Payload size", f"{r['ct_size']} B")

# ---------------- plain vs encrypted ----------------
with tab_cmp:
    try:
        enc_j = json.loads((ROOT / "results" / "encrypted_vs_plain.json").read_text())
        pl_j = json.loads((ROOT / "results" / "plaintext_metrics.json").read_text())
    except (OSError, ValueError) as e:
        st.error(f"Could not load the results JSON files in results/: {e}")
        st.stop()
    n_s = enc_j["n_samples"]
    enc_ms = (enc_j["avg_encrypt_s"] + enc_j["avg_server_compute_s"] + enc_j["avg_decrypt_s"]) * 1000
    t = time.perf_counter()
    for k in range(2000):
        float(X[k] @ W + B)
    plain_ms = (time.perf_counter() - t) / 2000 * 1000
    pt_b, ct_b = enc_j["plaintext_vector_bytes_float64"], enc_j["ciphertext_bytes_request_avg"]

    m = st.columns(5)
    m[0].metric("Accuracy (plain, full test set)", f"{pl_j['accuracy']:.1%}")
    m[1].metric(f"Accuracy (encrypted, {n_s} records)", f"{enc_j['accuracy_encrypted']:.1%}")
    m[2].metric("Agreement enc vs plain", f"{enc_j['agreement_enc_vs_plain']:.0%}")
    m[3].metric("Time per record (encrypted)", f"{enc_ms:.0f} ms",
                f"{plain_ms:.3f} ms plain (measured now)", delta_color="off")
    m[4].metric("Size expansion", f"{enc_j['expansion_factor_request']:.0f}x",
                f"{pt_b} B -> {ct_b / 1024:.0f} KB", delta_color="off")

    def bars(df, title, fmt, log=False, colors=None):
        scale = alt.Scale(type="log") if log else alt.Scale(zero=True)
        ch = alt.Chart(df).mark_bar().encode(
            x=alt.X("what:N", title=None, sort=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("value:Q", title=title, scale=scale),
            color=alt.Color("what:N", legend=None, scale=alt.Scale(
                range=["#2563eb", "#16a34a", "#9333ea", "#ea580c"])),
            tooltip=["what", alt.Tooltip("value:Q", format=fmt)]).properties(height=260)
        return ch

    c1, c2, c3 = st.columns(3)
    c1.altair_chart(bars(pd.DataFrame({
        "what": ["Plain (full test)", f"Plain ({n_s} sample)", f"Encrypted ({n_s} sample)"],
        "value": [pl_j["accuracy"] * 100, enc_j["accuracy_plain_same_samples"] * 100,
                  enc_j["accuracy_encrypted"] * 100]}), "Accuracy %", ".1f"), width="stretch")
    c2.altair_chart(bars(pd.DataFrame({"what": ["Plain", "Encrypted"], "value": [plain_ms, enc_ms]}),
                         "ms per record (log scale)", ".3f", log=True), width="stretch")
    c3.altair_chart(bars(pd.DataFrame({"what": ["Plain", "Encrypted"], "value": [pt_b, ct_b]}),
                         "bytes per record (log scale)", ",.0f", log=True), width="stretch")

    st.markdown(f"""
- **Same answers:** the encrypted classifier agreed with the plaintext one on {enc_j['agreement_enc_vs_plain']:.0%} of {n_s} records
  (largest score difference {enc_j['max_abs_logit_error']:.1e}), so encryption costs no accuracy.
- **Not magic accuracy:** the model itself is a simple logistic regression (about {pl_j['accuracy']:.0%} on the harder NSL-KDD test set); encryption protects privacy, it does not make the detector smarter.
- **The price is speed and size:** about {enc_ms:.0f} ms per record instead of a tiny fraction of a millisecond, and each record grows ~{enc_j['expansion_factor_request']:.0f}x ({pt_b} bytes to ~{ct_b / 1024:.0f} KB).
- **One-time cost:** the public keys are {enc_j['public_context_bytes'] / 1e6:.0f} MB, uploaded once per session.
""")
    with st.expander("Time breakdown per record (encrypted)"):
        st.write(f"Encrypt {enc_j['avg_encrypt_s'] * 1000:.1f} ms (client) + server compute "
                 f"{enc_j['avg_server_compute_s'] * 1000:.1f} ms + decrypt {enc_j['avg_decrypt_s'] * 1000:.1f} ms (client). "
                 "Source: results/encrypted_vs_plain.json. The plaintext time is timed live by this page.")

# ---------------- about ----------------
with tab_about:
    st.header("How it works, in 5 steps")
    st.markdown("""
**The problem.** An intrusion detector needs to look at network-connection details (protocol, bytes
transferred, error rates...). Those can be sensitive. We want a *server* to do the detection without ever
seeing them.

**The idea: homomorphic encryption.** You can do maths on locked data and get a locked answer that only the
key owner can open. Think of a glovebox: the server reaches in with gloves, computes, and never touches the
contents.

1. **🔐 Client encrypts.** The client turns the 122 numbers describing a connection into a ciphertext using
   its **secret key**. The secret key never leaves the client.
2. **📡 Client sends.** Only the ciphertext (plus public keys that can *lock* but not *unlock*) goes over the
   network. Anyone sniffing sees scrambled bytes (try Wireshark on port 5555).
3. **🧮 Server computes on the ciphertext.** The server multiplies by its model weights and adds the bias
   (logistic regression: `score = w · x + b`) directly on encrypted data. It has **no secret key**, so it learns nothing.
4. **📦 Server returns an encrypted score.** The answer is still locked.
5. **🔓 Client decrypts.** Only the client can open it, apply a sigmoid to get a probability, and decide:
   above 50% is 🚨 ATTACK, otherwise ✅ NORMAL.

**What this demo shows.** Same verdicts as the normal (plaintext) detector, but the server never sees a
single readable feature. Use the *Plaintext mode* toggle to send the same data unencrypted and compare in Wireshark.

**Honest limits.** Encryption is slower and ~340x larger. Here the model weights are *not* secret (the server
holds them in plain form); we protect the client's data, not the model. The classifier is a simple linear model
with ~75% accuracy on NSL-KDD's test set. CKKS arithmetic is approximate (tiny rounding errors around 1e-5, which never flipped a verdict in our tests).

**Tech:** NSL-KDD dataset, scikit-learn logistic regression, TenSEAL / Microsoft SEAL (CKKS, poly modulus 8192,
scale 2^40), plain TCP sockets, Streamlit.
""")
