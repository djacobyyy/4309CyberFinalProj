"""Streamlit UI: Privacy-Preserving Intrusion Detection with Homomorphic Encryption.
Run from the project root:  python -m streamlit run src/app.py
All custom styling lives in src/style.css; theme in .streamlit/config.toml."""
import html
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

ACCENT, PLAIN_C = "#0e7490", "#94a3b8"  # Encrypted = accent, Plain = slate (used by every chart)
st.markdown(f"<style>{(Path(__file__).parent / 'style.css').read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True)


def esc(x):
    return html.escape(str(x))


def fmt_bytes(n):
    return f"{n / 1e6:.2f} MB" if n >= 1e6 else f"{n / 1024:,.0f} KB" if n >= 1024 else f"{n:,.0f} B"


def tile(label, value, sub="", accent=False):
    return (f'<div class="tile{" accent" if accent else ""}"><div class="lbl">{esc(label)}</div>'
            f'<div class="val">{esc(value)}</div><div class="sub">{esc(sub) or "&nbsp;"}</div></div>')


def tiles(items):
    st.markdown(f'<div class="tiles">{"".join(items)}</div>', unsafe_allow_html=True)


def pill(text, kind=""):
    dot = '<span class="dot"></span>' if kind in ("ok", "off") else ""
    return f'<span class="pill {kind}">{dot}{esc(text)}</span>'


def mono_lines(text):
    return "".join(f'<div class="hx">{esc(line)}</div>' for line in text.splitlines())


def label(text):
    st.sidebar.markdown(f'<div class="sb-label">{esc(text)}</div>', unsafe_allow_html=True)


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
he_up = client.connected or uc.started_by_app("he") or uc.port_listening(uc.PORT)

label("Encrypted server")
sb.markdown(pill(f"Running · port {uc.PORT}", "ok") if he_up else pill(f"Stopped · port {uc.PORT}", "off"),
            unsafe_allow_html=True)
c1, c2 = sb.columns(2)
if c1.button("Start", key="start_he", disabled=he_up, width="stretch"):
    with st.spinner("Starting server..."):
        msg = uc.start_server("he")
    (st.toast if msg == "started" else st.error)(f"Encrypted server: {msg}")
    st.rerun()
if c2.button("Stop", key="stop_he", disabled=not uc.started_by_app("he"), width="stretch"):
    client.close()
    uc.stop_server("he")
    st.rerun()
if he_up and not uc.started_by_app("he"):
    sb.caption("Started outside this app; stop it where it was started.")
if client.connected:
    if sb.button("Disconnect session", width="stretch",
                 help="Public keys are already uploaded. Disconnect to free the server for the CLI client."):
        client.close()
        st.rerun()

label("Records")
n_rec = sb.slider("Number of records", 1, 50, 10)
filt = sb.selectbox("Filter", ["Random", "Only normal", "Only attacks", "A specific attack type"])
attack_types = names[names != "normal"].value_counts()
specific = None
if filt == "A specific attack type":
    specific = sb.selectbox("Attack type", list(attack_types.index),
                            format_func=lambda a: f"{a} ({attack_types[a]} in test set)")

label("Mode")
plain_mode = sb.toggle("Plaintext mode (insecure)", value=False,
                       help="Sends raw feature values unencrypted to port 5556, for Wireshark comparison.")
if plain_mode:
    sb.error("Raw values are sent unencrypted. Anyone sniffing the network can read them.")
    plain_up = uc.port_listening(uc.PLAIN_PORT)
    sb.markdown(pill(f"Plaintext server running · {uc.PLAIN_PORT}", "ok") if plain_up
                else pill(f"Plaintext server stopped · {uc.PLAIN_PORT}", "off"), unsafe_allow_html=True)
    p1, p2 = sb.columns(2)
    if p1.button("Start", key="start_pl", disabled=plain_up, width="stretch"):
        msg = uc.start_server("plain")
        (st.toast if msg == "started" else st.error)(f"Plaintext server: {msg}")
        st.rerun()
    if p2.button("Stop", key="stop_pl", disabled=not uc.started_by_app("plain"), width="stretch"):
        uc.stop_server("plain")
        st.rerun()
sb.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
go = sb.button("Encrypt & Classify" if not plain_mode else "Send PLAINTEXT & Classify",
               type="primary", icon=":material/lock:" if not plain_mode else ":material/warning:",
               width="stretch")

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
                                           "Click 'Start' in the sidebar, then try again.")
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
        st.error(f"{e}", icon=":material/power_off:")
    except Exception as e:  # keep the demo friendly: never show a traceback
        st.session_state.pop("run", None)
        st.error(f"Something went wrong: {type(e).__name__}: {e}")

# ---------------- hero ----------------
last = st.session_state.get("run")
key_txt = ("Secret key on server: none (verified)" if last and last.get("verified_no_key")
           else "Secret key on server: none")
hero_server = pill("Server: running", "ok") if he_up else pill("Server: stopped", "off")
st.markdown(
    '<div class="hero"><h1>Privacy-Preserving Intrusion Detection</h1>'
    '<p>A server flags attacks in network traffic without ever seeing the data.</p>'
    f'<div class="pills">{pill("CKKS · TenSEAL", "accent")}{hero_server}{pill(key_txt)}</div></div>',
    unsafe_allow_html=True)

tab_demo, tab_cmp, tab_about = st.tabs(["Live demo", "Plain vs Encrypted", "How it works"])


def build_table(run):
    rows = []
    for r in run["results"]:
        i = r["idx"]
        truth = int(y_true[i])
        rows.append({
            "Record": i, "Service": f"{feats.at[i, 'protocol_type']} / {feats.at[i, 'service']}",
            "Bytes src / dst": f"{int(feats.at[i, 'src_bytes']):,} / {int(feats.at[i, 'dst_bytes']):,}",
            "True label": names.iloc[i],
            "Verdict": "ATTACK" if r["pred"] else "NORMAL",
            "Attack probability": round(r["prob"] * 100, 1),
            "OK": "✓" if r["pred"] == truth else "✗",
        })
    return pd.DataFrame(rows)


def color_verdict(v):
    return ("background-color:#fde8e8;color:#b91c1c;font-weight:700;text-align:center" if v == "ATTACK"
            else "background-color:#dcf5e3;color:#15803d;font-weight:700;text-align:center")


def color_check(v):
    return ("color:#15803d;font-weight:800;text-align:center" if v == "✓"
            else "color:#b91c1c;font-weight:800;text-align:center")


def chip(verdict):
    return f'<span class="chip {"bad" if verdict == "ATTACK" else "good"}">{verdict}</span>'


with tab_demo:
    run = st.session_state.get("run")
    if not run:
        st.markdown('<div class="empty"><b>No results yet</b>Start the server, choose how many records to '
                    'check, then press <b style="display:inline;font-size:inherit">Encrypt &amp; Classify</b> '
                    'in the sidebar.</div>', unsafe_allow_html=True)
    else:
        res, enc = run["results"], run["mode"] == "encrypted"
        if enc:
            st.markdown('<div class="banner ok">Every record below was <b>encrypted on this side</b> before '
                        'it was sent. The server never saw the real values or the secret key.</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="banner warn"><b>Plaintext mode (insecure).</b> The server and anyone on '
                        'the network could read these values.</div>', unsafe_allow_html=True)
        df = build_table(run)
        n = len(df)
        acc = (df["OK"] == "✓").mean()
        tiles([
            tile("Records checked", f"{n}"),
            tile("Attacks detected", f"{(df['Verdict'] == 'ATTACK').sum()} / {n}", accent=True),
            tile("Accuracy", f"{acc:.0%}", "vs true labels"),
            tile("Avg round-trip", f"{np.mean([r['t_rtt'] for r in res]) * 1000:.0f} ms"),
            tile("Sent", fmt_bytes(sum(r["sent_bytes"] for r in res))),
            tile("Received", fmt_bytes(sum(r["recv_bytes"] for r in res))),
        ])
        if enc:
            st.markdown(f'<div class="note">Plus a one-time upload of public keys ({run["ctx_bytes"] / 1e6:.1f} MB, '
                        'not counted above). Round-trip = send ciphertext, server computes on it, '
                        'receive the encrypted answer.</div>', unsafe_allow_html=True)

        styled = df.style.map(color_verdict, subset=["Verdict"]).map(color_check, subset=["OK"])
        st.dataframe(styled, hide_index=True, width="stretch",
                     column_config={
                         "Attack probability": st.column_config.ProgressColumn(
                             "Attack probability", width="medium", min_value=0, max_value=100, format="%.1f%%",
                             help="sigmoid(decrypted score). Above 50% means ATTACK."),
                         "OK": st.column_config.TextColumn("OK", width="small",
                                                           help="Does the verdict match the true label?"),
                         "Record": st.column_config.NumberColumn(width="small"),
                     })

        st.markdown('<div class="section-title">Client sees vs. server sees</div>', unsafe_allow_html=True)
        pick = st.selectbox("Inspect record", range(n), format_func=lambda k: (
            f"#{df.at[k, 'Record']}: {df.at[k, 'True label']} → {df.at[k, 'Verdict']}"))
        r = res[pick]
        i = r["idx"]
        verdict = df.at[pick, "Verdict"]
        rows_html = "".join(f"<tr><td>{esc(c)}</td><td>{esc(v)}</td></tr>"
                            for c, v in zip(feats.columns, feats.iloc[i].astype(str).to_numpy()))
        left = (f'<div class="card"><div class="hd">Client<span>readable</span></div>'
                f'<div class="bd"><table>{rows_html}</table></div>'
                f'<div class="ft"><div>True label: <b>{esc(names.iloc[i])}</b></div>'
                f'<div>Decrypted score <b>{r["logit"]:+.3f}</b> → {r["prob"]:.1%} attack → {chip(verdict)}</div>'
                f'</div></div>')
        if enc:
            ratio = r["ct_size"] / (len(W) * 8)
            ver = run["verified_no_key"]
            keyline = ("Server holds secret key: <b>no</b> (reported by the server)" if ver
                       else "Server holds secret key: could not be verified")
            right = (f'<div class="card"><div class="hd">Server<span>encrypted</span></div>'
                     f'<div class="bd">{mono_lines(uc.hexdump(r["ct_preview"], width=8))}</div>'
                     f'<div class="ft"><div>First 256 bytes of the ciphertext. '
                     f'{len(W) * 8} B plaintext → <b>{fmt_bytes(r["ct_size"])}</b> ({ratio:.0f}x)</div>'
                     f'<div>{keyline}</div></div></div>')
        else:
            right = (f'<div class="card"><div class="hd">Server<span>plaintext, insecure</span></div>'
                     f'<div class="bd"><div class="hx wrap">{esc(r["payload_preview"])} ...</div></div>'
                     f'<div class="ft"><div>Every feature value is readable by the server and by anyone '
                     f'sniffing the network.</div><div>Payload size <b>{fmt_bytes(r["ct_size"])}</b></div>'
                     f'</div></div>')
        st.markdown(f'<div class="cards">{left}{right}</div>', unsafe_allow_html=True)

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

    tiles([
        tile("Accuracy, plain", f"{pl_j['accuracy']:.1%}", "full test set"),
        tile("Accuracy, encrypted", f"{enc_j['accuracy_encrypted']:.1%}", f"{n_s} records", accent=True),
        tile("Agreement", f"{enc_j['agreement_enc_vs_plain']:.0%}", "encrypted vs plain verdicts"),
        tile("Time per record", f"{enc_ms:.0f} ms", f"{plain_ms:.3f} ms plain"),
        tile("Size expansion", f"{enc_j['expansion_factor_request']:.0f}x", f"{pt_b} B → {ct_b / 1024:.0f} KB"),
        tile("Public keys", f"{enc_j['public_context_bytes'] / 1e6:.0f} MB", "one-time upload"),
    ])

    def bars(df, ytitle, fmt, log=False):
        scale = (alt.Scale(type="log", domain=[df["value"].min() / 4, df["value"].max() * 4], clamp=True)
                 if log else alt.Scale(zero=True))
        base = alt.Chart(df).encode(
            x=alt.X("what:N", title=None, sort=None, scale=alt.Scale(paddingInner=0.35, paddingOuter=0.1),
                         axis=alt.Axis(labelAngle=0, ticks=False, labelLimit=90)),
            y=alt.Y("value:Q", title=ytitle, scale=scale, axis=alt.Axis(grid=True, gridColor="#eef2f6", tickCount=(4 if log else 5), format=("~g" if log else ",.0f"))),
            color=alt.Color("kind:N", legend=None, scale=alt.Scale(domain=["Plain", "Encrypted"],
                                                                   range=[PLAIN_C, ACCENT])))
        bar = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=34).encode(
            tooltip=["what", alt.Tooltip("value:Q", format=fmt)])
        txt = base.mark_text(dy=-7, fontSize=11, fontWeight="bold", color="#334155").encode(
            text=alt.Text("value:Q", format=fmt))
        return (bar + txt).properties(height=250).configure_view(stroke=None).configure_axis(
            domain=False, labelColor="#475569", titleColor="#475569", titleFontSize=11, labelFontSize=11)

    st.markdown(f'<div class="legend"><span><i style="background:{PLAIN_C}"></i>Plain</span>'
                f'<span><i style="background:{ACCENT}"></i>Encrypted</span></div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="chart-title">Accuracy</div>', unsafe_allow_html=True)
    c1.altair_chart(bars(pd.DataFrame({
        "what": ["Plain, all", f"Plain, {n_s}", f"Enc., {n_s}"],
        "kind": ["Plain", "Plain", "Encrypted"],
        "value": [pl_j["accuracy"] * 100, enc_j["accuracy_plain_same_samples"] * 100,
                  enc_j["accuracy_encrypted"] * 100]}), "Accuracy (%)", ".1f"), width="stretch")
    c2.markdown('<div class="chart-title">Time per record</div>', unsafe_allow_html=True)
    c2.altair_chart(bars(pd.DataFrame({"what": ["Plain", "Encrypted"], "kind": ["Plain", "Encrypted"],
                                       "value": [plain_ms, enc_ms]}),
                         "Milliseconds (log scale)", ".3f", log=True), width="stretch")
    c3.markdown('<div class="chart-title">Size per record</div>', unsafe_allow_html=True)
    c3.altair_chart(bars(pd.DataFrame({"what": ["Plain", "Encrypted"], "kind": ["Plain", "Encrypted"],
                                       "value": [pt_b, ct_b]}),
                         "Bytes (log scale)", ",.0f", log=True), width="stretch")

    st.markdown('<div class="section-title">Takeaways</div>', unsafe_allow_html=True)
    st.markdown(f"""<div class="takeaways">
<div class="take"><b>Same answers.</b> Encrypted and plain verdicts agreed on {enc_j['agreement_enc_vs_plain']:.0%} of {n_s} records (largest score difference {enc_j['max_abs_logit_error']:.1e}).</div>
<div class="take"><b>Not smarter.</b> The model is a simple logistic regression (about {pl_j['accuracy']:.0%} on the harder NSL-KDD test set); encryption protects privacy, not accuracy.</div>
<div class="take"><b>The price is speed and size.</b> About {enc_ms:.0f} ms per record, and each record grows ~{enc_j['expansion_factor_request']:.0f}x ({pt_b} B to ~{ct_b / 1024:.0f} KB).</div>
<div class="take"><b>One-time cost.</b> The {enc_j['public_context_bytes'] / 1e6:.0f} MB of public keys is uploaded once per session.</div>
</div>""", unsafe_allow_html=True)
    with st.expander("Time breakdown per record (encrypted)"):
        st.write(f"Encrypt {enc_j['avg_encrypt_s'] * 1000:.1f} ms (client) + server compute "
                 f"{enc_j['avg_server_compute_s'] * 1000:.1f} ms + decrypt {enc_j['avg_decrypt_s'] * 1000:.1f} ms (client). "
                 "Source: results/encrypted_vs_plain.json. The plaintext time is timed live by this page.")

# ---------------- about ----------------
STEPS = [
    ("Client encrypts", "The 122 numbers describing a connection become a ciphertext under the client's "
                        "<b>secret key</b>, which never leaves the client."),
    ("Client sends", "Only the ciphertext (plus public keys that can lock but not unlock) crosses the network. "
                     "A sniffer sees scrambled bytes; try Wireshark on port 5555."),
    ("Server computes on ciphertext", "It evaluates <code>score = w · x + b</code> directly on encrypted data. "
                                      "With no secret key, it learns nothing."),
    ("Server returns an encrypted score", "The answer is still locked."),
    ("Client decrypts", "Only the client can open it, apply a sigmoid, and decide: above 50% is ATTACK, "
                        "otherwise NORMAL."),
]
with tab_about:
    st.markdown('<div class="lead">Homomorphic encryption lets a server do maths on locked data and return a '
                'locked answer that only the key owner can open, like working through the gloves of a '
                'glovebox without touching the contents.</div>', unsafe_allow_html=True)
    st.markdown('<div class="steps">' + "".join(
        f'<div class="step"><div class="n">{k}</div><div><div class="t">{esc(t)}</div>'
        f'<div class="d">{d}</div></div></div>' for k, (t, d) in enumerate(STEPS, 1)) + '</div>',
        unsafe_allow_html=True)
    st.markdown('<div class="limits"><b>Honest limits.</b> Encryption is slower and ~340x larger. Model weights '
                'are not secret (we protect the client\'s data, not the model). The classifier is a simple '
                'linear model with ~75% accuracy on NSL-KDD\'s test set. CKKS is approximate (errors around '
                '1e-5, which never flipped a verdict in our tests).<br>'
                '<span style="color:#64748b">Stack: NSL-KDD, scikit-learn, TenSEAL / Microsoft SEAL '
                '(CKKS, poly modulus 8192, scale 2^40), TCP sockets, Streamlit. Use the Plaintext mode toggle '
                'to compare traffic in Wireshark.</span></div>', unsafe_allow_html=True)
