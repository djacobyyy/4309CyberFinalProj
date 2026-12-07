# Privacy-Preserving Intrusion Detection with Homomorphic Encryption (Week 1)

A client encrypts NSL-KDD records with CKKS (TenSEAL / Microsoft SEAL). A server evaluates a trained
logistic regression on the ciphertext (`enc_x.dot(w) + b`) and returns an encrypted logit. Only the client
holds the secret key, decrypts the logit, and applies sigmoid / threshold 0.5.

## Layout
```
data/                 KDDTrain+.txt, KDDTest+.txt (raw NSL-KDD, downloaded)
src/data.py           load, one-hot (protocol_type/service/flag), MinMax scale to [0,1], save preprocessor
src/train.py          train LogisticRegression, evaluate on KDDTest+, save weights/bias + metrics
src/he_inference.py   CKKS client/server functions + benchmark (in-process)
src/server.py         (stretch) TCP server, length-prefixed messages, localhost:5555
src/client.py         (stretch) TCP client
models/               preprocessor.joblib, feature_names.txt, weights.npy, bias.npy
results/              plaintext_metrics.json, encrypted_vs_plain.json, client/server logs
requirements.txt
```

## Setup (exact commands used, Windows, Git Bash)
```
conda create -y -n he-ids python=3.10
conda activate he-ids
pip install tenseal numpy pandas scikit-learn matplotlib joblib      # pinned versions in requirements.txt
python -c "import tenseal; print(tenseal.__version__)"               # 0.3.16
mkdir data
curl -L -o "data/KDDTrain+.txt" https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTrain+.txt
curl -L -o "data/KDDTest+.txt"  https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTest+.txt
```
(If `conda` is not on PATH, use `C:\Users\<you>\anaconda3\Scripts\conda.exe` and the env's `python.exe`.)

## Run
```
cd src
python data.py            # prints shapes, writes models/preprocessor.joblib
python train.py           # writes models/weights.npy, bias.npy, results/plaintext_metrics.json
python he_inference.py 500   # encrypted inference on 500 random test samples -> results/encrypted_vs_plain.json
# stretch: two terminals
python server.py
python client.py 20
```

## Design notes
- Preprocessing: 3 categorical columns one-hot encoded (fit on train, unseen test categories -> all zeros),
  38 numeric columns MinMax-scaled to [0,1] (clipped) -> 122 features. Small inputs suit CKKS.
- Label: normal=0, any attack=1. Note the KDDTest+ set has a shifted distribution (57% attack vs 47% in train),
  so plaintext accuracy is lower than on a train split; this is a known NSL-KDD property.
- CKKS: poly_modulus_degree=8192, coeff_mod_bit_sizes=[60,40,40,60], global_scale=2^40, galois keys generated.
- The server is built from `ctx.serialize(save_secret_key=False)` and asserts `has_secret_key()` is False.
- The 122-feature vector fits in one ciphertext (4096 slots), one `dot` (multiply + rotations/sum) per sample.

## Results (actual numbers)
Plaintext logistic regression on KDDTest+ (22,544 records):
accuracy 0.7539, precision 0.9171, recall 0.6242, F1 0.7428; confusion matrix [[TN 8987, FP 724], [FN 4823, TP 8010]].

Encrypted inference, 500 random test samples (seed 0):
| metric | value |
|---|---|
| encrypted vs plaintext prediction agreement | 100% (500/500) |
| max abs logit error | 1.66e-05 (mean 1.52e-05) |
| accuracy of encrypted predictions | 0.746 (identical to plaintext on same samples) |
| avg encrypt time / sample | 7.6 ms |
| avg server compute time / sample | 33.9 ms |
| avg decrypt time / sample | 1.5 ms |
| ciphertext size (request) | ~334,304 bytes vs 976 bytes plaintext (122 x float64), ~343x |
| ciphertext size (response) | ~235,361 bytes |
| serialized public context (one-time, incl. galois+relin keys) | 35,477,534 bytes (~35 MB) |

TCP demo (20 samples, localhost): works end to end; 13/20 correct (consistent with ~75% model accuracy).

## Wireshark note
To capture localhost traffic on Windows, Wireshark needs the Npcap Loopback Adapter (install Npcap with
loopback support, then capture on "Adapter for loopback traffic capture") and filter on `tcp.port == 5555`.
The payload will show opaque ciphertext bytes (the first ~35 MB message is the public context).

## Run the UI (Streamlit)
From PowerShell, in the project root:
```powershell
cd C:\Users\djspe\Downloads\CPP\HE-Intrusion-Detection
C:\Users\djspe\anaconda3\envs\he-ids\python.exe -m pip install -r requirements.txt   # first time only
C:\Users\djspe\anaconda3\envs\he-ids\python.exe -m streamlit run src\app.py
```
Open http://localhost:8501. In the sidebar press **Start server** (launches `src/server.py` on 127.0.0.1:5555; **Stop server**
only stops a server the app itself started). Pick a number of records and a filter, then **Encrypt & Classify**.
The app is a real TCP client of `server.py`, so Wireshark on loopback port 5555 sees the traffic. The ~35 MB public
context is uploaded once per session and the connection is kept open; use **Disconnect session** before running
`python src\client.py` (the server handles one client at a time).

Optional **Plaintext mode (INSECURE)**: start the plaintext server from the sidebar (`src/server_plain.py`, port 5556),
and the same records are sent as readable ASCII numbers. Only for comparing captures in Wireshark.

Notes: `results/server_status.json` is written by `server.py` when a public context arrives and reports
`has_secret_key` (the UI shows it as "Server holds secret key: NO"). If an old `server.py` from before this change is
still running on 5555, stop it first, otherwise that status line cannot be verified. On Windows, `SO_REUSEADDR`
lets two servers bind 5555 at once, so check for stray `python server.py` processes if results look odd.
`python src\test_ui_client.py` is a headless smoke test (starts and stops its own servers).

## Demo script (about 5 minutes, with Wireshark)
1. Before starting: open Wireshark, capture on "Adapter for loopback traffic capture", filter `tcp.port == 5555 || tcp.port == 5556`.
2. Open the app and explain the idea in 30 seconds: the client encrypts, the server computes on ciphertext, only the client decrypts.
3. Sidebar: click **Start server** (status turns green). Set 10 records, filter "Random", click **Encrypt & Classify**
   (first run shows "Uploading public keys (35 MB, one time)").
4. Point at the tiles: attacks detected, accuracy, round-trip time, bytes sent. Point at the table: red "ATTACK" / green "NORMAL" rows,
   true attack names (neptune, smurf, ...), ✔/✘ column.
5. Scroll to **What the server sees vs what the client sees**: left = readable values, right = hex gibberish,
   326 KB vs 976 B, and "Server holds secret key: NO".
6. Wireshark: right-click a large packet, Follow TCP Stream on port 5555: only scrambled bytes, no feature values.
7. Switch on **Plaintext mode**, start the plaintext server, click the (warning-labelled) button, then Follow TCP Stream on port 5556:
   the feature values are readable. This is the contrast to make.
8. Open **Plain vs Encrypted**: same accuracy and 100% agreement, but about 45 ms vs microseconds and about 343x bigger messages. Say that is the privacy price.
9. Try filter "A specific attack type" (e.g. neptune or smurf) and "Only normal" to show it works per class. Mention honest limits: simple linear model (~75% accuracy), model weights are not hidden from the server.
