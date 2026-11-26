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
