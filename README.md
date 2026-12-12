# Probing char-gpt

## Setup
The repo uses char-gpt's code, weights and dataset, which are included with a submodule.
```
git clone --recurse-submodules https://github.com/Algreion/probing-char-gpt
cd probing-char-gpt
pip install torch numpy pandas scipy scikit-learn matplotlib
```

```bash
python probe.py
```
An integer argument will train the probes with that number of characters before the dev split (default 300,000).