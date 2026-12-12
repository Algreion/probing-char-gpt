# Probing char-gpt
Linear probing on the residual stream of [char-gpt](https://github.com/Algreion/char-gpt), a 1.07M parameter character-level transformer trained on Tiny Shakespeare.

The aim was to see if the model keeps track of characteristics about the text which can't be read off the last few characters. Specifically:
- **line position**: how many characters into the current line
- **word position**: how many characters into the current word
- **speaker line**: whether the current line is a speaker name (eg. `ROMEO:`)

Probes were only scored on character whose label the last k characters don't settle. They were compared against an untrained model copy and a lookup table on the last k characters.

## Summary

## Setup

## Results

## Limitations

## Requirements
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

## Related work