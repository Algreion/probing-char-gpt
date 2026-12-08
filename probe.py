"""WIP."""
import re, time
from pathlib import Path
import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline,Pipeline
from sklearn.preprocessing import StandardScaler
from numpy.lib.stride_tricks import sliding_window_view

# from transformer import GPT, DEVICE, DATASET, MODEL, VOCAB, SEED

cur = Path(__file__).resolve().parent
WINDOW = 32
MIN_COUNT = 5
MIN_SPEAKER = 0.05
BOOTSTRAP = 1000
SPEAKER = re.compile(r'(?:(?<=\n\n)|^)[^\n]+:(?=\n)')
FEATURES = {'speaker': ('clf', [1,2,3,4], 2),
            'word_pos': ('reg', [1,2,3,4,6,8], 1),
            'line_pos': ('reg', [1,2,4,8,12,16,24], 16)}

def label(text: str) -> dict:
    """Labels text (speaker, word pos and line pos)."""
    chars = np.fromiter((ord(c) for c in text), dtype=np.uint32, count=len(text))
    idx = np.arange(len(chars))
    nl = chars == ord('\n')
    ws = (chars == ord(' ')) | nl
    speaker = np.zeros(len(chars), dtype=bool)
    for s in SPEAKER.finditer(text):
        speaker[s.start():s.end()] = True
    def last(mask: np.ndarray, inclusive: bool) -> np.ndarray:
            l = np.maximum.accumulate(np.where(mask, idx, -1)) # running max
            return l if inclusive else np.concatenate(([-1], l[:-1]))
    prev_nl, prev_ws = last(nl, False), last(ws, False)
    return dict(chars=chars, is_ws=ws, speaker=speaker, prev_nl=prev_nl, prev_ws=prev_ws,
                    line_pos=idx-prev_nl-1, word_pos=idx-prev_ws-1,
                    nl_dist=idx - last(nl, True), ws_dist=idx-last(ws, True))

def windows(a: int, b: int, context: int) -> tuple[np.ndarray]:
    """Overlapping windows tiling [a,b).
    Returns window starts, char positions and its window starts."""
    stride = context - WINDOW
    begins = np.arange(a - WINDOW, b - context + 1, stride)
    return begins, (begins[:, None] + np.arange(WINDOW, context)).ravel(), np.repeat(begins, stride)

def keys(ids: np.ndarray, pos: np.ndarray, j: int) -> np.ndarray:
    """j chars ending at each position."""
    w = sliding_window_view(ids, j)[pos-j+1].astype(np.uint32)
    return w.view(f'U{j}').ravel() # view as chars

def lookup():
     pass

def hard_subset():
     pass

# Pytorch
def hidden_states():
     pass

def next_char_probs():
     pass

# Probing
def fit_probe(task: str, X: np.ndarray, y: np.ndarray) -> Pipeline:
     pass

def predict():
     pass

def score():
     pass

def advantage():
     pass

def bce():
     pass

# Plots

# Main

def main():
     pass

if __name__ == '__main__':
     main()