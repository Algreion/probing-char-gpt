"""WIP."""
import time
from pathlib import Path
import numpy as np
import pandas as pd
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
FEATURES = {'speaker': ('clf', [1,2,3,4], 2),
            'word_pos': ('reg', [1,2,3,4,6,8], 1),
            'line_pos': ('reg', [1,2,4,8,12,16,24], 16)}

def label(text: str) -> dict:
     """Per-char labels (line_pos, word_pos, speaker, newline, whitespace)."""
     n_chars = len(text)
     line_pos = np.zeros(n_chars, dtype=int)
     word_pos = np.zeros(n_chars, dtype=int)
     chars_in_line = chars_in_word = 0
     for i, c in enumerate(text):
          line_pos[i], word_pos[i] = chars_in_line, chars_in_word
          chars_in_line = 0 if c == '\n' else chars_in_line+1
          chars_in_word = 0 if c in ' \n' else chars_in_word+1
     speaker = np.zeros(n_chars, dtype=int) # Speaker = \n\n[a-zA-Z]:\n (or opens text)
     lines, start = text.splitlines(), 0
     for i, line in enumerate(lines):
          prev_blank = (i == 0) or (lines[i-1] == '')
          if prev_blank and len(line)>1 and line.endswith(':') and i < len(lines)-1:
               speaker[start:start+len(line)] = True
          start += len(line)+1

     chars = np.array(list(text))
     newline = chars == '\n'
     return dict(line_pos=line_pos, word_pos=word_pos, speaker=speaker,
                 is_newline=newline, is_whitespace=newline | (chars == ' '))

def make_windows(start: int, end: int, context: int) -> tuple[np.ndarray]:
     """Overlapping windows tiling [a,b).
     Returns window starts, char positions and pos in window."""
     kept = context - WINDOW
     window_starts = np.arange(start - WINDOW, end - context + 1, kept)
     pos_in_window = np.tile(np.arange(WINDOW, context), len(window_starts))
     char_pos = np.repeat(window_starts, kept) + pos_in_window
     return window_starts, char_pos, pos_in_window

def contexts(text: str, pos: np.ndarray, length: int) -> pd.Series:
     """Length chars ending at each pos."""
     return pd.Series([text[p-length+1:p+1]] for p in pos.tolist())

def lookup(text: str, k: int, fit_pos: np.ndarray, fit_labels: np.ndarray, pos: np.ndarray) -> np.ndarray:
     """Predictor with avg label of k-char context in fitting text, only if >= MIN_COUNT"""
     preds = pd.Series(np.nan, index=range(len(pos)))
     for l in range(k, 0, -1):
          stats = pd.Series(fit_labels, dtype=float).groupby(contexts(text, fit_pos, l)).agg(['mean','count'])
          means = stats['mean'][stats['count'] >= MIN_COUNT]
          preds = preds.fillna(contexts(text, pos, l).map(means))
     return preds.fillna(fit_labels.mean()).to_numpy()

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