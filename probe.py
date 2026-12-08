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

from transformer import GPT, DEVICE, DATASET, MODEL, VOCAB, SEED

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

def k_ambiguous_masks(feature: str, k: int, text: str, labels: dict, splits: dict) -> dict:
     """Mask of chars whose label isn't settled by the last k chars (per-split)."""
     if feature == 'speaker': # Seen with both labels in training text, rarer >= MIN_SPEAKER
          lm_pos = splits['lm_train'][0]
          stats = pd.Series(labels['speaker'][lm_pos], dtype=float).groupby(contexts(text, lm_pos,k)).agg(['mean','count'])
          minority = np.minimum(stats['mean'],1-stats['mean'])
          ambiguous = stats.index[(stats['count']>=MIN_COUNT) & (minority >= MIN_SPEAKER)]
          return {name: contexts(text, pos, k).isin(ambiguous).to_numpy() for name, (pos,_) in splits.items()}

     # position: no boundary among last k-chars and line/word start in context window
     position, is_boundary = ((labels['line_pos'], labels['is_newline']) if feature=='line_pos'
                         else (labels['word_pos'], labels['is_whitespace']))
     return {name: ~is_boundary[pos] & (position[pos] >= k-1) & (position[pos] < pos_in_window)
          for name, (pos, pos_in_window) in splits.items()}

# Pytorch
@torch.no_grad()
def run_model(model: GPT, ids: torch.Tensor, window_starts: np.ndarray, batch: int = 256) -> tuple:
     """For window positions WINDOW, ..., T-1:
     - Residual stream after embeddings and each block (no LayerNorm), [layers+1, N, C]
     - Model's next-char distribution [N, vocab]"""
     model.eval()
     T = model.context
     kept = T-WINDOW
     n_kept = len(window_starts)*kept
     states = np.empty((len(model.blocks)+1, n_kept, model.token_embedding.embedding_dim), dtype=np.float16)
     probs = np.empty((n_kept, model.lm_head.out_features), dtype=np.float32)
     offsets = torch.arange(T)
     for b in range(0, len(window_starts), batch):
          x = ids[torch.as_tensor(window_starts[b:b+batch])[:,None]+offsets].to(DEVICE)
          h = model.token_embedding(x) + model.position_embedding(offsets.to(DEVICE))
          layers = [h]
          for block in model.blocks:
               h = block(h)
               layers.append(h)
          rows = slice(b*kept, (b + len(x))*kept)
          states[:,rows] = torch.stack(layers)[:,:,WINDOW:].flatten(1, 2).float().cpu().numpy()
          logits = model.lm_head(model.lnf(h[:, WINDOW:])).flatten(0, 1)
          probs[rows] = torch.softmax(logits, dim=-1).cpu().numpy()
     return states, probs

# Probing
def fit_probe(task: str, X: np.ndarray, y: np.ndarray) -> Pipeline:
     pass

def predict():
     pass

def score():
     pass

def advantage():
     pass

def advantage_chunk():
     pass

def bce():
     pass

# Plots

# Main

def main() -> None:
     start = time.time()
     def log(text: str) -> None:
          print(f"{round(time.time()-start)} {text}", flush=True)

     model = GPT(VOCAB, MODEL).to(DEVICE)
     torch.manual_seed(SEED)
     random_init = GPT(VOCAB).to(DEVICE) # untrained
     text = DATASET.read_text(encoding='utf-8')
     n_chars, context = len(text), model.context
     dev_start = int(n_chars * 0.9) # Data.splitdata
     ids = np.array(model.encode(text), dtype=np.int(64))
     labels = label(text)

     # Probe training...


if __name__ == '__main__':
     main()