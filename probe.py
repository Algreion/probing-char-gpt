import time,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline,Pipeline
from sklearn.preprocessing import StandardScaler

cur = Path(__file__).resolve().parent
sys.path.insert(0,str(cur/'char-gpt'))
from transformer import GPT, DEVICE, DATASET, MODEL, VOCAB, SEED

# silencing warning
import warnings
from scipy.linalg import LinAlgWarning
warnings.filterwarnings('ignore',category=LinAlgWarning)

WINDOW = 32
MIN_COUNT = 5
MIN_SPEAKER = 0.05
MIN_POSITIVES = 30
CHUNKS = 10
LOOKUP_VIEW = 16
BIN_WIDTH, LAST_BIN_START,MIN_BIN_COUNT = 4, 72, 20
BUMP_START, BUMP_END = 4, 12 # short lines in line_breaks
FEATURES = {'speaker': ('clf', [1,2,3,4], 2), # classification/regression, [k's], per-layer k reported
          'word_pos': ('reg', [1,2,3,4,6,8], 1),
          'line_pos': ('reg', [1,2,4,8,12,16,24], 16)}

PROBE_DIR = cur / 'probe'
PROBE_DIR.mkdir(exist_ok=True)
PROBE_REPORT = PROBE_DIR / 'probe_report.txt'
PROBE_RESULTS = PROBE_DIR / 'probe_scores.png'
LINE_BREAKS = PROBE_DIR / 'line_breaks.png'

# plot colors
BLUE,ORANGE,GRAY,LIGHT = "#1c7be9", "#f17435", "#666666", "#b1b1b1"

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
     speaker = np.zeros(n_chars, dtype=bool) # Speaker = \n\n[a-zA-Z]:\n (or opens text)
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
     return pd.Series([text[p-length+1:p+1] for p in pos.tolist()])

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
     model = LogisticRegression(class_weight='balanced',max_iter=1000) if task=='clf' else Ridge()
     return make_pipeline(StandardScaler(),model).fit(X,y)

def predict(task: str, probe: Pipeline,X: np.ndarray) -> np.ndarray:
     return probe.predict_proba(X)[:,1] if task == 'clf' else probe.predict(X)

def score(task: str, y: np.ndarray, pred: np.ndarray) -> float:
     """AUROC or MAE in chars"""
     if task=='reg': return float(mean_absolute_error(y,pred))
     else: return float(roc_auc_score(y, pred) if 0<y.sum()<len(y) else np.nan)

def improvement(task: str, model: float, controls: list[float]) -> float:
     """Model's score - best control (>0 model better)"""
     return model-max(controls) if task=='clf' else min(controls)-model

def improvement_chunk(task: str, y: np.ndarray, preds: list[np.ndarray], chunk: np.ndarray) -> np.ndarray:
     res = []
     for c in np.unique(chunk):
          in_chunk = chunk == c
          scores = [score(task, y[in_chunk], pred[in_chunk]) for pred in preds]
          res.append(improvement(task, scores[0], scores[1:]))
     return np.array(res)

def score_row(task: str, y: np.ndarray, trained_preds: list, random_preds: list, lookup_pred: np.ndarray, chance: float, chunk: np.ndarray) -> tuple:
     """Report row on masked subset"""
     by_layer = pd.DataFrame({'model': [score(task,y,pred) for pred in trained_preds],
                              'random': [score(task, y, pred) for pred in random_preds]}).rename_axis('layer')
     best_layer = by_layer.idxmax() if task == 'clf' else by_layer.idxmin()
     preds = [trained_preds[best_layer['model']], random_preds[best_layer['random']],
          lookup_pred, np.full(len(y),chance)]
     model,random,lookup_score,chance_score = [score(task,y,pred) for pred in preds]
     by_chunk = improvement_chunk(task,y,preds,chunk)
     by_chunk = by_chunk[~np.isnan(by_chunk)]

     row = {'n': len(y)}
     if task == 'clf':
          row['n pos'] = int(y.sum())
     row |= {'chance':chance_score,'lookup':lookup_score,'random':random,'random L':best_layer['random'],
          'model': model, 'model L': best_layer['model'],'improvement':improvement(task, model, [random, lookup_score, chance_score]),
          'chunks': f'{(by_chunk>0).sum()}/{len(by_chunk)}','min chunk':by_chunk.min()}
     if task == 'reg':
          row['R2'] = r2_score(y, preds[0])
     else:
          row['reliable'] = y.sum() >= MIN_POSITIVES
     return row,by_layer

def bce(y: np.ndarray, p: np.ndarray) -> float:
     p = np.clip(p,1e-6,1-1e-6)
     return float(-np.mean(y*np.log(p) + (1-y)*np.log(1-p))) # from basic formula

# Report
COLUMN_FORMATS = {'n': '{:,}'.format, 'improvement': '{:+.3f}'.format, 'min chunk': '{:+.3f}'.format, 'R2': '{:.2f}'.format}

def to_text(table: pd.DataFrame) -> str:
     """Aligned text from table"""
     formats = {col: f for col, f in COLUMN_FORMATS.items() if col in table.columns}
     return table.reset_index().to_string(index=False,formatters=formats,float_format='{:.3f}'.format)

def line_bin_label(start: int) -> str:
     return f'{start}-{start + BIN_WIDTH - 1}' if start < LAST_BIN_START else f'{start}+'

# Plots
def fancy(ax: plt.Axes) -> None:
     ax.grid(alpha=0.3)
     ax.spines[['top', 'right']].set_visible(False)

def plot_probe_results(tables: dict, file: str | Path) -> None:
     fig, axes = plt.subplots(1, len(FEATURES), figsize=(15, 4.3))
     for ax, (feature, (task, _, _)) in zip(axes, FEATURES.items()):
          table = tables[feature]
          for column, label, style in [('model', 'model (best layer)', dict(color=BLUE, marker='o', lw=2)),
                                   ('random', 'random init (best layer)', dict(color=ORANGE, marker='s', lw=2)),
                                   ('lookup', 'lookup on last k chars', dict(color=GRAY, ls='--', lw=1.5)),
                                   ('chance', 'chance / mean', dict(color=LIGHT, ls=':', lw=1.5))]:
               ax.plot(table.index, table[column], label=label, **style)
          ax.set(title=feature, xticks=table.index, xlabel="k: chars that don't settle the label",
               ylabel='AUROC' if task == 'clf' else 'MAE (in chars)')
          fancy(ax)
     axes[-1].legend(frameon=False, loc='upper right')
     fig.suptitle("Probe scores (dev set)")
     fig.tight_layout()
     fig.savefig(file, dpi=150)
     plt.close(fig)


def plot_newlines(df: pd.DataFrame, file: str | Path) -> None:
     fig, ax = plt.subplots(figsize=(8, 4.5))
     ax.plot(df.index+BIN_WIDTH/2, df['real'], color='#191919', marker='o', lw=2, label='real text')
     ax.plot(df.index+BIN_WIDTH/2, df['model'], color=BLUE, marker='o', lw=2, label='trained model')
     ax.plot(df.index+BIN_WIDTH/2, df['lookup'], color=GRAY, ls='--', lw=1.5, label=f'lookup, last {LOOKUP_VIEW} chars')
     ax.set(xlabel='position in line at the end of a word (chars)', ylabel='P(newline rather than space)',
          title='Does the model break lines where the text does? (dev set)')
     fancy(ax)
     ax.legend(frameon=False)
     fig.tight_layout()
     fig.savefig(file, dpi=150)
     plt.close(fig)

# Main
def main(probe_chars: int = 300000) -> None:
     start = time.time()
     def log(text: str) -> None:
          print(f"[{round(time.time()-start)}s] {text}", flush=True)

     model = GPT(VOCAB, MODEL).to(DEVICE)
     torch.manual_seed(SEED)
     random_init = GPT(VOCAB).to(DEVICE) # untrained
     text = DATASET.read_text(encoding='utf-8')
     n_chars, context = len(text), model.context
     dev_start = int(n_chars * 0.9) # Data.splitdata
     ids = np.array(model.encode(text), dtype=np.int64)
     labels = label(text)

     # Probe training
     train_starts, train_pos, train_in_window = make_windows(max(WINDOW, dev_start-probe_chars), dev_start, context)
     dev_starts, dev_pos, dev_in_window = make_windows(dev_start, n_chars - 1, context)
     lm_train_pos = np.arange(context, dev_start)
     splits = {'lm_train': (lm_train_pos, np.full(len(lm_train_pos), context-1)),
               'train': (train_pos, train_in_window), 'dev': (dev_pos,dev_in_window)}

     log("ambiguous masks and lookups")
     mask, lookup_preds = {}, {}
     for feature, (_, ks, _) in FEATURES.items():
          for k in ks:
               mask[feature, k] = k_ambiguous_masks(feature, k, text, labels, splits)
               fit_pos = lm_train_pos[mask[feature, k]['lm_train']]
               lookup_preds[feature,k] = lookup(text, k, fit_pos, labels[feature][fit_pos], dev_pos[mask[feature,k]['dev']])
     
     probe_preds,dev_loss = {},{} # dev preds (one array per layer)
     for name, gpt in (('model',model), ('random init',random_init)):
          log(f"{name} | states")
          train_states, _ = run_model(gpt, torch.from_numpy(ids), train_starts)
          dev_states,dev_probs = run_model(gpt, torch.from_numpy(ids), dev_starts)
          dev_loss[name] = -np.log(dev_probs[np.arange(len(dev_pos)), ids[dev_pos+1]]+1e-12).mean()
          if name == 'model': model_dev_probs = dev_probs
          log(f"{name} | probes")
          for feature, (task, ks, _) in FEATURES.items():
               for k in ks:
                    train_mask, dev_mask = mask[feature, k]['train'], mask[feature, k]['dev']
                    y_train = labels[feature][train_pos[train_mask]]
                    probe_preds[name, feature, k] = [predict(
                         task, fit_probe(task, train_layer[train_mask].astype(np.float32), y_train), dev_layer[dev_mask].astype(np.float32))
                    for train_layer, dev_layer in zip(train_states,dev_states)]
          del train_states, dev_states # memory

     log('scores')
     tables, layer_tables = {},{}
     for feature, (task, ks, table_k) in FEATURES.items():
          rows = []
          for k in ks:
               dev_mask_pos = dev_pos[mask[feature,k]['dev']]
               y = labels[feature][dev_mask_pos]
               chance = 0.5 if task=='clf' else labels[feature][train_pos[mask[feature,k]['train']]].mean()
               chunk = (dev_mask_pos-dev_start)*CHUNKS//(n_chars-dev_start)
               row, by_layer = score_row(task,y,probe_preds['model',feature,k],probe_preds['random init',feature,k],
                                        lookup_preds[feature,k],chance,chunk)
               rows.append(row | dict(k=k))
               if k == table_k: layer_tables[feature] = by_layer
          tables[feature] = pd.DataFrame(rows).set_index('k')

     log('line breaks')
     is_ws, line_pos = labels['is_whitespace'],labels['line_pos']
     newline_id,space_id = model.encode('\n')[0],model.encode(' ')[0]
     # word ends in dev with line start inside model's window
     at_word_end = ~is_ws[dev_pos] & is_ws[dev_pos + 1] & (line_pos[dev_pos] < dev_in_window)
     word_ends = dev_pos[at_word_end]
     probs = model_dev_probs[at_word_end]
     lm_word_ends = lm_train_pos[~is_ws[lm_train_pos] & is_ws[lm_train_pos+1]]
     lm_is_break = (ids[lm_word_ends + 1] == newline_id).astype(float)
     word_end_preds = pd.DataFrame({'real': (ids[word_ends + 1] == newline_id).astype(float),
                                   'model': probs[:, newline_id] / (probs[:, newline_id] + probs[:, space_id]),
                                   'lookup': lookup(text, LOOKUP_VIEW, lm_word_ends, lm_is_break, word_ends)})
     far = word_end_preds[line_pos[word_ends] >= LOOKUP_VIEW-1]
     far_loss = {'constant': bce(far['real'], np.full(len(far), lm_is_break.mean())),
               f'{LOOKUP_VIEW}-char lookup': bce(far['real'], far['lookup']), 'model': bce(far['real'], far['model'])}
     bin_start = np.minimum((line_pos[word_ends] // BIN_WIDTH)*BIN_WIDTH, LAST_BIN_START)
     breaks = word_end_preds.groupby(bin_start).agg(n=('real', 'size'), real=('real', 'mean'),
                                                  model=('model','mean'),lookup=('lookup','mean'))
     breaks = breaks[breaks['n']>=MIN_BIN_COUNT] # avoids noise
     # same result without speaker-name lines (eg. 'ROMEO:\n')
     spk = labels['speaker'][word_ends]
     breaks = breaks.join(word_end_preds[~spk].groupby(bin_start[~spk]).agg(**{'real w/o spk': ('real', 'mean'),'model w/o spk': ('model', 'mean')}))
     is_break = word_end_preds['real'].to_numpy()==1
     in_bump = (line_pos[word_ends] >= BUMP_START) & (line_pos[word_ends] < BUMP_END)
     bump = dict(word_ends=in_bump.sum(), breaks=(in_bump & is_break).sum(),
               spk_word_ends=spk[in_bump].mean(), spk_breaks=spk[in_bump & is_break].mean(),
               real=is_break[in_bump].mean(), model=word_end_preds['model'][in_bump].mean(),
               real_no_spk=is_break[in_bump & ~spk].mean(), model_no_spk=word_end_preds['model'][in_bump & ~spk].mean())

     log('report')
     report = ["CHAR-GPT PROBE REPORT",'',f"next-char dev loss: {dev_loss['model']:.3f}",
               f"random init: {dev_loss['random init']:.3f}",'']
     for feature, (task, _, table_k) in FEATURES.items():
          score_txt = 'AUROC' if task=='clf' else 'MAE'
          report += [f"{feature} ({score_txt})\n{to_text(tables[feature])}",
                    f"{feature}: probe score by layer at k={table_k}\n{to_text(layer_tables[feature])}",'']
     report += ['',f"line breaks: word ends with line start >= {LOOKUP_VIEW} (n={len(far):,})",
               ' | '.join(f'{name} {loss:.3f}' for name, loss in far_loss.items()),'',
               to_text(breaks.rename(index=line_bin_label).rename_axis('line pos')),'',
               f"short lines (line pos {BUMP_START}-{BUMP_END-1}): {bump['breaks']:,} breaks in {bump['word_ends']:,} word ends; "
               f"speaker names are {bump['spk_word_ends']:.1%} of word ends and {bump['spk_breaks']:.1%} of breaks",
               f"break rate: real {bump['real']:.3f}, model {bump['model']:.3f} | "
               f"without speaker lines: real {bump['real_no_spk']:.3f}, model {bump['model_no_spk']:.3f}",'',
               f"runtime: {round(time.time()-start)}s"]

     report = '\n'.join(report)
     (PROBE_REPORT).write_text(report, encoding='utf-8')
     plot_probe_results(tables, PROBE_RESULTS)
     plot_newlines(breaks, LINE_BREAKS)
     print(report)

if __name__ == '__main__':
     probe_chars = 300000
     if len(sys.argv)>1:
          try: probe_chars=int(sys.argv[1])
          except ValueError: sys.exit('Probe chars must be an int')
     main(probe_chars)