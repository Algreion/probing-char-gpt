# Probing char-gpt
Linear probing on the residual stream of [char-gpt](https://github.com/Algreion/char-gpt), a 1.07M parameter character-level transformer trained on Tiny Shakespeare.

The aim was to see if the model keeps track of characteristics about the text which can't be read off the last few characters. Specifically:
- **line position**: how many characters into the current line
- **word position**: how many characters into the current word
- **speaker line**: whether the current line is a speaker name (eg. `ROMEO:`)

Probes were only scored on characters whose label the last k characters don't settle. They were compared against an untrained model copy and a lookup table on the last k characters.

## Summary
- Line position is decodable, and appears in later layers. The probe beats every control at every k and in all dev chunks. Most of the gain occurs at layer 5, where MAE falls from 6.78 to 4.72 characters, while the untrained model stays at about 6.5. The model's representation is coarse (R^2 0.45 to 0.56).
- The model's line breaks follow the text. At word ends, the model's probability of a newline (rather than a space) follows the real line-length curve up to about 47 characters. A 16-character lookup plateaus instead. Where the line began more than 16 characters back, the model's cross-entropy is 0.160, against 0.445 for a constant and 0.468 for the lookup.
- Word position is mostly a negative result. The probe only beats the lookup for k<4, otherwise a lookup on the word's last k characters wins in every chunk but one.
- Speaker lines work as a sanity check. AUROC is 1.000 at every k, but the label is given away by the preceding blank line, and even the untrained model reaches 0.78 to 0.90.

The probing results show what is linearly decodable from the model:

<img src="probe/probe_scores.png" alt="Probe scores" width="500"/>
<img src="probe/line_breaks.png" alt="Line breaks" width="500"/>

## Setup

### Model & data
The model is the char-gpt demo model (6 blocks, 120 dimensions, 6 heads, 64-char context, 62-character vocabulary). It was trained on a lightly cleaned Tiny Shakespeare, of which the last 10% of text was used as a dev set in both training and probing.

The residual stream is recorded after embedding (layer 0) and after each block (layers 1-6), before the final LayerNorm.

While the model runs on overlapping 64-character windows, only positions 32-63 are kept to give it enough context, and each character is probed only once. On these positions the dev loss of the model is 1.471 nats/char (4.336 for untrained). This is lower than the 1.52 of char-gpt, which averages all positions including early ones.

### Labels
- line_pos: characters since the last newline
- word_pos: characters since the last space or newline
- speaker: character is in a speaker-name line (a line that follows a blank line or starts the text, and ends with ':')

### Scored characters (k)
For each k, only characters that are not settled by the last k characters are scored:
- Positions: the last k characters contain no line/word boundary, and the line/word start is still inside the model's window (to allow the model to recover the label from its input).
- Speaker: the last k characters appear at least 5 times in the training text with both labels (with the rarer label at least 5% of the time).

As each k selects a different subset of characters, scores are to be compared within rows (model vs controls).

### Probes
Every layer has a probe, using standardized features and either logistic regression (speaker, with balanced class weights) or ridge regression (positions). Probes are trained on the 300,000 characters before the dev split, which are part of the training set, and evaluated on the dev set.

The metrics are:
- AUROC (speaker), higher is better
- Mean absolute error in characters (positions), lower is better
- R^2 (positions)

### Controls
- Chance/mean: AUROC 0.5, always predicts the mean training label
- Lookup on last k characters: Average label of the same k-char context in the training text. It requires at least 5 occurrences to avoid noise, else backing off to shorter contexts and then the global mean. It is fit on all the 1M characters of training set (more than the probes).
- Random init: The untrained model (seed 42) with the same probes. This is to test what the input and architecture give away with no training.

We also record the model's score minus the best control (`improvement`), and for robustness split the dev set in 10 continuous chunks, counting in how many the model beats the best control (`chunks`).

## Line breaks
After every word end (non-whitespace character followed by space or newline) in the dev set, if the line start is inside the window, three things are compared:
- real: whether the text breaks the line
- model: P(newline) / (P(newline) + P(space)) from the model's next-char distribution
- lookup: newline rate after the same last 16 characters at word ends in the training set

They are binned by line position in 4-character bins, dropping bins with fewer than 20 word ends. The report also tests and includes the same curve with speaker-name lines left out (`real w/o spk`, `model w/o spk`) to account for the bump for line positions 4-11 in the plot. Only word ends outside the lookup's 16-character view are counted for cross-entropy.

## Results

The full tables and scores by layer are available in [probe/probe_report.txt](probe/probe_report.txt).

### Line position (MAE in chars, lower is better)

| k | n | chance | lookup | random init | model | improvement | chunks | R2 |
|-|-|-|-|-|-|-|-|-|
| 1 | 102,165 | 10.62 | 9.62 | 9.12 | **6.68** | +2.44 | 10/10 | 0.56 |
| 4 | 91,561 | 9.91 | 8.91 | 8.88 | **6.71** | +2.18 | 10/10 | 0.50 |
| 8 | 77,498 | 8.86 | 8.66 | 8.23 | **6.30** | +1.93 | 10/10 | 0.45 |
| 16 | 55,556 | 6.92 | 7.08 | 6.55 | **4.72** | +1.83 | 10/10 | 0.49 |
| 24 | 36,639 | 5.18 | 5.28 | 4.84 | **3.41** | +1.43 | 10/10 | 0.52 |

At k=16, layers 0-4 are no better than the untrained model (6.6-6.8). The error drops to 4.72 at layer 5, suggesting the model may only compute line position in its last blocks.

### Word position (MAE in chars)

| k | n | lookup | random init | model | improvement | chunks |
|-|-|-|-|-|-|-|
| 1 | 90,346 | 1.50 | 1.47 | **0.60** | +0.87 | 10/10 |
| 3 | 50,909 | 0.86 | 1.33 | **0.73** | +0.13 | 10/10 |
| 4 | 34,685 | **0.66** | 1.27 | 0.82 | −0.16 | 0/10 |
| 8 | 5,184 | **0.60** | 0.81 | 0.81 | −0.21 | 1/10 |

Once 4 or more letters of a word are visible, a lookup on them beats a linear probe on the model's states. It is still possible the model encodes word position information nonlinearly, or the lookup may just be a stronger baseline with more training data. Decodability also peaks at layer 3 (0.60) and declines to 0.81 by layer 6, so it is possible the information is used and then overwritten.

### Speaker lines (AUROC, higher is better)
The model's probe reaches 1.000 for every k. This is not particularly informative, as within a 32+ character window the blank line before a speaker name is almost always visible and the untrained model already reaches 0.78 to 0.90. For k>2, there are also few positive examples.

### Line breaks
The model's newline probability closely follows the real text's up to about 47 characters (see plot). The 16-char lookup can't distinguish short from long lines once the start is out of view.

Observations:
- The bump at line positions 4-11 comes from speaker name lines like 'ROMEO:'. Indeed, speaker-name lines account for 19.4% of word ends there but 94.5% of line breaks. If removing speaker lines, the real break rate at 4-11 drops from 0.205 to 0.014 and the bump disappears. The model follows the curve without them as well, meaning it doesn't just recognize speaker names.
- The model under-predicts the break probability at 48-51 characters (0.75 vs 0.95, n=121). This could be due to its coarse representation or too few long lines in training.

As the model can see 32-63 characters against the lookup's 16, it isn't surprising that it performs better. The fact that it correctly reproduces the shape of the real curve however shows the information is indeed present.

## Limitations
- No causal tests. Probes can only show that information is linearly decodable, but not that the model actually uses it. The line-break result is consistent with the model using line position, but doesn't show the layer-5 direction is what drives its predictions. The natural next step is to intervene on the model to check if P(newline) shifts as the probe predicts.
- Linear probing. The word position results may change with nonlinear probes (MLP), but then the probe could be complex enough to learn the task itself and would need stronger controls.
- The best layer is selected and scored on the same dev set, which causes a slight positive bias. The effect, given the size of the dataset, is negligible.
- The model is small, and was only tested on one seed and one dataset.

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
- Karpathy, Johnson and Fei-Fei (2015), [Visualizing and Understanding Recurrent Networks](https://arxiv.org/abs/1506.02078). Found individual LSTM cells in character-level models that track line length, quotes and brackets, comparing them with models with n-gram baselines. Closest earlier version of this question.
- Gurnee et al. (2025), [When Models Manipulate Manifolds: The Geometry of a Counting Task](https://transformer-circuits.pub/2025/linebreaks/index.html). Mechanistic study of how Claude 3.5 Haiku counts characters to decide line breaks, with causal interventions. A large-scale version of the question asked here.
- Hewitt & Liang (2019), [Designing and Interpreting Probes with Control Tasks](https://arxiv.org/abs/1909.03368). Argues that the probe's scores must be compared with what the probe could learn on its own. The controls here are a lookup and an untrained model.