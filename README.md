# Probing char-gpt
Linear probing on the residual stream of [char-gpt](https://github.com/Algreion/char-gpt), a 1.07M parameter character-level transformer trained on Tiny Shakespeare.

The aim was to see if the model keeps track of characteristics about the text which can't be read off the last few characters. Specifically:
- **line position**: how many characters into the current line
- **word position**: how many characters into the current word
- **speaker line**: whether the current line is a speaker name (eg. `ROMEO:`)

Probes were only scored on character whose label the last k characters don't settle. They were compared against an untrained model copy and a lookup table on the last k characters.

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
- line_pos: character since the last newline
- word_pos: characters since the last space or newline
- speaker: character is in a speaker-name line (a line that follows a blank line or starts the text, and ends with ':')

## Results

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