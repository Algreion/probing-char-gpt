"""WIP."""
import re, time
from pathlib import Path
import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from transformer import GPT, DEVICE, DATASET, MODEL, VOCAB, SEED

cur = Path(__file__).resolve().parent
