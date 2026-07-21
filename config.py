"""
Central configuration for the anomaly detection pipeline.
Keep tunable constants here so nothing is hardcoded inside individual modules.
"""

from datetime import datetime

# --- Data source ---
# Using real PaySim data (Kaggle: ealaxi/paysim1) instead of the synthetic
# generator. Place the downloaded CSV at PAYSIM_CSV_PATH.
PAYSIM_CSV_PATH = "data/raw/paysim.csv"

# --- Synthetic generator settings (kept as a fallback — see data/generator.py) ---
NUM_USERS = 500
NUM_DAYS = 30              # how many days of synthetic history to generate
ANOMALY_RATE = 0.01        # rough target fraction of injected anomalies
START_DATE = datetime(2023, 1, 1)

# --- Rolling window sizes (in minutes) ---
SHORT_WINDOW_MIN = 5
MEDIUM_WINDOW_MIN = 15
LONG_WINDOW_MIN = 60

# --- Rules baseline thresholds ---
Z_SCORE_THRESHOLD = 3.0         # flag if |z| exceeds this many std devs
VELOCITY_MULTIPLIER = 4.0       # flag if a user's recent rate exceeds their typical rate by this factor
SYSTEM_SPIKE_MULTIPLIER = 3.0   # flag if system-wide recent rate exceeds expected rate by this factor
FAILURE_RATIO_THRESHOLD = 0.5   # flag if a user's recent failure rate exceeds this (0.0-1.0)
MIN_TXNS_FOR_FAILURE_CHECK = 3  # don't flag failure ratio off just 1-2 transactions
EWMA_ALPHA = 0.3                # smoothing factor for exponentially weighted moving average

# --- ML model settings ---
# Set close to the actual injected anomaly rate (~3.6% in the synthetic
# generator) rather than an arbitrary guess — contamination tells these
# models roughly what fraction of the data to expect as anomalous, and a
# mismatch (was 0.01 vs actual ~0.036) skews the decision boundary.
ISOLATION_FOREST_CONTAMINATION = 0.04
LOF_CONTAMINATION = 0.04
LOF_N_NEIGHBORS = 300
RANDOM_SEED = 42

# --- Alerting ---
ALERT_COOLDOWN_SECONDS = 300    # don't re-fire the same alert type for a user within this window

# --- Simulated real-time polling (for backtest replay) ---
POLL_INTERVAL_SECONDS = 20