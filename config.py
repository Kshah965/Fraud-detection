"""
Central configuration for the anomaly detection pipeline.
Most values are plain constants — they're tuning knobs, not secrets, so
there's no real benefit to moving all of them into environment variables.
A small number of deployment-specific settings (data paths, poll interval)
are read from the environment instead, since those are the ones that
legitimately differ between a local dev run and a real deployment.
"""

import os
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()  # loads variables from a local .env file if present

# --- Data source paths (env-configurable — differ per environment) ---
PAYSIM_CSV_PATH = os.getenv("PAYSIM_CSV_PATH", "data/raw/paysim.csv")
BANK_API_CSV_PATH = os.getenv("BANK_API_CSV_PATH", "data/raw/bank_api_shaped_dummy.csv")

# --- Polling interval for a live deployment (env-configurable) ---
POLL_INTERVAL_SECONDS = int(os.getenv("POLL_INTERVAL_SECONDS", "20"))

# --- Synthetic generator settings ---
NUM_USERS = 500
NUM_DAYS = 30
ANOMALY_RATE = 0.01
START_DATE = datetime(2023, 1, 1)

# --- Rolling window sizes (minutes) ---
SHORT_WINDOW_MIN = 5
MEDIUM_WINDOW_MIN = 15
LONG_WINDOW_MIN = 60

# --- Rules baseline thresholds ---
Z_SCORE_THRESHOLD = 3.0
VELOCITY_MULTIPLIER = 4.0
SYSTEM_SPIKE_MULTIPLIER = 3.0
FAILURE_RATIO_THRESHOLD = 0.5
MIN_TXNS_FOR_FAILURE_CHECK = 3
EWMA_ALPHA = 0.3

# --- ML model settings ---
ISOLATION_FOREST_CONTAMINATION = 0.04
LOF_CONTAMINATION = 0.04
# Tested a range from 20 to 1000. F1 keeps climbing with n_neighbors, but
# above ~300-400 LOF's flags increasingly converge with Isolation Forest's
# (79% overlap at n=1000) — at that point it's a slower, redundant copy of
# IF rather than a genuinely different local/contextual detector. 300 is
# the chosen tradeoff: F1 0.148->0.582, keeping ~39% overlap with IF.
LOF_N_NEIGHBORS = 300
RANDOM_SEED = 42

# --- Alerting ---
ALERT_COOLDOWN_SECONDS = 300