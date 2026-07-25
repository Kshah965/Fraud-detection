"""
Synthetic transaction data generator.

Simulates NUM_DAYS of transaction activity across NUM_USERS synthetic users,
with realistic daily/weekly seasonality, then injects three categories of
labeled anomalies for evaluation purposes only.

Fields per transaction:
    transaction_id, user_id, timestamp, amount, transaction_type,
    status, endpoint, latency_ms, is_anomaly

is_anomaly is ground truth - don't use it as a model input feature.
"""

import pandas as pd
import numpy as np
import uuid
from datetime import timedelta

from config import NUM_USERS, NUM_DAYS, ANOMALY_RATE, RANDOM_SEED, START_DATE


def generate_user_profiles(num_users: int = NUM_USERS) -> pd.DataFrame:
    """Create a baseline profile per synthetic user."""
    np.random.seed(RANDOM_SEED)

    profiles = pd.DataFrame({
        'user_id': [f"U_{i:04d}" for i in range(num_users)],
        'mean_amount': np.random.lognormal(mean=3.0, sigma=1.0, size=num_users),
        'std_amount': np.random.uniform(5, 50, size=num_users),
        'tx_per_day': np.random.poisson(lam=2.5, size=num_users),
        'active_hour_start': np.random.randint(6, 11, size=num_users), 
        'active_hour_end': np.random.randint(18, 24, size=num_users)
    })

    profiles['mean_amount'] = profiles['mean_amount'].clip(lower=5.0) #min amount per person 
    profiles['tx_per_day'] = profiles['tx_per_day'].clip(lower=1) #min transactions per day

    return profiles


def generate_normal_transactions(user_profiles: pd.DataFrame, num_days: int = NUM_DAYS) -> pd.DataFrame:
    """Generate background 'normal' transactions over num_days."""
    records = []
    endpoints = ['/api/v1/checkout', '/api/v1/transfer', '/api/v1/subscription']
    tx_types = ['purchase', 'p2p_transfer', 'recurring']

    for day in range(num_days):
        current_date = START_DATE + timedelta(days=day)
        is_weekend = current_date.weekday() >= 5

        for _, user in user_profiles.iterrows():
            daily_tx_count = user['tx_per_day']
            if is_weekend: #reduce weekend activity by 30-70%
                daily_tx_count = max(0, int(daily_tx_count * np.random.uniform(0.3, 0.8)))

            if daily_tx_count == 0:
                continue

            hours = np.random.randint(user['active_hour_start'], user['active_hour_end'], size=daily_tx_count)
            minutes = np.random.randint(0, 60, size=daily_tx_count)
            seconds = np.random.randint(0, 60, size=daily_tx_count)

            amounts = np.random.normal(loc=user['mean_amount'], scale=user['std_amount'], size=daily_tx_count)
            amounts = np.clip(amounts, a_min=1.0, a_max=None)

            for i in range(daily_tx_count):
                records.append({
                    'transaction_id': str(uuid.uuid4()),
                    'user_id': user['user_id'],
                    'timestamp': current_date.replace(hour=hours[i], minute=minutes[i], second=seconds[i]),
                    'amount': round(amounts[i], 2),
                    'transaction_type': np.random.choice(tx_types, p=[0.7, 0.2, 0.1]),
                    'status': np.random.choice(['success', 'failed'], p=[0.98, 0.02]),
                    'endpoint': np.random.choice(endpoints),
                    'latency_ms': int(np.random.lognormal(mean=4.0, sigma=0.5)),
                    'is_anomaly': 0
                })

    return pd.DataFrame(records)


def inject_amount_spikes(df: pd.DataFrame, rate: float = ANOMALY_RATE) -> pd.DataFrame:
    """Inject transactions with abnormally high amounts."""
    spike_idx = df.sample(frac=rate, random_state=RANDOM_SEED).index
    multipliers = np.random.uniform(10, 50, size=len(spike_idx))
    
    # avoids version-dependent behavior when applied to a Series.
    df.loc[spike_idx, 'amount'] = (df.loc[spike_idx, 'amount'] * multipliers).round(2)
    df.loc[spike_idx, 'is_anomaly'] = 1
    return df


def inject_velocity_bursts(df: pd.DataFrame, num_bursts: int = 15) -> pd.DataFrame:
    """Inject bursts of rapid-fire transactions from one user."""
    burst_records = []
    users = df['user_id'].unique()

    for _ in range(num_bursts):
        target_user = np.random.choice(users)
        target_time = START_DATE + timedelta(
            days=np.random.randint(0, NUM_DAYS),
            hours=np.random.randint(0, 24)
        )

        burst_size = np.random.randint(10, 30)
        current_time = target_time

        for _ in range(burst_size):
            burst_records.append({
                'transaction_id': str(uuid.uuid4()),
                'user_id': target_user,
                'timestamp': current_time,
                'amount': round(np.random.uniform(1.0, 5.0), 2),
                'transaction_type': 'purchase',
                'status': np.random.choice(['success', 'failed'], p=[0.2, 0.8]),
                'endpoint': '/api/v1/checkout',
                'latency_ms': int(np.random.lognormal(mean=3.0, sigma=0.2)),
                'is_anomaly': 1
            })
            current_time += timedelta(seconds=np.random.randint(1, 4))

    return pd.concat([df, pd.DataFrame(burst_records)], ignore_index=True)


def inject_system_spikes(df: pd.DataFrame) -> pd.DataFrame:
    """Inject a sudden surge in overall volume/failure rate."""
    spike_records = []
    users = df['user_id'].unique()
    outage_start = START_DATE + timedelta(days=NUM_DAYS // 2, hours=14)

    for _ in range(500):
        target_user = np.random.choice(users)
        offset_seconds = np.random.randint(0, 600)

        spike_records.append({
            'transaction_id': str(uuid.uuid4()),
            'user_id': target_user,
            'timestamp': outage_start + timedelta(seconds=offset_seconds),
            'amount': round(np.random.uniform(10.0, 100.0), 2),
            'transaction_type': np.random.choice(['purchase', 'p2p_transfer']),
            'status': 'failed',
            'endpoint': '/api/v1/checkout',
            'latency_ms': int(np.random.uniform(5000, 15000)),
            'is_anomaly': 1
        })

    return pd.concat([df, pd.DataFrame(spike_records)], ignore_index=True)


def generate_dataset(save_path: str = "data/dummy_transactions.csv") -> pd.DataFrame:
    """Full pipeline execution."""
    print("Generating user profiles...")
    profiles = generate_user_profiles()

    print("Generating normal traffic...")
    df = generate_normal_transactions(profiles)

    print("Injecting amount spikes...")
    df = inject_amount_spikes(df)

    print("Injecting velocity bursts...")
    df = inject_velocity_bursts(df)

    print("Injecting system spikes...")
    df = inject_system_spikes(df)

    print("Sorting and saving...")
    df = df.sort_values('timestamp').reset_index(drop=True)
    df.to_csv(save_path, index=False)

    print(f"\nDone! Generated {len(df)} transactions. Saved to {save_path}.")
    print(df['is_anomaly'].value_counts(normalize=True).rename({0: 'Normal (0)', 1: 'Anomaly (1)'}))

    return df


if __name__ == "__main__":
    generate_dataset()
