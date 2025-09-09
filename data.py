import numpy as np
import pandas as pd

def generate_heart_failure_data(n_samples=5000, seed=42):
    np.random.seed(seed)
    
    patient_id = [f"HF{i+1:03d}" for i in range(n_samples)]
    age = np.random.normal(loc=68, scale=10, size=n_samples).clip(40, 90).astype(int)
    gender = np.random.choice(["M", "F"], size=n_samples, p=[0.55, 0.45])
    
    days_since_last_lab = np.random.exponential(scale=12, size=n_samples).clip(1, 45).astype(int)
    nt_probnp = np.random.lognormal(mean=6.2, sigma=0.8, size=n_samples).clip(50, 3000)
    troponin_t = np.random.lognormal(mean=-3.5, sigma=0.7, size=n_samples).clip(0.001, 0.200)
    creatinine = np.random.gamma(shape=2, scale=0.7, size=n_samples).clip(0.5, 4.0)
    ldl_chol = np.random.normal(loc=130, scale=35, size=n_samples).clip(60, 250)
    hdl_chol = np.random.normal(loc=45, scale=12, size=n_samples).clip(25, 85)
    hba1c = np.random.gamma(shape=3, scale=2, size=n_samples).clip(4.0, 12.0)
    tsh = np.random.lognormal(mean=0.5, sigma=0.6, size=n_samples).clip(0.1, 10.0)
    
    adherence_base = np.random.beta(a=5, b=2, size=n_samples)
    
    ace_adherence_30d = adherence_base + np.random.normal(0, 0.1, n_samples)
    ace_adherence_30d = ace_adherence_30d.clip(0.3, 1.0)
    
    bb_adherence_30d = adherence_base + np.random.normal(0, 0.1, n_samples)
    bb_adherence_30d = bb_adherence_30d.clip(0.3, 1.0)
    
    diuretic_adherence_30d = adherence_base + np.random.normal(0, 0.12, n_samples)
    diuretic_adherence_30d = diuretic_adherence_30d.clip(0.2, 1.0)
    
    base_fitness = np.random.normal(0.5, 0.2, n_samples).clip(0.1, 1.0)
    steps_avg_30d = (base_fitness * 6000 + np.random.normal(2000, 1000, n_samples)).clip(500, 15000)
    exercise_sessions_30d = np.random.poisson(lam=base_fitness * 12, size=n_samples).clip(0, 25)
    sodium_mg_avg_30d = np.random.normal(loc=2400, scale=600, size=n_samples).clip(1200, 4500)
    sleep_hrs_avg_30d = np.random.normal(loc=7.2, scale=1.2, size=n_samples).clip(4.0, 10.0)
    
    risk_factors = (
        0.0008 * nt_probnp +
        0.003 * (age - 50) +
        -1.5 * ace_adherence_30d +
        -1.2 * bb_adherence_30d +
        -0.8 * diuretic_adherence_30d +
        0.0003 * sodium_mg_avg_30d +
        -0.0003 * steps_avg_30d +
        0.4 * creatinine +
        -2.5
    )
    
    prob_deterioration = 1 / (1 + np.exp(-risk_factors))
    deterioration_90d = (np.random.random(n_samples) < prob_deterioration).astype(int)
    
    df = pd.DataFrame({
        "patient_id": patient_id,
        "age": age,
        "gender": gender,
        "days_since_last_lab": days_since_last_lab,
        "nt_probnp": np.round(nt_probnp, 1),
        "troponin_t": np.round(troponin_t, 3),
        "creatinine": np.round(creatinine, 1),
        "ldl_chol": np.round(ldl_chol, 0).astype(int),
        "hdl_chol": np.round(hdl_chol, 0).astype(int),
        "hba1c": np.round(hba1c, 1),
        "tsh": np.round(tsh, 1),
        "ace_adherence_30d": np.round(ace_adherence_30d, 2),
        "bb_adherence_30d": np.round(bb_adherence_30d, 2),
        "diuretic_adherence_30d": np.round(diuretic_adherence_30d, 2),
        "steps_avg_30d": np.round(steps_avg_30d, 0).astype(int),
        "exercise_sessions_30d": exercise_sessions_30d,
        "sodium_mg_avg_30d": np.round(sodium_mg_avg_30d, 0).astype(int),
        "sleep_hrs_avg_30d": np.round(sleep_hrs_avg_30d, 1),
        "deterioration_90d": deterioration_90d
    })
    
    return df

df = generate_heart_failure_data(n_samples=5000)

print("First 10 rows of synthetic heart failure dataset:")
print(df.head(10))

print(f"\nDataset shape: {df.shape}")
print(f"\nTarget distribution:")
print(df['deterioration_90d'].value_counts())
print(f"Deterioration rate: {df['deterioration_90d'].mean():.1%}")

df.to_csv('heart_failure_synthetic_data.csv', index=False)
print(f"\nDataset saved as 'heart_failure_synthetic_data.csv'")
