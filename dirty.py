import pandas as pd
import numpy as np

# 1. Load clean dataset
df = pd.read_csv("Lung Cancer.csv")

# 2. Introduce Null values randomly
for col in ["age", "bmi", "cholesterol_level", "gender", "smoking_status"]:
    idx = np.random.choice(df.index, size=20, replace=False)
    df.loc[idx, col] = np.nan

# 3. Add Duplicate rows (randomly select 50 rows and append them)
dup_rows = df.sample(50, random_state=42)
df = pd.concat([df, dup_rows], ignore_index=True)

# 4. Inconsistent Data
df.loc[10, "age"] = -5          # invalid negative age
df.loc[11, "age"] = 200         # unrealistic age
df.loc[12, "bmi"] = 0           # invalid bmi
df.loc[13, "bmi"] = 200         # unrealistic bmi
df.loc[14, "gender"] = "Unknown"
df.loc[15, "gender"] = "X"      # invalid gender
df.loc[16, "smoking_status"] = "??"
df.loc[17, "smoking_status"] = "123"
df.loc[18, "cancer_stage"] = "Stage V"  # invalid cancer stage
df.loc[19, "country"] = "###"   # noisy country name

# 5. Noisy Data in dates
df.loc[20, "diagnosis_date"] = "2025/99/88"
df.loc[21, "end_treatment_date"] = "abcd"

# 6. Extreme Outliers
df.loc[22, "cholesterol_level"] = 10000
df.loc[23, "cholesterol_level"] = 20000
df.loc[24, "bmi"] = 100
df.loc[25, "bmi"] = 150

# 7. Save new dirty dataset
df.to_csv("Lung Cancer_dirty.csv", index=False)

print("Dirty dataset created with nulls, duplicates, inconsistencies, noisy data, and outliers.")
