# test.py — Clean visualization: Gaps + ONLY TimesNet imputation (no true values)

import numpy as np
import matplotlib.pyplot as plt  # Only needed if customizing plots beyond ts.plot()

from imputegap.recovery.manager import TimeSeries
from imputegap.tools import utils
from imputegap.recovery.imputation import Imputation

# =============================
# 1. Load dataset
# =============================
ts = TimeSeries()
ts.load_series(utils.search_path("eeg-alcohol"))
ts.normalize(normalizer="z_score")


# =============================
# 2. Introduce missing values (MCAR = scattered/random)
# =============================
incomp_data = ts.Contamination.mcar(
    ts.data,              # Use ts.data directly (no transpose)
    rate_dataset=0.2,     # 20% of series affected
    rate_series=0.4,      # 40% missing per affected series → overall ~8% missing (adjust as needed)
    seed=42               # Integer for reproducibility (True may work but int is safer)
)

print(incomp_data.shape)  # Should be (T, C)
# =============================
# 3. Run ONLY TimesNet imputation
# =============================
print("\n>>> Starting TimesNet imputation...")
# Do not overwrite `incomp_data` (shape: T x C). Create a transposed copy for the
# deep-learning imputer which may expect features x time (C x T).

imputer_timesnet = Imputation.DeepLearning.TimesNet(incomp_data)
imputer_timesnet.impute()  # Add params={} if you want custom hyperparameters

print(">>> TimesNet imputation completed!")

# compute and print the imputation metrics
imputer_timesnet.score(ts.data, imputer_timesnet.recov_data)
ts.print_results(imputer_timesnet.metrics)

# plot the recovered time series
ts.plot(input_data=ts.data, incomp_data=incomp_data, recov_data=imputer_timesnet.recov_data, nbr_series=9, subplot=True, algorithm=imputer_timesnet.algorithm, save_path="./imputegap_assets/imputation")
# =============================#
#print("\n>>> Starting  imputation...")
#impute_XGBoost = Imputation.MachineLearning.XGBOOST(incomp_data)
#impute_XGBoost.impute()
#print(">>> XGBoost imputation completed!")
