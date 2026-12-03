
from pathlib import Path
import pickle

import convert_utils

# This notebook is made to inspect and understand the structure of the model fits pickle files and how we can create the data structure needed to feed the prediction errors into the fMRI analysis.

results_dir = Path("/mnt/scratch/projects/7TPD/code/DAfMRI/RLModel_AVCVWeighting/ActStimRL/results/Indv-RL-Model/model1")

fit_hc = results_dir / "HC" / "model1_HC.pkl"
fit_pdf = results_dir / "PD" / "model1_PD.pkl"

# >> Healthy Controls <<

with open(fit_hc, "rb") as f:
    data = pickle.load(f)

print(f"Data main type {type(data)}")

