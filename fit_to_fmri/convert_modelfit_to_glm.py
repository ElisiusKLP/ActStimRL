"""
Convert the individual RL model fits into trial- and participant-level tables
for the fMRI analysis (GLM).

Adapted from the convert_modelfit_to_glm() cell in notebooks/inspect_model_fit.py.
Uses the trial map and Stan data saved in the pickle by
model_fit/model_obs_data/indv_RL_model_medSess.py, instead of rebuilding them
from the behavioral CSV.

Note: Needs around 50 GB memory on a compoute node to not throw OOM (out of memory) error.
I just ran an srun interactive node an run the script here.

Writes to <repo>/output/:
    trial_outputs.csv : one row per trial, RPE_action/RPE_color/EV_diff/log_lik mean, SD and MAP
    indv_params.csv   : one row per participant x condition x session/medication x parameter
"""
import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, fit_to_fmri/ is one level down

from utils.stan_index import (MEDSESS_LABELS, _check_against_stan_input, check_against_fit,
                              map_indv_params, map_trial_outputs, stan_participant_table)
from utils.config import RESULTS_DIR

repo_dir = Path("/mnt/scratch/projects/7TPD/code/DAfMRI/RLModel_AVCVWeighting/ActStimRL")
output_dir = repo_dir / "output"


def convert_modelfit_to_glm(
    group: str,
    results_dir: Path,
    model_name: str = "model1"
):

    fit_path = results_dir / group / f"{model_name}_{group}.pkl"

    print("Loading serialised pickle file ...")
    with open(fit_path, "rb") as f:
        results = pickle.load(f)
    print("Successfully loaded pickle")

    # Older pickles hold only the fit; they have to be refit to carry the trial map
    trial_map = results.get("data_map", results.get("trial_map"))
    if trial_map is None or "stan_data" not in results:
        raise KeyError(f"{fit_path} has keys {list(results)}; expected 'fit', 'stan_data' "
                       "and 'data_map'. Refit with indv_RL_model_medSess.py to save them.")
    fit, stan_data = results["fit"], results["stan_data"]

    print(f"Size of RPE_action {fit['RPE_action'].shape}")

    # >> Use the trial map saved with the fit, instead of rebuilding it from the CSV <<
    # Row n of the trial map is Stan trial n+1 (built and checked by data_map() at fit time)
    trials = trial_map.copy()
    trials["medSess_label"] = trials["medSess"].map(MEDSESS_LABELS[group])
    participants = stan_participant_table(trials)   # Stan participant index -> sub_ID

    # 1. Verify the trial map against the Stan input saved with it
    _check_against_stan_input(trials, stan_data)

    # 2. Verify against the fit itself; raises ValueError on any mismatch
    check_against_fit(fit, trials)

    # 3. labelled outputs
    trial_outputs = map_trial_outputs(fit, trials, add_map=True, map_draws=200, verbose=True)
    indv_params   = map_indv_params(fit, participants, group=group, map_draws=200)

    return trial_outputs, indv_params


if __name__ == "__main__":
    model_name = "model1"
    results_dir = Path(f"{RESULTS_DIR}/Indv-RL-Model/{model_name}")
    groups = ["PD", "HC"]

    output_dir.mkdir(parents=True, exist_ok=True)

    trial_outputs_list = []
    indv_params_list = []

    for group in groups:
        print(f"Converting for group: {group}")
        trial_outputs, indv_params = convert_modelfit_to_glm(
            group=group,
            results_dir=results_dir,
            model_name=model_name,
        )
        trial_outputs_list.append(trial_outputs)
        indv_params_list.append(indv_params)

    trial_outputs_final = pd.concat(trial_outputs_list, keys=groups, names=["group"])
    indv_params_final   = pd.concat(indv_params_list,   keys=groups, names=["group"])

    # Save outputs
    print("Saving outputs ...")
    trial_outputs_final.to_csv(output_dir / "trial_outputs.csv", index=False)
    indv_params_final.to_csv(output_dir / "indv_params.csv", index=False)
    print(f"Saved {output_dir / 'trial_outputs.csv'} and {output_dir / 'indv_params.csv'}")
