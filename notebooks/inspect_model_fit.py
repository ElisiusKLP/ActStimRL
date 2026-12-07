import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    # imports
    import marimo as mo

    from pathlib import Path
    import pickle
    import sys
    import pandas as pd
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, notebooks/ is one level down

    from utils.config import PROJECT_NoNAN_BEH_ALL_FILE, SCRATCH_INDV_MODEL_DIR
    from utils.model_utils import load_pickle
    from utils.stan_index import (stan_trial_table, stan_participant_table, check_against_fit,
                                  map_trial_outputs, map_indv_params)

    repo_dir = Path("/mnt/scratch/projects/7TPD/code/DAfMRI/RLModel_AVCVWeighting/ActStimRL")
    output_dir = repo_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    return (
        PROJECT_NoNAN_BEH_ALL_FILE,
        Path,
        check_against_fit,
        map_indv_params,
        map_trial_outputs,
        mo,
        output_dir,
        pd,
        pickle,
        stan_participant_table,
        stan_trial_table,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This notebook is made to inspect and understand the structure of the model fits pickle files and how we can create the data structure needed to feed the prediction errors into the fMRI analysis.
    """)


@app.cell
def _(Path):
    model_name = "model1"
    group = "HC"

    results_dir = Path(f"/mnt/scratch/projects/7TPD/code/DAfMRI/RLModel_AVCVWeighting/ActStimRL_results/results/Indv-RL-Model/{model_name}")

    fit_path = results_dir / group / f"{model_name}_{group}.pkl"
    return fit_path, group, model_name


@app.cell
def _(fit_path, pickle):
    # Healthy Controls
    with open(fit_path, "rb") as f:
        data = pickle.load(f)
    return (data,)


@app.cell
def _(data):
    from convert_utils import print_keys

    print_keys(data)
    print(f"Length: {len(data)}")
    print(f"Keys {data.keys()}")
    data["fit"]


@app.cell
def _(data):
    # Extracting the RPES from the fit
    fit = data["fit"]

    print(f"Size of RPE_action {fit['RPE_action'].shape}")
    return (fit,)


@app.cell
def _(
    PROJECT_NoNAN_BEH_ALL_FILE,
    check_against_fit,
    fit,
    group,
    map_indv_params,
    map_trial_outputs,
    model_name,
    stan_participant_table,
    stan_trial_table,
):
    # >> Rebuilding the index needed to map the flat array of trials to subjects and sessions <<"
    # 1. Rebuild the index; this also stops if it differs from dataStanActClr()
    trials = stan_trial_table(readBehFile=PROJECT_NoNAN_BEH_ALL_FILE, group=group,
                              table='tabel3', model=model_name)
    participants = stan_participant_table(trials)   # Stan participant index -> sub_ID

    # 2. Verify against the fit; raises ValueError on any mismatch
    check_against_fit(fit, trials)

    # 3. Index vectors in Stan's order (row n = Stan trial n+1)
    participant_idx = trials['participant'].to_numpy()     # 1..nParts
    sub_id          = trials['sub_ID'].to_numpy()          # e.g. 'sub-005'
    medSess_idx     = trials['medSess'].to_numpy()         # HC: 1/2 = session, PD: 1/2 = OFF/ON
    medSess_label   = trials['medSess_label'].to_numpy()   # 'Sess1'/'Sess2' or 'OFF'/'ON'
    session         = trials['session'].to_numpy()         # scan session, also for PD
    trial_in_block  = trials['indicator'].to_numpy()       # the indicator vector Stan used

    # 4. Optional: labelled outputs
    trial_outputs = map_trial_outputs(fit, trials, add_map=True, map_draws=100, verbose=True)   # RPE_action/RPE_color/EV_diff/log_lik mean and SD per trial
    indv_params   = map_indv_params(fit, participants, group=group)
    return indv_params, trial_outputs, trials


@app.cell
def _(indv_params, trial_outputs, trials):
    print(trials.shape)
    print(trial_outputs.shape)
    print(indv_params.shape)
    print(trials.columns)
    print(trial_outputs.columns)
    print(indv_params.columns)


@app.cell
def _(mo, trial_outputs):
    trial_table = mo.ui.table(
        trial_outputs,
        selection="multi",   # "single", "multi", or None
        page_size=20,
        label="Individual Parameters",
    )
    trial_table


@app.cell
def _(indv_params, mo):
    table = mo.ui.table(
        indv_params,
        selection="multi",   # "single", "multi", or None
        page_size=20,
        label="Individual Parameters",
    )
    table


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We then have to save the summary trial outputs in a csv/tsv format that is readable and easily imported and integrated into an fMRI analysis pipeline.
    """)


@app.cell
def _():
    return


@app.cell
def _(
    Path,
    check_against_fit,
    map_indv_params,
    map_trial_outputs,
    output_dir,
    pd,
    pickle,
    stan_participant_table,
):
    # Combining into a single function
    from utils.stan_index import MEDSESS_LABELS, _check_against_stan_input

    def convert_modelfit_to_glm(
        group: str,
        results_dir: Path,
        model_name: str = "model1"
    ):

        fit_path = results_dir / group / f"{model_name}_{group}.pkl"

        with open(fit_path, "rb") as f:
            results = pickle.load(f)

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

    _model_name = "model1"
    _results_dir = Path(f"/mnt/scratch/projects/7TPD/code/DAfMRI/RLModel_AVCVWeighting/ActStimRL_results/results/Indv-RL-Model/{_model_name}")
    groups = ["PD", "HC"]

    _trial_outputs_list = []
    _indv_params_list = []

    for _group in groups:
        _trial_outputs, _indv_params = convert_modelfit_to_glm(
            group=_group,
            results_dir=_results_dir,
            model_name=_model_name,
        )
        _trial_outputs_list.append(_trial_outputs)
        _indv_params_list.append(_indv_params)

    # Only these two are shared with the rest of the notebook
    trial_outputs_final = pd.concat(_trial_outputs_list, keys=groups, names=["group"])
    indv_params_final   = pd.concat(_indv_params_list,   keys=groups, names=["group"])

    # Save outputs

    trial_outputs_final.to_csv(output_dir / "trial_outputs.csv", index=False)
    indv_params_final.to_csv(output_dir / "indv_params.csv", index=False)


@app.cell
def _(mo, output_dir, pd):
    trial_outputs_read = pd.read_csv(output_dir / "trial_outputs.csv")

    table_final = mo.ui.table(
        trial_outputs_read,
        selection="multi",   # "single", "multi", or None
        page_size=20,
        label="Individual Parameters",
    )
    table_final


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
