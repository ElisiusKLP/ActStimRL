import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    # imports
    import marimo as mo

    from pathlib import Path
    import pickle


    return Path, mo, pickle


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This notebook is made to inspect and understand the structure of the model fits pickle files and how we can create the data structure needed to feed the prediction errors into the fMRI analysis.
    """)


@app.cell
def _(Path):
    results_dir = Path("/mnt/scratch/projects/7TPD/code/DAfMRI/RLModel_AVCVWeighting/ActStimRL/results/Indv-RL-Model/model1")

    fit_hc = results_dir / "HC" / "model1_HC.pkl"
    fit_pdf = results_dir / "PD" / "model1_PD.pkl"


    return (fit_hc,)


@app.cell
def _(fit_hc, pickle):
    # Healthy Controls
    with open(fit_hc, "rb") as f:
        data = pickle.load(f)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
