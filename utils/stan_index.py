"""
Rebuild the subject and trial index that went into a Stan fit, after the fit.

dataStanActClr() (utils/model_utils.py) builds the Stan input but does not
return how Stan's 1..N trial index and 1..nParts participant index map back
to sub_ID, session/medication, condition, run and trial. This module repeats
the same selection and index steps, keeps every behavioral column, and then
checks the result against dataStanActClr() itself, so a mismatch fails
loudly instead of silently mislabeling trials.

Import directly (not exported from utils/__init__.py):
    from utils.stan_index import stan_trial_table, stan_participant_table, ...

Caveat: rebuilding after the fit is only valid if the behavioral CSV has not
changed since the fit. check_against_fit() tests N, nParts and the per-trial
log likelihood against the fit.
"""
import time
import numpy as np
import pandas as pd

from .config import PROJECT_NoNAN_BEH_ALL_FILE
from .model_utils import dataStanActClr, MAP_last_axis

# Labels of the Stan session/medication index (medSess) per group
MEDSESS_LABELS = {'HC': {1: 'Sess1', 2: 'Sess2'},
                  'PD': {1: 'OFF', 2: 'ON'}}
COND_LABELS = {1: 'Act', 2: 'Stim'}


def stan_trial_table(readBehFile=PROJECT_NoNAN_BEH_ALL_FILE, group: str = 'PD',
                     table: str = 'tabel3', model: str = 'model1',
                     verify: bool = True) -> pd.DataFrame:
    """
    Trial-level table in the exact row order passed to Stan.

    Row n (0-based) is Stan trial n+1. All original CSV columns are kept
    (sub_ID, session, run, block, trialNumber, ...), plus:
        stan_trial    : 1..N, Stan trial index
        behAll_row    : row index in the behavioral CSV
        participant   : Stan participant index (1..nParts)
        cond          : Stan condition index (1=Act, 2=Stim)
        medSess       : Stan session/medication index
                        (HC: 1=Sess1, 2=Sess2; PD: 1=OFF, 2=ON)
        medSess_label : 'Sess1'/'Sess2' (HC) or 'OFF'/'ON' (PD)

    For PD, medSess is medication, not session; the 'session' column still
    gives the scan session (1 or 2).

    table/model are only used for the check against dataStanActClr().
    """
    # Same steps as dataStanActClr()
    behAll = pd.read_csv(f"{readBehFile}")
    data = behAll[(behAll['patient'] == group)].copy().reset_index(drop=False)
    data = data.rename(columns={'index': 'behAll_row'})
    data.insert(0, 'stan_trial', np.arange(1, data.shape[0] + 1))

    # Participant index: order of first appearance of sub_ID
    sub_ids = data['sub_ID'].unique()
    id_map = dict(zip(sub_ids, np.arange(1, len(sub_ids) + 1)))
    data['participant'] = data['sub_ID'].map(id_map).astype(int)

    # Condition index: 'Act' -> 1, 'Stim' -> 2
    data['cond'] = data['block'].map({'Act': 1, 'Stim': 2}).astype(int)

    # Session (HC) or medication (PD) index
    if group == 'HC':
        data['medSess'] = data['session'].astype(int)
    elif group == 'PD':
        data['medSess'] = data['group'].replace([1, 3], [1, 2]).astype(int)
    else:
        raise ValueError(f"Unknown group: {group}")
    data['medSess_label'] = data['medSess'].map(MEDSESS_LABELS[group])

    if verify:
        _check_against_stan_input(data, dataStanActClr(readBehFile=readBehFile, group=group,
                                                       table=table, model=model))
    return data


def _check_against_stan_input(trials: pd.DataFrame, dataStan: dict) -> None:
    """Fail if the table differs from what dataStanActClr() passes to Stan."""
    if trials.shape[0] != dataStan['N'] or trials['participant'].max() != dataStan['nParts']:
        raise ValueError("Trial table does not match dataStanActClr() in N or nParts.")
    for col, key in [('participant', 'participant'), ('cond', 'cond'), ('medSess', 'medSess'),
                     ('indicator', 'indicator'), ('pushed', 'pushed'),
                     ('yellowChosen', 'yellowChosen'), ('correctChoice', 'rewarded')]:
        if not np.array_equal(trials[col].to_numpy().astype(int), np.asarray(dataStan[key]).astype(int)):
            raise ValueError(f"Trial table column '{col}' does not match Stan input '{key}'.")


def stan_participant_table(trials: pd.DataFrame) -> pd.DataFrame:
    """
    One row per Stan participant index: participant -> sub_ID, with the
    number of trials per session/medication that went into the fit.
    """
    counts = (trials.groupby(['participant', 'sub_ID', 'medSess_label']).size()
                    .unstack('medSess_label', fill_value=0)
                    .add_prefix('nTrials_')
                    .reset_index())
    counts.columns.name = None
    return counts


def check_against_fit(fit, trials: pd.DataFrame, n_draws: int = 50) -> None:
    """
    Check that the rebuilt table belongs to this fit:
      - N matches the length of log_lik
      - nParts matches the first dimension of transfer_weight
      - log_lik equals bernoulli_logit(pushed | EV_diff) on some draws, which
        fails if the trial order or the choices differ from the fit's data
    """
    log_lik = np.asarray(fit['log_lik'])
    N, nParts = trials.shape[0], int(trials['participant'].max())
    if log_lik.shape[0] != N:
        raise ValueError(f"Fit has N={log_lik.shape[0]}, the CSV now gives N={N}. "
                         "The behavioral CSV changed since the fit.")
    nParts_fit = np.asarray(fit['transfer_weight']).shape[0]
    if nParts_fit != nParts:
        raise ValueError(f"Fit has nParts={nParts_fit}, the CSV now gives nParts={nParts}.")

    ev_diff = np.asarray(fit['EV_diff'])[:, :n_draws]
    pushed = trials['pushed'].to_numpy().astype(int)[:, None]
    # log bernoulli_logit(y | x) = -log1p(exp(-x)) if y==1 else -log1p(exp(x))
    expected = -np.logaddexp(0, np.where(pushed == 1, -ev_diff, ev_diff))
    if not np.allclose(expected, log_lik[:, :n_draws], atol=1e-6):
        raise ValueError("log_lik in the fit does not match the rebuilt trial order. "
                         "The behavioral CSV changed since the fit.")

def _compute_MAP(draws, map_draws=2000, rng=None, verbose=False, label=''):
    rng = np.random.default_rng() if rng is None else rng
    draws = np.asarray(draws, dtype=float)
    lead_shape, nDraws = draws.shape[:-1], draws.shape[-1]
    flat = draws.reshape(-1, nDraws)
    n_sub = min(map_draws, nDraws)

    if verbose:
        print(f"MAP {label}: start ({flat.shape[0]} cells x {n_sub} draws)", flush=True)

    t0 = time.perf_counter()
    idx = rng.choice(nDraws, n_sub, replace=False)
    sub = flat[:, idx]
    map_est = sub[:, 0].copy()
    varies = np.ptp(sub, axis=-1) > 1e-12
    if varies.any():
        map_est[varies], _ = MAP_last_axis(sub[varies])

    if verbose:
        print(f"MAP {label}: done in {time.perf_counter() - t0:.2f}s", flush=True)
    return map_est.reshape(lead_shape)


def map_trial_outputs(fit, trials: pd.DataFrame,
                      params=('RPE_action', 'RPE_color', 'EV_diff', 'log_lik'),
                      add_map=True, map_draws=2000, seed=182,
                      verbose=False) -> pd.DataFrame:
    """
    Trial table plus posterior mean, SD and (optionally) MAP of each trial-level output.
    Each param must have shape (N, nDraws) in the fit; missing ones are skipped.
    """
    out = trials.copy()
    rng = np.random.default_rng(seed)

    for param in params:
        try:
            draws = np.asarray(fit[param])
        except KeyError:
            print(f"'{param}' not in fit, skipped")
            continue
        if draws.ndim != 2 or draws.shape[0] != out.shape[0]:
            raise ValueError(f"'{param}' has shape {draws.shape}, expected ({out.shape[0]}, nDraws).")

        out[f'{param}_mean'] = draws.mean(axis=-1)
        out[f'{param}_sd'] = draws.std(axis=-1)
        if add_map:
            out[f'{param}_map'] = _compute_MAP(draws, map_draws, rng, verbose, label=param)

    return out


def map_indv_params(fit, participants: pd.DataFrame, group: str,
                    params=('transfer_alpha_pos', 'transfer_alpha_neg',
                            'transfer_weight', 'transfer_sensitivity'),
                    add_map=True, map_draws=2000, seed=182,
                    verbose=False) -> pd.DataFrame:
    """
    Long table of individual parameters, shape (nParts, nConds, nMedSess, nDraws)
    in the fit, labelled by sub_ID, condition and session/medication.
    A dimension of size 1 means the parameter is shared across it.
    Adds posterior mean, SD and (optionally) MAP per cell.
    """
    medSess = MEDSESS_LABELS[group]
    sub_ids = participants.set_index('participant')['sub_ID']
    rng = np.random.default_rng(seed)

    rows = []
    for param in params:
        draws = np.asarray(fit[param])
        nP, nC, nS, _ = draws.shape
        means, sds = draws.mean(axis=-1), draws.std(axis=-1)
        maps = (_compute_MAP(draws, map_draws, rng, verbose, label=param)
                if add_map else None)

        for p in range(nP):
            for c in range(nC):
                for s in range(nS):
                    row = {
                        'patient': group,
                        'participant': p + 1,
                        'sub_ID': sub_ids.loc[p + 1],
                        'block': COND_LABELS[c + 1] if nC == 2 else 'ActStim',
                        'medSess_label': medSess[s + 1] if nS == 2 else '+'.join(medSess.values()),
                        'param': param,
                        'mean': means[p, c, s],
                        'sd': sds[p, c, s],
                    }
                    if add_map:
                        row['map'] = maps[p, c, s]
                    rows.append(row)

    return pd.DataFrame(rows)