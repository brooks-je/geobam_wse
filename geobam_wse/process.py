"""Assemble model inputs and run the engine.

Port of process.R.
"""

import os

import numpy as np

from .engine import run_sampler
from .flowlaw import build_index_arrays

# Reach-constant priors, carried over unchanged from process.R.
R_HAT, R_SD = 2.16, 2.26 # 0.55, 0.15
R_LOWER, R_UPPER = 0.078, 10 # 0.3, 1.0

LOGWB_HAT, LOGWB_SD = 6.44, 1.22
LOGWB_LOWER, LOGWB_UPPER = 4.4, 9.95

LOGDB_HAT, LOGDB_SD = 2.36, 0.83
LOGDB_LOWER, LOGDB_UPPER = -0.03, 3.85

LOGN_HAT, LOGN_SD = np.log(0.03), 0.1 # TO UPDATE: np.log(0.03), np.log(0.01)
LOGN_LOWER, LOGN_UPPER = np.log(0.01), np.log(0.05) # TO UPDATE: np.log(0.0001), np,log(0.09)

# Depth-model priors. f is the AHG depth exponent, d_c the depth scale.
F_HAT, F_SD = 0.45, 0.10
F_LOWER, F_UPPER = 0.05, 0.90

LOGDC_HAT, LOGDC_SD = np.log(1.5), 0.50
LOGDC_LOWER, LOGDC_UPPER = np.log(0.2), np.log(20.0)

b_hat, b_sd = -3.116551748, 1.169345828
lowerbound_b, upperbound_b = -9.494032549, 2.151917395

# Bed-elevation prior scale, in meters.
Z0_SD = 1.0

LOGDB_BF_SD = 0.25
WY_START_MONTH = 10          # US water year: Oct 1 - Sep 30, named by end year
BF_MIN_OBS_PER_WY = 8        # drop sparse/partial water years (21-day revisit)
BF_MIN_WY = 1                # need at least this many qualifying water years

# SWOT time is seconds since 2000-01-01T00:00:00 UTC.
SWOT_EPOCH = np.datetime64("2000-01-01T00:00:00", "s")

SIGMA_MAN = 0.117

SIGMA_MANNING = 0.26

ITER = 1000


def _env_num(name, default):
    raw = os.environ.get(name, "")
    if raw == "":
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default

def _to_datetime64(t):
    """SWOT time (s since 2000-01-01) or datetime64 -> datetime64[s], NaT if missing."""
    t = np.asarray(t)
    if np.issubdtype(t.dtype, np.datetime64):
        return t.astype("datetime64[s]")
    t = t.astype(float)
    out = np.full(t.shape, np.datetime64("NaT"), dtype="datetime64[s]")
    ok = np.isfinite(t)
    out[ok] = SWOT_EPOCH + np.round(t[ok]).astype("int64").astype("timedelta64[s]")
    return out


def _water_year(dt, start_month=WY_START_MONTH):
    """Water year labelled by the calendar year it ends in. -1 where NaT."""
    nat = np.isnat(dt)
    safe = np.where(nat, np.datetime64("2000-01-01", "s"), dt)
    year = safe.astype("datetime64[Y]").astype(int) + 1970
    month = safe.astype("datetime64[M]").astype(int) % 12 + 1
    if start_month > 1:
        year = year + (month >= start_month)
    return np.where(nat, -1, year)


def bankfull_wse(Hobs, time, Hmin, start_month=WY_START_MONTH,
                 min_obs=BF_MIN_OBS_PER_WY, min_wy=BF_MIN_WY):
    """Per-node median of water-year annual-maximum WSE.

    Uses every finite WSE (not only the slope-valid cells), since the slope
    screen would otherwise throw away high-water passes. time may be (nt,) or
    (nx, nt). Returns (Hbf, n_wy); Hbf is NaN where fewer than min_wy water
    years have at least min_obs observations. Hbf is clipped at Hmin so that
    Hbf - z0 >= depth_min > 0 holds by construction.
    """
    nx, nt = Hobs.shape
    wy = np.broadcast_to(_water_year(_to_datetime64(time), start_month), (nx, nt))
    Hbf = np.full(nx, np.nan)
    n_wy = np.zeros(nx, dtype=int)
    for i in range(nx):
        ok = np.isfinite(Hobs[i]) & (wy[i] > 0)
        maxima = []
        for y in np.unique(wy[i, ok]):
            sel = ok & (wy[i] == y)
            if sel.sum() >= min_obs:
                maxima.append(Hobs[i, sel].max())
        n_wy[i] = len(maxima)
        if n_wy[i] >= min_wy:
            Hbf[i] = max(np.median(maxima), Hmin[i])
    return Hbf, n_wy

def build_model_data(data, width_gates_hasdat=False):
    """Turn the screened observations into the flat dict the engine consumes.

    width_gates_hasdat mirrors the R module's `Wobs > 0` condition in hasdat.
    It defaults to False: width does not appear in the flow law (the Stan
    engine declares Wobs and never reads it), and input.R already stopped
    letting width drop whole nodes and timesteps, so gating individual cells
    on it only discards usable observations. Set True to reproduce the R
    module's cell selection exactly when diffing.
    """
    Hobs = np.asarray(data["swot_data"]["wse"], dtype=float)
    Sobs = np.asarray(data["swot_data"]["slope2"], dtype=float)
    Wobs = np.asarray(data["swot_data"]["width"], dtype=float)
    Hu = np.asarray(data["swot_data"]["wse_u"], dtype=float)
    Wu = np.asarray(data["swot_data"]["width_u"], dtype=float)
    use_obs_u = bool(_env_num("GEOBAM_WSE_USE_OBS_U", 1))

    nx, nt = Hobs.shape

    hasdat = np.isfinite(Sobs) & (Sobs > 0) & np.isfinite(Hobs)
    if width_gates_hasdat:
        hasdat &= np.isfinite(Wobs) & (Wobs > 0)

    ntot = int(hasdat.sum())
    if ntot < 3:
        raise ValueError("fewer than 3 observations have both slope and WSE")

    xind, tind = build_index_arrays(hasdat)

    Hobsvec = Hobs[xind, tind]
    Sobsvec = Sobs[xind, tind]
    logSobsvec = np.log(Sobsvec)
    

    # Per-node minimum of the WSE cells hasdat marks usable. The engine
    # derives z0 = Hmin - depth_min from this, so it has to be computed over
    # exactly the same set or the prior and the parameterisation disagree.
    Hmin = np.full(nx, np.nan)
    for i in range(nx):
        row = Hobs[i, hasdat[i]]
        if row.size:
            Hmin[i] = row.min()

    if not np.isfinite(Hmin).all():
        n_missing = int((~np.isfinite(Hmin)).sum())
        fallback = (np.nanmin(Hmin) if np.isfinite(Hmin).any() else 0.0)
        print(f"  {n_missing} node(s) have no usable observation; anchoring "
              f"their z0 prior at the reach-wide minimum WSE", flush=True)
        Hmin[~np.isfinite(Hmin)] = fallback

    logDc_hat = np.full(nx, LOGDC_HAT)

    logDb_hat = np.full(nx, LOGDB_HAT)
    logDb_sd = np.full(nx, LOGDB_SD)
    use_bf = bool(_env_num("GEOBAM_WSE_BANKFULL", 1))
    bf_on = np.zeros(nx, dtype=bool)
    Hbf = Hmin + np.exp(LOGDB_HAT)      # safe placeholder for nodes left off
    time = data["swot_data"].get("time")
    if use_bf and time is None:
        print("bankfull prior: no swot_data['time']; off", flush=True)
        use_bf = False
    if use_bf:
        Hbf_raw, n_wy = bankfull_wse(
            Hobs, time, Hmin,
            start_month=int(_env_num("GEOBAM_WSE_WY_START_MONTH", WY_START_MONTH)),
            min_obs=int(_env_num("GEOBAM_WSE_BF_MIN_OBS", BF_MIN_OBS_PER_WY)),
            min_wy=int(_env_num("GEOBAM_WSE_BF_MIN_WY", BF_MIN_WY)))
        bf_on = np.isfinite(Hbf_raw)
        Hbf = np.where(bf_on, Hbf_raw, Hbf)
        logDb_sd = np.where(bf_on,
                            _env_num("GEOBAM_WSE_LOGDB_BF_SD", LOGDB_BF_SD),
                            logDb_sd)
        if bf_on.any():
            print(f"bankfull prior: {bf_on.sum()}/{nx} nodes, water years per "
                  f"node {n_wy[bf_on].min()}-{n_wy[bf_on].max()}, median "
                  f"Hbf - Hmin {np.median((Hbf - Hmin)[bf_on]):.2f} m, "
                  f"logDb sd {logDb_sd[bf_on][0]:.2f}", flush=True)
        else:
            print("bankfull prior: no node has a qualifying water year; off",
                  flush=True)
            use_bf = False

    # z0 prior: the lowest observed water surface
    # z0_hat = Hmin - np.exp(logDc_hat) -- incorrect, fixed
    z0_hat = Hmin
    z0_sd = np.full(nx, _env_num("GEOBAM_WSE_Z0_SD", Z0_SD))

    sigma_man = _env_num("GEOBAM_WSE_SIGMA_MAN", SIGMA_MAN)

    if use_obs_u:
        d_ref = np.exp(LOGDC_HAT)   # reference depth for m -> log-depth; approximate
        obs = Hu[xind, tind] / d_ref
        obs = np.where(np.isfinite(obs), obs, 0.0)   # missing u -> base sigma only
        sigma_vec_man = np.sqrt(sigma_man**2 + obs**2)
    else:
        sigma_vec_man = np.full(ntot, sigma_man)

    print(f"z0 prior: {np.exp(LOGDC_HAT):.2f} m below each node's minimum "
          f"WSE, sd {z0_sd[0]:.2f} m | sigma_man {sigma_man:.3f} "
          f"(log-depth scale)", flush=True)

    # Manning cells: geoBAM's hasdat_man. Width is only needed here, so a
    # missing width drops a cell from the Manning term, not from the model.
    Wobsvec = Wobs[xind, tind]
    man_ok = np.isfinite(Wobsvec) & (Wobsvec > 0)
    man_sel = np.nonzero(man_ok)[0].astype(np.int32)
    inc_man = bool(_env_num("GEOBAM_WSE_MANNING", 1)) and man_sel.size >= 3
    sigma_manning = _env_num("GEOBAM_WSE_SIGMA_MANNING", SIGMA_MANNING)

    if use_obs_u:
        rel = Wu[xind, tind][man_sel] / Wobsvec[man_sel]
        rel = np.where(np.isfinite(rel), rel, 0.0)
        sigma_vec_manning = np.sqrt(sigma_manning**2 + rel**2)
    else:
        sigma_vec_manning = np.full(man_sel.size, sigma_manning)
    
    if inc_man:
        print(f"Manning term: on, {man_sel.size}/{ntot} cells with width, "
              f"sigma {sigma_manning:.3f} (log-Q scale)", flush=True)
    else:
        print("Manning term: off", flush=True)

    q = data["sos_data"]["Q_priors"]
    logQ_scale = _env_num("GEOBAM_WSE_LOGQ_SD_SCALE", 0.25)
    logQ_pad = _env_num("GEOBAM_WSE_LOGQ_BOUND_PAD", 0.0)
    logQ_sd = float(q["logQ_sd"]) * logQ_scale
    print(f"Q prior: SoS logQ_sd {float(q['logQ_sd']):.3f} x {logQ_scale:g} "
          f"= {logQ_sd:.3f}; bounds padded by {logQ_pad:.2f} (log)",
          flush=True)

    return {
        "nx": nx, "nt": nt, "ntot": ntot,
        "xind": xind, "tind": tind,
        "Hobsvec": Hobsvec,
        "logSobsvec": logSobsvec,
        "Hmin": Hmin,
        "sigma_vec_man": sigma_vec_man,

        "db_gt_dc": bool(_env_num("GEOBAM_WSE_DB_GT_DC", 1)),
        
        "inc_man": inc_man,
        "man_sel": man_sel,
        "logWobs_man": np.log(Wobsvec[man_sel]),
        "sigma_vec_manning": sigma_vec_manning,

        "logQ_hat": np.asarray(q["logQ_hat"], dtype=float),
        "logQ_sd": np.full(nt, logQ_sd),
        "lowerbound_logQ": float(q["lowerbound_logQ"]) - logQ_pad,
        "upperbound_logQ": float(q["upperbound_logQ"]) + logQ_pad,

        "r_hat": np.full(nx, R_HAT), "r_sd": np.full(nx, R_SD),
        "lowerbound_r": R_LOWER, "upperbound_r": R_UPPER,

        "logWb_hat": np.full(nx, LOGWB_HAT), "logWb_sd": np.full(nx, LOGWB_SD),
        "lowerbound_logWb": LOGWB_LOWER, "upperbound_logWb": LOGWB_UPPER,

        "logDb_hat": logDb_hat, "logDb_sd": logDb_sd,
        "lowerbound_logDb": LOGDB_LOWER, "upperbound_logDb": LOGDB_UPPER,

        "use_bf": use_bf, "bf_on": bf_on, "Hbf": Hbf,

        "logn_hat": np.full(nx, LOGN_HAT), "logn_sd": np.full(nx, LOGN_SD),
        "lowerbound_logn": LOGN_LOWER, "upperbound_logn": LOGN_UPPER,

        "f_hat": np.full(nx, F_HAT), "f_sd": np.full(nx, F_SD),
        "lowerbound_f": F_LOWER, "upperbound_f": F_UPPER,

        "logDc_hat": logDc_hat, "logDc_sd": np.full(nx, LOGDC_SD),
        "lowerbound_logDc": LOGDC_LOWER, "upperbound_logDc": LOGDC_UPPER,

        "z0_hat": z0_hat, "z0_sd": z0_sd,

        "iter": ITER,
    }


def process_data(data, seed=0, width_gates_hasdat=False):
    """Run the model for one reach."""
    model_data = build_model_data(data, width_gates_hasdat)

    posteriors, logQ_draws = run_sampler(model_data, seed=seed)

    # Q is summarised in linear space, so exponentiate the draws before taking
    # moments rather than after.
    q_draws = np.exp(logQ_draws)
    posterior_Q = q_draws.mean(axis=0)
    posterior_Q_sd = q_draws.std(axis=0, ddof=1)

    return {
        "posterior_Q": posterior_Q,
        "posterior_Q_sd": posterior_Q_sd,
        "posteriors": posteriors,
    }
