"""NumPyro engine for geobam_wse.

Flow law (AHG/AMHG depth formulation):

    Q = ((H - z0)/d_c)^(1/f) * [ W_b (1/d_b)^(1/r) ((r+1)/r)^(1/r)
                                 S^(1/2) (1/n) d_c^(5/3 + 1/r) ]

    logQc = logWb - (1/r) logDb + (1/r)(log(r+1) - log r)
            + (1/2) logS - logn + (5/3 + 1/r) logDc

    log d = logDc + f (logQ - logQc)

Bed elevation is parameterised through depth_min, the depth at the lowest
observed water surface:

    z0_i = Hmin_i - depth_min_i,   depth_min_i > 0

so H - z0 >= depth_min > 0 for every observation by construction.

Two things here have no counterpart in geobam_wse's sibling module and are
easy to lose in translation:

  1. The likelihood is on OBSERVED log-depth, not on log-Q. log d is a
     transform of the data H that depends on a parameter (z0), so keeping
     this a density over H needs the change-of-variables term
     d/dH log(H - z0) = 1/(H - z0), i.e. `-sum(logd)`. That is the
     `target += -sum(logd)` line in the Stan engine and the explicit
     `numpyro.factor("jacobian", ...)` below. Drop it and z0 is biased.

  2. The z0 prior is written on the DERIVED z0, not on depth_min. Because
     z0 = Hmin - depth_min is affine with unit Jacobian and Hmin, z0_hat and
     z0_sd are all data, `z0 ~ normal(z0_hat, z0_sd)` with depth_min > 0 is
     exactly a normal on depth_min located at Hmin - z0_hat and truncated at
     zero. That is how it is expressed here.
"""

import os
import time

import numpy as np
import numpyro
numpyro.set_host_device_count(3)
import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
import numpyro.optim as optim
from numpyro import handlers
from numpyro.infer import SVI, Trace_ELBO, Predictive
from numpyro.infer.autoguide import AutoMultivariateNormal
from .flowlaw import build_index_arrays, remake_discharge  # noqa: F401
from .flowlaw import manning_terms
from geobam_wse.flowlaw import logdb_above_dc 
from jax.scipy.special import ndtr, ndtri
from scipy.stats import truncnorm
# re-exported so callers can keep importing them from engine

# Parameters reported per node, in the order the output module expects.
NODE_PARAMS = ("r", "logn", "logWb", "logDb", "f", "logDc", "z0", "logn_man")
GEOBAM_WSE_BOUND_K = 0

def _env_num(name, default, cast=float):
    raw = os.environ.get(name, "")
    if raw == "":
        return default
    try:
        return cast(float(raw))
    except (TypeError, ValueError):
        return default


def _truncated(name, loc, scale, low, high, size):
    return numpyro.sample(
        name,
        dist.TruncatedNormal(loc=loc, scale=scale,
                             low=jnp.asarray(low), high=jnp.asarray(high))
        .expand([size]).to_event(1),
    )
    
def _tighten_bounds(data, names, k):
    """Clip [lower, upper] to hat ± k*sd, never widening the originals."""
    data = dict(data)
    for name in names:
        hat = np.asarray(data[f"{name}_hat"], dtype=float)
        sd = np.asarray(data[f"{name}_sd"], dtype=float)
        lo0 = np.asarray(data[f"lowerbound_{name}"], dtype=float)
        hi0 = np.asarray(data[f"upperbound_{name}"], dtype=float)
        lo = np.maximum(lo0, hat - k * sd)
        hi = np.minimum(hi0, hat + k * sd)
        bad = lo >= hi                      # hat outside the original bounds
        lo = np.where(bad, lo0, lo)
        hi = np.where(bad, hi0, hi)
        data[f"lowerbound_{name}"] = lo
        data[f"upperbound_{name}"] = hi
    return data

def _b_prior(data, n=20000, seed=0, min_keep=200):
    """Prior on the identified intercept b = logDc - f*c, where c is the
    node part of logQc. Pushes the existing priors through by Monte Carlo
    and returns b | f as a linear regression: b ~ N(a + beta*f, sd)."""
    nx = int(data["nx"])
    rng = np.random.default_rng(seed)

    def vec(x):
        return np.broadcast_to(np.asarray(x, dtype=float), (nx,))

    def draw(name):
        mu, sd = vec(data[f"{name}_hat"]), vec(data[f"{name}_sd"])
        lo = (vec(data[f"lowerbound_{name}"]) - mu) / sd
        hi = (vec(data[f"upperbound_{name}"]) - mu) / sd
        return truncnorm.rvs(lo, hi, loc=mu, scale=sd,
                             size=(n, nx), random_state=rng)

    r, f = draw("r"), draw("f")
    logWb, logDb, logn, logDc = (draw(k) for k in
                                 ("logWb", "logDb", "logn", "logDc"))
    invr = 1.0 / r
    c = (logWb - invr * logDb + invr * np.log((r + 1.0) / r)
         - logn + (5.0 / 3.0 + invr) * logDc)
    b = logDc - f * c

    keep = (logDb > logDc) if data["db_gt_dc"] else np.ones_like(b, bool)

    a, beta, sd = np.empty(nx), np.empty(nx), np.empty(nx)
    for i in range(nx):
        ok = keep[:, i] & np.isfinite(b[:, i])
        if ok.sum() < min_keep:                  # Db/Dc priors barely overlap
            print(f"  b prior: node {i} has {ok.sum()} draws with Db > Dc; "
                  "using unfiltered draws", flush=True)
            ok = np.isfinite(b[:, i])
        X = np.column_stack([np.ones(ok.sum()), f[ok, i]])
        coef, *_ = np.linalg.lstsq(X, b[ok, i], rcond=None)
        a[i], beta[i] = coef
        sd[i] = max((b[ok, i] - X @ coef).std(), 1e-3)
    return a, beta, sd

def geobam_wse_model(data):
    """The AHG/AMHG depth model as a NumPyro model."""
    nx = int(data["nx"])
    nt = int(data["nt"])

    xind = data["xind"]
    tind = data["tind"]

    Hobsvec = data["Hobsvec"]
    logSobsvec = data["logSobsvec"]
    sigma_vec = data["sigma_vec_man"]
    Hmin = data["Hmin"]

    # --- Parameters shared by both forms ----------------------------------
    logQ = _truncated("logQ", data["logQ_hat"], data["logQ_sd"],
                      data["lowerbound_logQ"], data["upperbound_logQ"], nt)
    f = _truncated("f", data["f_hat"], data["f_sd"],
                   data["lowerbound_f"], data["upperbound_f"], nx)

    # r is needed by the full form, and by Manning in either form.
    if (not data["reduced"]) or data["inc_man"]:
        r = _truncated("r", data["r_hat"], data["r_sd"],
                       data["lowerbound_r"], data["upperbound_r"], nx)

    # See note 2 in the module docstring: this is the z0 prior, re-expressed.
    depth_min = numpyro.sample(
        "depth_min",
        dist.TruncatedNormal(loc=Hmin - data["z0_hat"],
                             scale=data["z0_sd"], low=0.0)
        .expand([nx]).to_event(1),
    )
    z0 = numpyro.deterministic("z0", Hmin - depth_min)
    d_obs = Hobsvec - z0[xind]      # >= depth_min > 0 by construction
    logd = jnp.log(d_obs)

    if data["reduced"]:
        # --- Reduced form: only b = logDc - f*c reaches the likelihood ----
        # logWb, logDb, logn, logDc (and r, without Manning) enter the depth
        # line only through b, so b is sampled directly. Its prior comes
        # from _b_prior; the Db > Dc constraint is applied there.
        if data["b_from_mc"]:
            # fallback: Monte Carlo prior, b | f
            b = numpyro.sample(
                "b", dist.Normal(data["b_a"] + data["b_beta"] * f,
                                 data["b_sd"]).to_event(1))
        else:
            # prior supplied by process.py
            b = _truncated("b", data["b_hat"], data["b_sd"],
                           data["lowerbound_b"], data["upperbound_b"], nx)
        depth_rhs = b[xind] + f[xind] * (logQ[tind] - 0.5 * logSobsvec)

    else:
        # --- Full form (original parameterisation) -------------------------
        logWb = _truncated("logWb", data["logWb_hat"], data["logWb_sd"],
                           data["lowerbound_logWb"], data["upperbound_logWb"], nx)
        logn = _truncated("logn", data["logn_hat"], data["logn_sd"],
                          data["lowerbound_logn"], data["upperbound_logn"], nx)
        if data["db_gt_dc"]:
            upper_logDc = jnp.minimum(data["upperbound_logDc"],
                                      data["upperbound_logDb"])
        else:
            upper_logDc = data["upperbound_logDc"]
        logDc = _truncated("logDc", data["logDc_hat"], data["logDc_sd"],
                           data["lowerbound_logDc"], upper_logDc, nx)

                if data.get("use_bf", False):
            logDb_center = jnp.where(data["bf_on"],
                                     jnp.log(data["Hbf"] - z0),
                                     data["logDb_hat"])
            numpyro.deterministic("logDb_bf_center", logDb_center)
        else:
            logDb_center = data["logDb_hat"]
            
        if data["db_gt_dc"]:
            u_Db = numpyro.sample(
                "u_Db", dist.Uniform(0.0, 1.0).expand([nx]).to_event(1))
            logDb_val, log_mass = logdb_above_dc(
                u_Db, logDc, data["logDb_hat"], data["logDb_sd"],
                data["lowerbound_logDb"], data["upperbound_logDb"],
                ndtr, ndtri, xp=jnp)
            logDb = numpyro.deterministic("logDb", logDb_val)
            numpyro.factor("db_gt_dc_prior", log_mass.sum())
        else:
            logDb = _truncated("logDb", data["logDb_hat"], data["logDb_sd"],
                               data["lowerbound_logDb"],
                               data["upperbound_logDb"], nx)

        r_c = r[xind]
        invr = 1.0 / r_c
        logQc = (logWb[xind]
                 - invr * logDb[xind]
                 + invr * (jnp.log(r_c + 1.0) - jnp.log(r_c))
                 + 0.5 * logSobsvec
                 - logn[xind]
                 + (5.0 / 3.0 + invr) * logDc[xind])
        depth_rhs = logDc[xind] + f[xind] * (logQ[tind] - logQc)

    # Likelihood on observed log-depth (logd depends on depth_min).
    numpyro.factor(
        "depth_likelihood",
        dist.Normal(depth_rhs, sigma_vec).log_prob(logd).sum(),
    )
    # See note 1: change of variables from H to log-depth.
    numpyro.factor("jacobian", -logd.sum())

    # --- Manning likelihood (unchanged) ------------------------------------
    if data["inc_man"]:
        logn_man = _truncated("logn_man", data["logn_hat"], data["logn_sd"],
                              data["lowerbound_logn"],
                              data["upperbound_logn"], nx)
        m = data["man_sel"]
        xm = xind[m]
        man_lhs, man_rhs = manning_terms(
            data["logWobs_man"], logSobsvec[m], logd[m], r[xm],
            logn_man[xm], logQ[tind[m]], xp=jnp)
        numpyro.factor(
            "manning_likelihood",
            dist.Normal(man_rhs, 6.0 * data["sigma_vec_manning"])
            .log_prob(man_lhs).sum(),
        )

def run_sampler(data, seed=0):
    """Sample the posterior. Returns (summary_dict, logQ_draws)."""
    k = _env_num("GEOBAM_WSE_BOUND_K", 0.0)
    if k > 0:
        data = _tighten_bounds(
            data, ("r", "logWb", "logn", "logDb", "f", "logDc", "logQ"), k)

    data = dict(data)
    data["reduced"] = bool(_env_num("GEOBAM_WSE_REDUCED", 1))
    data["b_from_mc"] = False
    if data["reduced"]:
        if "b_hat" in data:
            print("b prior: from process.py", flush=True)
        else:
            data["b_a"], data["b_beta"], data["b_sd"] = _b_prior(data, seed=seed)
            data["b_from_mc"] = True
            print("b prior: Monte Carlo from hydraulic priors", flush=True)
    else:
        print("parameterisation: full", flush=True)

    iter_total = int(_env_num("GEOBAM_WSE_ITER", data.get("iter", 2000)))
    warmup = int(_env_num("GEOBAM_WSE_WARMUP", max(500, int(0.4 * iter_total))))
    num_samples = max(1, iter_total - warmup)
    chains = int(_env_num("GEOBAM_WSE_CHAINS", 3))
    max_td = int(_env_num("GEOBAM_WSE_MAX_TREEDEPTH", 10))
    adapt_delta = _env_num("GEOBAM_WSE_ADAPT_DELTA", 0.4)
    dense = bool(_env_num("GEOBAM_WSE_DENSE_MASS", 0))
    progress = bool(_env_num("GEOBAM_WSE_PROGRESS", 1))

    print(f"problem size: nx={data['nx']} nt={data['nt']} ntot={data['ntot']}",
          flush=True)
    print(f"sampler: warmup={warmup} samples={num_samples} chains={chains} "
          f"max_treedepth={max_td} target_accept={adapt_delta} "
          f"dense_mass={dense}", flush=True)

    # Start depth_min at its prior location rather than wherever the
    # unconstrained default lands, which for a deep river puts z0 far above
    # the bed and starts the chain in a badly curved region.
    d0 = np.asarray(data["Hmin"] - data["z0_hat"], dtype=float)
    d0[~np.isfinite(d0) | (d0 <= 0)] = 1.0
    init_vals = {"depth_min": jnp.asarray(d0)}

    method = os.environ.get("GEOBAM_WSE_METHOD", "nuts").lower()
    print(f"method: {method}", flush=True)
    key_fit, key_draw = jax.random.split(jax.random.PRNGKey(seed))
    t0 = time.time()

    if method == "vi":
        vi_steps = int(_env_num("GEOBAM_WSE_VI_STEPS", 10000))
        vi_lr = _env_num("GEOBAM_WSE_VI_LR", 0.005)
        guide = AutoMultivariateNormal(
            geobam_wse_model, init_loc_fn=init_to_value(values=init_vals))
        svi = SVI(geobam_wse_model, guide, optim.Adam(vi_lr), Trace_ELBO())
        svi_result = svi.run(key_fit, vi_steps, data, progress_bar=progress)
        print(f"VI took {(time.time() - t0) / 60.0:.1f} min", flush=True)

        # Convergence check: loss should have flattened by the end.
        losses = np.asarray(svi_result.losses)
        n10 = max(1, len(losses) // 10)
        print(f"VI loss: start={losses[0]:.1f}  "
              f"second-to-last 10%={losses[-2*n10:-n10].mean():.1f}  "
              f"last 10%={losses[-n10:].mean():.1f}  "
              f"finite={np.isfinite(losses).all()}", flush=True)

        # Return the same sites mcmc.get_samples() would: every sampled
        # (non-observed) parameter plus every deterministic quantity.
        tr = handlers.trace(handlers.seed(geobam_wse_model, 0)).get_trace(data)
        keep = [name for name, site in tr.items()
                if (site["type"] == "sample" and not site["is_observed"])
                or site["type"] == "deterministic"]

        samples = Predictive(
            geobam_wse_model, guide=guide, params=svi_result.params,
            num_samples=num_samples * chains,
            return_sites=keep)(key_draw, data)

    else:
        kernel = NUTS(
            geobam_wse_model,
            max_tree_depth=max_td,
            target_accept_prob=adapt_delta,
            dense_mass=dense,
            init_strategy=init_to_value(values=init_vals),
        )
        mcmc = MCMC(
            kernel,
            num_warmup=warmup,
            num_samples=num_samples,
            num_chains=chains,
            chain_method="parallel" if chains > 1 else "sequential",
            progress_bar=progress,
        )
        mcmc.run(key_fit, data, extra_fields=("diverging", "num_steps"))
        print(f"sampling took {(time.time() - t0) / 60.0:.1f} min", flush=True)
        _report_diagnostics(mcmc, max_td)
        samples = mcmc.get_samples(group_by_chain=False)

    return _summarise(samples), np.asarray(samples["logQ"])

def _report_diagnostics(mcmc, max_td):
    """Print the diagnostics that explain a slow or untrustworthy run."""
    try:
        extra = mcmc.get_extra_fields()
        div = int(np.sum(np.asarray(extra["diverging"])))
        steps = np.asarray(extra["num_steps"])
        n = steps.size
        saturated = int(np.sum(steps >= (2 ** max_td) - 1))

        summary = numpyro.diagnostics.summary(
            mcmc.get_samples(group_by_chain=True), group_by_chain=True)
        rhats, neffs = [], []
        for stats in summary.values():
            rhats.append(np.nanmax(stats["r_hat"]))
            neffs.append(np.nanmin(stats["n_eff"]))

        print(f"diagnostics: {div}/{n} divergent, {saturated}/{n} at "
              f"max_treedepth, max Rhat {np.nanmax(rhats):.3f}, "
              f"min n_eff {np.nanmin(neffs):.0f}", flush=True)

        if saturated > 0.2 * n:
            print("  -> treedepth saturation dominates runtime; "
                  "raise GEOBAM_WSE_WARMUP", flush=True)
        if div > 0:
            print("  -> divergences: most likely the logDc / depth_min ridge "
                  "(both are depth scales anchored to the same observations). "
                  "Tighten z0_sd or raise GEOBAM_WSE_ADAPT_DELTA", flush=True)
    except Exception as exc:                      # diagnostics are never fatal
        print(f"diagnostics unavailable: {exc}", flush=True)


def _summarise(samples):
    """Posterior mean and sd for the reported parameters.

    The sd convention matches the R module exactly -- one scalar per
    parameter, the mean of the per-node posterior variances -- so output from
    the two implementations can be diffed directly. It is a known wart, not a
    design choice; see PORTING_NOTES.md.
    """
    out = {}
    for name in NODE_PARAMS + ("logQ", "depth_min", "b"):
        if name not in samples:
            continue
        draws = np.asarray(samples[name])
        out[name] = {
            "mean": draws.mean(axis=0),
            "sd": float(np.mean(draws.std(axis=0, ddof=1) ** 2)),
        }
    return out
