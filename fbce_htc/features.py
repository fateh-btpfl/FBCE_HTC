"""The fourteen dimensionless groups the model takes, built from physical inputs.

These definitions are the ones the model was trained on. If they are changed, the
shipped model is being fed something other than what it learned, so `tests/` checks
them against values recorded at training time.

Thermophysical properties are supplied by the caller rather than computed here. The
training data used REFPROP 10.0 at the local saturation pressure; bundling a property
library would add a large dependency and would not reproduce those values exactly.

    from fbce_htc.features import build_features, FEATURES
"""
import numpy as np
import pandas as pd

G_EARTH = 9.81

#: Column order the model expects. Do not reorder.
FEATURES = ["Bo", "Ja_sub", "xe", "x", "inv_Xtt", "We_f", "Re_fo", "Re_go",
            "Fr_fo_inv", "Bd_theta", "g_Rat", "P_r", "D_Rat", "Fr_theta"]

#: Columns the caller must provide, with units.
REQUIRED = {
    "G":       "mass velocity, kg m-2 s-1",
    "q_w":     "wall heat flux, W m-2",
    "xe":      "local thermodynamic equilibrium quality, -",
    "dT_sub":  "local liquid subcooling, K (0 where xe >= 0)",
    "P":       "local pressure (any unit, see P_crit)",
    "P_crit":  "critical pressure of the fluid, in the same unit as P; only the\n               ratio P/P_crit is used",
    "Dh":      "hydraulic diameter, m",
    "theta":   "orientation, deg: 0 horizontal bottom-heated, 180 horizontal "
               "top-heated, +90 vertical upflow, -90 vertical downflow",
    "g":       "gravitational acceleration, m s-2 (0 in orbit)",
    "D_Rat":   "heated perimeter / wetted perimeter, - (1/6 single-sided, "
               "1/3 double-sided for the FBCE module)",
    "rho_f":   "saturated liquid density, kg m-3",
    "rho_g":   "saturated vapour density, kg m-3",
    "mu_f":    "saturated liquid viscosity, Pa s",
    "mu_g":    "saturated vapour viscosity, Pa s",
    "cp_f":    "saturated liquid specific heat, J kg-1 K-1",
    "k_f":     "saturated liquid thermal conductivity, W m-1 K-1",
    "sigma":   "surface tension, N m-1",
    "h_fg":    "latent heat of vaporization, J kg-1",
}

EPS = 1e-12


def build_features(d):
    """Physical inputs (a DataFrame or dict of arrays) -> the fourteen groups.

    Returns a DataFrame whose columns are `FEATURES`, in that order.
    """
    d = pd.DataFrame(d)
    missing = [c for c in REQUIRED if c not in d.columns]
    if missing:
        raise ValueError("missing required column(s): " + ", ".join(missing)
                         + "\nexpected:\n  "
                         + "\n  ".join(f"{k:8s} {v}" for k, v in REQUIRED.items()))

    G, q = d.G.to_numpy(float), d.q_w.to_numpy(float)
    xe = d.xe.to_numpy(float)
    x = np.maximum(xe, 0.0)                      # flowing vapour quality
    dTsub = d.dT_sub.to_numpy(float)
    rf, rg = d.rho_f.to_numpy(float), d.rho_g.to_numpy(float)
    muf, mug = d.mu_f.to_numpy(float), d.mu_g.to_numpy(float)
    cpf, sig = d.cp_f.to_numpy(float), d.sigma.to_numpy(float)
    hfg = d.h_fg.to_numpy(float)
    Dh, g = d.Dh.to_numpy(float), d.g.to_numpy(float)
    th = np.radians(d.theta.to_numpy(float))
    # cos(+/-90 deg) and sin(0 or 180 deg) are exactly zero, but in floating point
    # they come out at ~1e-16, which would leave a vertical channel with a tiny
    # non-zero wall-normal Bond number. The training matrix holds exact zeros, so
    # snap them and the shipped model sees what it was fitted on.
    cos_t, sin_t = np.cos(th), np.sin(th)
    cos_t[np.abs(cos_t) < 1e-12] = 0.0
    sin_t[np.abs(sin_t) < 1e-12] = 0.0

    Xtt = ((muf / mug) ** 0.1) * ((rg / rf) ** 0.5) \
        * (((1 - x) / np.maximum(x, EPS)) ** 0.9)

    F = pd.DataFrame(index=d.index)
    F["Bo"]        = q / (G * hfg)
    F["Ja_sub"]    = cpf * dTsub / hfg
    F["xe"]        = xe
    F["x"]         = x
    F["inv_Xtt"]   = 1.0 / np.maximum(Xtt, EPS)
    F["We_f"]      = ((1 - x) * G) ** 2 * Dh / (rf * sig)
    F["Re_fo"]     = G * Dh / muf
    F["Re_go"]     = G * Dh / mug
    # g sits in the numerator throughout, so microgravity gives zero, not infinity
    F["Fr_fo_inv"] = g * Dh * rf ** 2 / G ** 2
    F["Bd_theta"]  = g * cos_t * (rf - rg) * Dh ** 2 / sig
    F["g_Rat"]     = g / G_EARTH
    F["P_r"]       = d.P.to_numpy(float) / d.P_crit.to_numpy(float)
    F["D_Rat"]     = d.D_Rat.to_numpy(float)
    F["Fr_theta"]  = g * sin_t * Dh * rf ** 2 / G ** 2
    return F[FEATURES]


def nusselt_to_h(Nu, Dh, k_f):
    """Nu = h Dh / k_f, the quantity the model predicts, back to W m-2 K-1."""
    return np.asarray(Nu, float) * np.asarray(k_f, float) / np.asarray(Dh, float)
