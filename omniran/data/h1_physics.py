"""Full-event DIS summaries from the stored H1 hadrons and scattered lepton.

The raw sample stores (pT, eta, phi, charge), not hadron masses or energies.
HFS four-vector sums therefore use E=pT*cosh(eta), the massless convention
used by the upstream H1Unfold preprocessing. The scattered lepton is excluded
from HFS sums and supplied separately through the event record.
"""
from __future__ import annotations

import numpy as np

ELECTRON_BEAM_ENERGY_GEV = 27.6
PROTON_BEAM_ENERGY_GEV = 920.0
S_GEV2 = 4 * ELECTRON_BEAM_ENERGY_GEV * PROTON_BEAM_ENERGY_GEV


def observable_specs(level: str) -> dict:
    if level not in ("gen", "sim", "truth", "reco"):
        raise ValueError("Unknown H1 observable level")
    entries = (
        ("q2", r"$Q^2$ [GeV$^2$]", "GeV2", None, True),
        ("log_q2", r"$\ln(Q^2/\mathrm{GeV}^2)$", None, None, False),
        ("inelasticity", r"Inelasticity $y$", None, [0., 1.], False),
        ("bjorken_x", r"Bjorken $x$", None, None, True),
        ("electron_pt", r"Electron $p_T$ [GeV]", "GeV", None, True),
        ("electron_eta", r"Electron $\eta$", None, None, False),
        ("electron_phi", r"Electron $\phi$", None, [-np.pi, np.pi], False),
        ("multiplicity", "Hadron Multiplicity", None, None, False),
        ("charged_multiplicity", "Charged Hadron Multiplicity", None, None, False),
        ("neutral_multiplicity", "Neutral Hadron Multiplicity", None, None, False),
        ("hfs_energy", "HFS Energy [GeV]", "GeV", None, True),
        ("hfs_px", r"HFS $p_x$ [GeV]", "GeV", None, False),
        ("hfs_py", r"HFS $p_y$ [GeV]", "GeV", None, False),
        ("hfs_pz", r"HFS $p_z$ [GeV]", "GeV", None, False),
        ("hfs_pt", r"HFS $p_T$ [GeV]", "GeV", None, True),
        ("hfs_mass", "HFS Invariant Mass [GeV]", "GeV", None, True),
        ("hfs_scalar_pt", r"HFS Scalar $p_T$ [GeV]", "GeV", None, True),
        ("hfs_empz", r"HFS $E-p_z$ [GeV]", "GeV", None, True),
        ("total_empz", r"Total $E-p_z$ [GeV]", "GeV", None, False),
        ("transverse_imbalance", "Transverse Imbalance [GeV]", "GeV", None, True),
        ("lepton_hfs_acoplanarity", "Lepton--HFS Acoplanarity", None, [0., np.pi], False),
        ("hfs_charge", "HFS Charge", None, None, False),
        ("charged_pt_fraction", r"Charged $p_T$ Fraction", None, [0., 1.], False),
        ("pt_dispersion", r"$p_T$ Dispersion", None, [0., 1.], False),
        ("leading_hadron_pt", r"Leading Hadron $p_T$ [GeV]", "GeV", None, True),
        ("pt_weighted_eta", r"$p_T$-Weighted Hadron $\eta$", None, None, False),
        ("eta_width", r"Hadronic $\eta$ Width", None, None, False),
        ("phi_width", r"Hadronic $\phi$ Width", None, [0., np.pi], False),
    )
    return {name: {"label": label, "unit": unit, "limits": limits, "logy": logy,
                   "quantiles": [0.001, 0.999]} for name, label, unit, limits, logy in entries}


OBSERVABLE_NAMES = tuple(observable_specs("sim"))
OBSERVABLE_NAMES_BY_LEVEL = {level: OBSERVABLE_NAMES for level in ("gen", "sim")}


def compute_observables(hadrons: np.ndarray, event_features: np.ndarray) -> dict:
    """Return 28 observables, in the order of :func:`observable_specs`.

    Hadrons are padded (N,P,4) raw arrays without the added electron token.
    Events start with (Q2,y,e_px,e_py,e_pz). Zero transverse-vector directions
    and empty-sample fractions are undefined and represented as NaN. Padding
    is sanitized before operations and cannot create fake particles.
    """
    p, e = np.asarray(hadrons, dtype=np.float64), np.asarray(event_features, dtype=np.float64)
    if p.ndim != 3 or p.shape[-1] != 4 or p.shape[1] < 1:
        raise ValueError("H1 hadrons must have shape (N,P,4), P>=1")
    if e.ndim != 2 or e.shape[0] != p.shape[0] or e.shape[1] < 5:
        raise ValueError("H1 events must have shape (N,>=5)")
    mask = p[..., 0] > 0
    p = np.where(mask[..., None], p, 0)
    if not np.isfinite(p).all() or not np.isfinite(e[:, :5]).all():
        raise ValueError("H1 physical inputs must be finite")
    pt, eta, phi, charge = (p[..., i] for i in range(4))
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    energy = pt * np.cosh(eta)
    hx, hy, hz, he = (v.sum(axis=1) for v in (px, py, pz, energy))
    hpt, scalar_pt = np.hypot(hx, hy), pt.sum(axis=1)
    ept = np.hypot(e[:, 2], e[:, 3])
    ee = np.hypot(ept, e[:, 4])
    ephi = np.where(ept > 0, np.arctan2(e[:, 3], e[:, 2]), np.nan)
    hphi = np.where(hpt > 0, np.arctan2(hy, hx), np.nan)
    dphi = (hphi - ephi + np.pi) % (2 * np.pi) - np.pi
    charged = mask & (charge != 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_eta = (pt * eta).sum(axis=1) / scalar_pt
        eta_width = np.sqrt((pt * np.square(eta - mean_eta[:, None])).sum(axis=1) / scalar_pt)
        particle_dphi = (phi - hphi[:, None] + np.pi) % (2 * np.pi) - np.pi
        phi_width = np.sqrt((pt * np.square(particle_dphi)).sum(axis=1) / scalar_pt)
        values = {
            "q2": e[:, 0], "log_q2": np.log(e[:, 0]), "inelasticity": e[:, 1],
            "bjorken_x": e[:, 0] / (S_GEV2 * e[:, 1]),
            "electron_pt": ept, "electron_eta": np.arcsinh(e[:, 4] / ept), "electron_phi": ephi,
            "multiplicity": mask.sum(axis=1), "charged_multiplicity": charged.sum(axis=1),
            "neutral_multiplicity": (mask & ~charged).sum(axis=1),
            "hfs_energy": he, "hfs_px": hx, "hfs_py": hy, "hfs_pz": hz, "hfs_pt": hpt,
            "hfs_mass": np.sqrt(np.maximum(he * he - hx * hx - hy * hy - hz * hz, 0)),
            "hfs_scalar_pt": scalar_pt, "hfs_empz": he - hz,
            "total_empz": he - hz + ee - e[:, 4],
            "transverse_imbalance": np.hypot(hx + e[:, 2], hy + e[:, 3]),
            "lepton_hfs_acoplanarity": np.pi - np.abs(dphi), "hfs_charge": charge.sum(axis=1),
            "charged_pt_fraction": (pt * charged).sum(axis=1) / scalar_pt,
            "pt_dispersion": np.sqrt(np.square(pt).sum(axis=1)) / scalar_pt,
            "leading_hadron_pt": pt.max(axis=1), "pt_weighted_eta": mean_eta,
            "eta_width": eta_width, "phi_width": phi_width,
        }
    return {name: np.asarray(values[name], dtype=np.float64) for name in OBSERVABLE_NAMES}
