import numpy as np
from tqdm.notebook import tqdm
import pickle
from scipy.interpolate import interp1d
from scipy.interpolate import RegularGridInterpolator

import json
import sys
from pathlib import Path

### --- LOAD GAIAMOCK --- ###
with open('./config.json', 'r', encoding='utf-8') as f:
    d = json.load(f)
folder_a_path = Path(d["gaiamock_path"])

if str(folder_a_path) not in sys.path:
    sys.path.append(str(folder_a_path))
    
import gaiamock_mod
import gaiamock
c_funcs = gaiamock.read_in_C_functions()
### --- LOAD GAIAMOCK --- ###

### --- DESIGN MATRICES --- ###
from orblet.constants import MJD_J2017_5_TCB
from orblet.solve.astrometry import astrometric_5param_design_matrix

def design_matrix(ra, dec, data_release="dr4", mod=True):
    # there should also be some step to drop 10% of the transits
    working_gaiamock = gaiamock_mod if mod else gaiamock
    t = working_gaiamock.get_gost_one_position(ra, dec, data_release=data_release)
    scan_angle, plx_factor, jds = gaiamock.fetch_table_element(['scanAngle[rad]', 'parallaxFactorAlongScan', 'ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]'], t)
    # 2400000.5 is the MJD correction to convert from JD to MJD 
    X = astrometric_5param_design_matrix(jds-2400000.5, scan_angle, plx_factor, epoch_ref_mjd=MJD_J2017_5_TCB) # just throw them into columns
    return X

def pseudo_information_matrix(X):
    # compute the squared mean for each combination of columns in the design matrix X. Just for visualisation
    n_params = X.shape[1]
    output = np.zeros((n_params, n_params))
    for i in range(n_params):
        for j in range(n_params):
            output[i,j] = np.mean(X[:,i]*X[:,j])
    return output
    
DESIGN_COLS = ["sin psi", "cos psi", "dt sin psi", "dt cos psi", "f_AL"]
PARAM_NAMES = [r"$\alpha$", r"$\delta$", r"$\mu_\alpha$", r"$\mu_\delta$", r"$\varpi$"]
### --- DESIGN MATRICES --- ###

### --- HEALPY SETUP --- ###
import healpy as hp

def radec_to_pix(ra, dec, nside=32):
    # Convert RA, Dec to HEALPix pixel index
    theta = np.radians(90.0 - dec)  # Convert Dec to theta
    phi = np.radians(ra)  # Convert RA to phi
    return hp.ang2pix(nside, theta, phi)

def pix_to_radec(pix, nside=32):
    # Convert HEALPix pixel index to RA, Dec
    theta, phi = hp.pix2ang(nside, pix)
    dec = 90.0 - np.degrees(theta)  # Convert theta to Dec
    ra = np.degrees(phi)  # Convert phi to RA
    return ra, dec

# HEALPix resolution
nside = 32
npix = hp.nside2npix(nside)
sky_map = np.zeros(npix)

bin_centres = np.zeros((npix, 2))
for pix in range(npix):
    ra, dec = pix_to_radec(pix, nside=nside)
    bin_centres[pix] = [ra, dec]
    
def compute_observing_data(mod=True):
    working_gaiamock = gaiamock_mod if mod else gaiamock
    observing_data = []
    for pix in tqdm(range(npix)):
        ra, dec = bin_centres[pix]
        t = working_gaiamock.get_gost_one_position(ra, dec, data_release="dr3")
        psi, plx_factor, jds = working_gaiamock.fetch_table_element(['scanAngle[rad]', 'parallaxFactorAlongScan', 'ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]'], t)
        t_ast_yr = working_gaiamock.rescale_times_astrometry(jd = jds, data_release = "dr3")
        observing_data.append((psi, plx_factor, t_ast_yr)) 
    return observing_data

def generate_information_matrices():
    information_matrices = np.zeros((npix, 5, 5))
    for pix in tqdm(range(npix)):
        ra, dec = bin_centres[pix]
        X = design_matrix(ra, dec, data_release="dr3")
        information_matrices[pix] = pseudo_information_matrix(X)
    return information_matrices
### --- HEALPY SETUP --- ###

### --- INTERPOLATORS --- ###
error_lookup = pickle.load(open("./_temp_data/uncertainty_corrections.pkl", "rb"))
bp_rp_edges = error_lookup["bp_rp_edges"]
mag_edges = error_lookup["mag_edges"]
simplified_errs = error_lookup["median_errors"]
uncertainty_correction = RegularGridInterpolator((0.5*(bp_rp_edges[:-1] + bp_rp_edges[1:]), 0.5*(mag_edges[:-1] + mag_edges[1:])), simplified_errs, bounds_error=False, fill_value=None)

ruwe_corr_lookup = pickle.load(open("./_temp_data/ruwe_corrections.pkl", "rb"))
ruwe_bp_rp_edges = ruwe_corr_lookup["bp_rp_edges"]
ruwe_mag_edges = ruwe_corr_lookup["mag_edges"]
simplified_errs = ruwe_corr_lookup["corrections"]
ruwe_correction = RegularGridInterpolator((0.5*(ruwe_bp_rp_edges[:-1] + ruwe_bp_rp_edges[1:]), 0.5*(ruwe_mag_edges[:-1] + ruwe_mag_edges[1:])), simplified_errs, bounds_error=False, fill_value=None)

al_error_file = np.loadtxt("./data/Lindegren2021A1.csv", delimiter=",")
sort_idxs = np.argsort(al_error_file[:,0])
g_vals = al_error_file[sort_idxs, 0]
al_errors = al_error_file[sort_idxs, 1]
formal_uncertainty_interpolator = interp1d(g_vals, al_errors, bounds_error=False, fill_value="extrapolate")
### --- INTERPOLATORS --- ###

### --- GENERATE BINARY MOTION --- ###
def photocentre_displacements(obs_times_years, period, Tp, ecc, omega, inc, w, c_funcs):
    '''
    Modified from gaiamock.predict_astrometry_binary_in_terms_of_a0()
    
    This function takes in the geometric parameters of a unit-size photocentre orbit and returns the predicted displacements in the plane of the sky.
    The resulting numbers, x and y can be scaled up by some a0 and then projected onto scans later
    
    obs_times_years: array of observation times in years
    period: orbital period in days
    Tp: periastron time between 0 and 1, representing where in the period the periastron occurs
    ecc: eccentricity
    omega: "big Omega" in radians
    inc: inclination in radians, defined so that 0 or pi is face-on, and pi/2 is edge-on. 
    w: "little omega" in radians
    c_funcs: from read_in_C_functions()
    '''

    EE = gaiamock.solve_kepler_eqn_on_array(M = 2*np.pi/period * (obs_times_years*365.25 - Tp*period), ecc = ecc, c_funcs = c_funcs)
 
    A_pred = ( np.cos(w)*np.cos(omega) - np.sin(w)*np.sin(omega)*np.cos(inc) )
    B_pred = ( np.cos(w)*np.sin(omega) + np.sin(w)*np.cos(omega)*np.cos(inc) )
    F_pred = ( np.sin(w)*np.cos(omega) + np.cos(w)*np.sin(omega)*np.cos(inc) )
    G_pred = ( np.sin(w)*np.sin(omega) - np.cos(w)*np.cos(omega)*np.cos(inc) )
    
    X = np.cos(EE) - ecc
    Y = np.sqrt(1-ecc**2)*np.sin(EE)
    
    x, y = B_pred*X - G_pred*Y, A_pred*X - F_pred*Y   
    return x, y
### --- GENERATE BINARY MOTION --- ###

### --- PREDICT ASTROMETRY --- ###
def pad_scan_arrays(scan_times_years, scan_angles, parallax_factors, x, y):

    max_observations = max(map(len, scan_times_years))
    n_sources = len(scan_times_years)

    padded_times = np.zeros((n_sources, max_observations))
    padded_angles = np.zeros((n_sources, max_observations))
    padded_parallax = np.zeros((n_sources, max_observations))
    padded_x = np.zeros((n_sources, max_observations))
    padded_y = np.zeros((n_sources, max_observations))

    mask = np.zeros((n_sources, max_observations), dtype=bool)

    for i, (times, angles, factors, xi, yi) in enumerate(zip(scan_times_years, scan_angles, parallax_factors, x, y)):
        n_observations = len(times)
        padded_times[i, :n_observations] = times
        padded_angles[i, :n_observations] = angles
        padded_parallax[i, :n_observations] = factors
        padded_x[i, :n_observations] = xi
        padded_y[i, :n_observations] = yi
        mask[i, :n_observations] = True

    return padded_times, padded_angles, padded_parallax, padded_x, padded_y, mask


def compute_ruwe_vectorised(phot_g_mean_mag, a0, sigma_eta, pmra, pmdec, parallax, scan_times_years, scan_angles, parallax_factors, x, y, 
                            return_errors=False, like_gaiamock=False, remove_ten_percent=True, extra_noise=False):
    measurement_uncertainty = sigma_eta if not like_gaiamock else gaiamock.al_uncertainty_per_ccd_interp(phot_g_mean_mag)

    # Pad observation-dependent arrays
    scan_times_years, scan_angles, parallax_factors, x, y, mask = pad_scan_arrays(scan_times_years, scan_angles, parallax_factors, x, y)

    # Remove 10% of observations randomly
    if remove_ten_percent:
        mask_random = np.random.rand(*mask.shape) < 0.1
        mask = mask & ~mask_random

    # Along-scan barycentre motion
    eta_com = pmra[:, None] * scan_times_years * np.sin(scan_angles) + pmdec[:, None] * scan_times_years * np.cos(scan_angles) + parallax[:, None] * parallax_factors

    # Photocentre displacement projected onto scan angles
    delta_eta = a0[:, None] * y * np.cos(scan_angles) - a0[:, None] * x * np.sin(scan_angles)
    eta_obs = eta_com + delta_eta

    # Add measurement noise
    eta_obs += np.random.normal(loc=0, scale=measurement_uncertainty[:, None], size=eta_obs.shape)
    # window change noise
    if extra_noise:
        eta_obs += np.random.normal(loc=0, scale=np.where(phot_g_mean_mag < 13, np.random.uniform(0, 0.04*np.sqrt(8), size=len(phot_g_mean_mag)), 0)[:, None], size=eta_obs.shape)

    # Pipeline uncertainties
    if like_gaiamock:
        pipeline_uncertainty = gaiamock.al_uncertainty_per_ccd_interp(phot_g_mean_mag)
    else:
        pipeline_uncertainty = np.sqrt(formal_uncertainty_interpolator(phot_g_mean_mag)**2 + 0.08**2)

    errors = np.broadcast_to(pipeline_uncertainty[:, None], eta_obs.shape)

    # Inverse variance weights, ignoring padded observations
    weights = np.where(mask, 1 / errors**2, 0)

    # Design matrix
    M = np.stack([np.sin(scan_angles), scan_times_years * np.sin(scan_angles), np.cos(scan_angles), scan_times_years * np.cos(scan_angles), parallax_factors], axis=-1)

    # Weighted least-squares solution
    MT = np.swapaxes(M, -1, -2)
    MTW = MT * weights[:, None, :]
    normal_matrix = MTW @ M
    mu = np.linalg.solve(normal_matrix, MTW @ eta_obs[..., None])[..., 0]

    # Predicted along-scan measurements
    Lambda_pred = np.einsum('nij,nj->ni', M, mu)

    # Residuals
    resids = eta_obs - Lambda_pred

    # Degrees of freedom
    nobs = mask.sum(axis=1)
    dof = nobs - 5

    # RUWE
    chi_2 = np.sum(weights * resids**2, axis=1) / dof
    ruwe = np.sqrt(chi_2)

    if return_errors:
        # RUWE-based uncertainty correction
        cc = np.sqrt(chi_2 / (1 - 2 / (9 * dof))**3)

        # Covariance matrix
        cov_matrix = np.linalg.inv(normal_matrix)

        # Parameter uncertainties
        sigma_mu = cc[:, None] * np.sqrt(np.diagonal(cov_matrix, axis1=-2, axis2=-1))

        return ruwe, mu, sigma_mu

    return ruwe

def rescale_binned_ruwe(ruwes, obs_times):
    # Rescale RUWE values based on the number of observations
    # Assuming obs_times is a list of arrays, where each array corresponds to the observation times for a source
    n_obs = np.array([len(times) for times in obs_times])
    chi2 = ruwes**2
    # rescale because we binned it
    chi2_unbinned = gaiamock.predict_reduced_chi2_unbinned_data(chi2_red_binned = chi2, n_param = 5, N_points = n_obs, Nbin=8)
    nu_unbinned = n_obs*8 - 5
    return np.sqrt(chi2_unbinned/((1-2/(9*nu_unbinned))**3))

def compute_uwes_catalogue(reduced_catalogue, observing_data, **kwargs):
    t_ast_yr = []
    psi = []
    plx_factor = []
    x = []
    y = []
    for pix in reduced_catalogue["pix"]:
        psi_i, plx_factor_i, t_ast_yr_i = observing_data[pix]
        psi.append(psi_i)
        plx_factor.append(plx_factor_i)
        t_ast_yr.append(t_ast_yr_i)
        x.append(np.zeros(len(t_ast_yr_i)))
        y.append(np.zeros(len(t_ast_yr_i)))

    mags = reduced_catalogue["phot_g_mean_mag"]
    pmras = reduced_catalogue["pmra"]
    pmdecs = reduced_catalogue["pmdec"]
    parallaxes = reduced_catalogue["parallax"]
    sigma_etas = uncertainty_correction((reduced_catalogue["bp_rp"], reduced_catalogue["phot_g_mean_mag"]))

    res = compute_ruwe_vectorised(mags, np.ones(len(reduced_catalogue)), sigma_etas, pmras, pmdecs, parallaxes, t_ast_yr, psi, plx_factor, x, y, **kwargs)
    del t_ast_yr, psi, plx_factor, x, y
    del mags, pmras, pmdecs, parallaxes, sigma_etas
    return res
### --- PREDICT ASTROMETRY --- ###