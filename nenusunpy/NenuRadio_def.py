#!/usr/bin/env python3
# -*- coding: utf-8 -*-

__all__ = [
    "bigaussian_for_fit",
    "bi_exponential_for_fit",
    "Erlang_fit",
    "GeneralizedGamma_fit",
    "gamma_for_fit",
    "datetime_to_decimal_hours",
    "decimale_to_iso"
]

'''
Author: Carine BRIAND
Version: 1.0
Creation date: December 2025
Description: Package that manages the main routines of analysis for NenuSunPy
HISTORY:
    Version 1.0 (12/2025): First release of the package
    Version 1.1 (02/2026): Inclusion of FileSelector 
    Version 1.11 (06/2026): Inclusion of the definition 'optimal_grid'
                            Erlang_fit and GeneralizedGamma_fit functions
'''

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import make_smoothing_spline
from scipy.interpolate import interp1d
from scipy.ndimage import map_coordinates
from scipy.signal import savgol_filter
from scipy.special import gamma
from datetime import datetime

import numpy as np
import matplotlib.dates as mdates
from matplotlib.ticker import MaxNLocator
import math

from datetime import datetime
import cftime  
import netCDF4 as nc
from netCDF4 import num2date

import glob
import ipywidgets as widgets
from IPython.display import display, clear_output
from scipy import signal

from ipywidgets import FloatSlider, HBox, interactive,interact, IntSlider
import os
import requests
from requests.exceptions import RequestException

#--------------------------------------------------------------------
def bigaussian_for_fit(Xin, *A):
    """
    Fitting method using two Gaussians.
    One for the rising period, the second for the decay phase.
    Each Gaussian is normalized.

    Parameters:
    Xin : array-like
        Input array.
    A : array-like
        A[0]: scaling factor for the sum of the two gaussians
        A[1]: Peak time of the TWO Gaussianq
        A[2]/A[3]: Standard deviation of the first / second Gaussian
        A[4]: Offset

    Returns:
    F : array-like
        Result of the fitting method.

    # Example usage:
    Xin = np.linspace(0, 10, 100)  # Example input array
    A = [1.0, 5.0, 1.0, 1.0, 0.0]  # Example parameters
    F = bigaussian_for_fit(Xin, A)

    HISTORY; Original IDL version By C. Briand
             23/06/2025: Translated in Python by mistral.ai
    """
    Bx = np.exp(-(Xin - A[1])**2 / (2*A[2]**2)) * heaviside(Xin, A[1], reverse=True)
    Cx = np.exp(-(Xin - A[1])**2 / (2*A[3]**2)) * heaviside(Xin, A[1])
    F = A[0] * (Bx + Cx) + A[4]
    return F

# --------------------------------------------------------------------------
def bi_exponential_for_fit(Xin, *A):
    """
    Bi-exponential fitting function as proposed by Chrysaphi et al. 2024.
    
    heaviside = np.heaviside(Xin - A[1], 1e-8)  
    exponent = -A[1] / (Xin - A[0] + 1e-12) - (Xin - A[0]) / A[2]  # Add epsilon to avoid divide-by-zero
    F = (A[3] * np.exp(exponent) + A[4]) * heaviside

    Parameters:
        Xin : array-like Independent variable (e.g., time).
        A0–A4 : floats Fit parameters.
        A[0]: scaling factor
        A[1]: toff - Time offset for the activation of the Heaviside function
        A[2]: together with A[1] defines the peak time 
            
    Returns:
        F : array-like
            Computed model values.

    HISTORY: Original IDL version by C. Briand 
             Translated by ChatGPT 23/06/2025
    """
    Xin = np.array(Xin)
    heaviside = np.heaviside(Xin - A[0], 0)  # 
    exponent = -A[1] / (Xin - A[0] + 1e-12) - (Xin - A[0]) / A[2]  # Add epsilon to avoid divide-by-zero
    F = (A[3] * np.exp(exponent) + A[4]) * heaviside
    return F
import numpy as np
from scipy.special import gamma
from scipy.optimize import curve_fit

# --------------------------------------------------------------------------
def Erlang_fit(Xin, k, lambda_param,  C):
    """
    Erlang Function: f(x; k, lambda) = lambda**k * x**(k-1) * exp(-lambda* x) / gamma(k) * C

    Parameters :
        Xin : array-like (Typically Time)
        k : Form parameter (INTEGER)
        lambda_param : rate parameter (float).
        C : float - Scaling Factor
    """
    Xin = np.array(Xin)
    
    F = C * lambda_param**k * Xin**(k - 1) * np.exp(-lambda_param * Xin) / gamma(k)
    
    return F

# --------------------------------------------------------------------------
def GeneralizedGamma_fit(Xin, k, theta, C):
    """
    Generalizeed Erlang Function. COnversely to the Erlang function, the generalized Gamma function
    accepts non-integer for the k factor
        f(x; k, lambda) = lambda**k * x**(k-1) * exp(-lambda* x) / (theta**k gamma(k)) * C

    Parameters :
        Xin : array-like (e.g. time scale)
        k : float (equivalent to the form parameter of the Erlang funciont)
        theta : float (scale factor)
        C : float
    """
    Xin = np.array(Xin) 
    F = C * Xin ** (k - 1) * np.exp(-Xin / theta) / (theta**k * gamma(k))
    return F

# --------------------------------------------------------------------------
def gamma_for_fit(Xin, *A):
    """
    Gamma function - It highlights the skewness of a distribution

    f(x,A[0],A[1]) = A[1]^A[0] x^(A[0]-1) exp(-A[1]*X)/Gamma(A[0])
    Parameters:
        Xin : array-like Independent variable (e.g., time).
        
        A[0]: = k: Form Factor
        A[1]: = beta: Scale parameter
        A[2]: Time of the Max
        A[3]: Scaling for the plot 
            
    Returns:
        F : Tupple - Computed model values.

    HISTORY: May 2026 - C. Briand 
    """
    Xin = np.array(Xin)
    k, beta, t0, C = A  

    # Calcul de la fonction Gamma avec décalage temporel
    F = C * beta**(-k) * (Xin - t0) **(k - 1) * np.exp(-(Xin - t0) * beta) /  gamma(k)

    return F
#-------------------------------------------------------------------------
def datetime_to_decimal_hours(datetimes,npt):
    '''
    INPUT:
        DATETIMES: a DATETIMES array (e.g. ')
        NPT: The index of the time reference point to use. sets it to zero to get the time from the first point
        
    Compute a datetime array into a list of decimal hours
    History: 23/06/2025 Generated by mistral.ai - Adjusted by C. Briand to add NPT

    '''
    # Uses the first datetimes as a reference
    reference = datetimes[npt].replace(hour=0, minute=0, second=0, microsecond=0)
    decimal_hours = []
    for dt in datetimes:
        # Computes the difference with the reference point
        delta = (dt - reference).total_seconds()
        # Converts in decimal hours
        decimal_hours.append(delta / 3600)
    return decimal_hours
# ------------------------------------------------------------
def decimale_to_iso(decimale_hour):
    """
    Transform a date in hours into ISO format (HH:MM:SS).

    Args:
        decimale_hour: float value with the time in decimal hour (eg: 12.5 for 12h30).

    Returns:
        str: Time in ISO format (eg: "12:30:00").
    
    History: 30/08/2025 Generated by mistral.ai  
    """
    heures = int(decimale_hour)
    minutes_decimales = decimale_hour - heures

    minutes = int(minutes_decimales * 60)
    secondes = int((minutes_decimales * 60 - minutes) * 60)

    heure_iso = datetime(
        year=1, month=1, day=1,  # Arbitrary date; just consider time
        hour=heures,
        minute=minutes,
        second=secondes
    ).strftime("%H:%M:%S")

    return heure_iso

# ------------------------------------------------------------
def heaviside(x, x0, reverse=False):
    '''
    Generated by Mistral.IA
    '''
    if reverse:
        return np.where(x <= x0, 1.0, 0.0)
    else:
        return np.where(x >= x0, 1.0, 0.0)
# ------------------------------------------------------------
def interp_spectrum(datalf, datahf, ttimelf, ttimehf,verbose):
    '''
    The procedure to interpolate the data on a same time scale
    Used to concatenate the two .spectra files
    History: Original IDL version by C. Briand - 
            22/06/2025 - Translated in Python by ChatGpt and check by C.Briand 
    '''
    import numpy as np
        
    # Determine the number of Stokes parameters
    if datahf.ndim == 2:
        nb_stokes = 0
    else:
        nb_stokes = datalf.shape[2]

    if ttimelf.size == ttimehf.size:
        data = np.concatenate((datalf, datahf), axis=1)
        the_time = ttimelf
        if verbose == 1:
            print("Same size")

    if ttimelf.size < ttimehf.size:  # LF is smaller - it serves as reference
        if verbose == 1:
            print("Low frequency is the reference")
        if nb_stokes == 0:
            tmp_data = np.zeros((datalf.shape[0], datahf.shape[1]), dtype=float)
            for ind_f in range(datahf.shape[1]):
                f_interp = np.interp(ttimelf.jd,ttimehf.jd, np.squeeze(datahf[:, ind_f]))
                tmp_data[:, ind_f] = f_interp
        else:
            tmp_data = np.zeros((datalf.shape[0], datahf.shape[1], datalf.shape[2]), dtype=float)
            for ind_stokes in range(datalf.shape[2]):
                for ind_f in range(datahf.shape[1]):
                    f_interp = np.interp(ttimelf.jd,ttimehf.jd, np.squeeze(datahf[:, ind_f,ind_stokes]))
                    tmp_data[:, ind_f, ind_stokes] = f_interp
        data = np.concatenate((datalf, tmp_data), axis=1)
        the_time = ttimelf 
    if ttimelf.size > ttimehf.size:  # HF is smaller - it serves as reference
        if verbose == 1:
            print("High frequency is the reference")
        if nb_stokes == 0:
            tmp_data = np.zeros((datahf.shape[0], datalf.shape[1]), dtype=float)
            for ind_f in range(datalf.shape[1]):
                f_interp = np.interp(ttimehf.jd,ttimelf.jd, np.squeeze(datalf[:, ind_f]))#, bounds_error=False, fill_value="extrapolate")
                tmp_data[:, ind_f] = f_interp
        else:
            tmp_data = np.zeros((datahf.shape[0], datalf.shape[1], datahf.shape[2]), dtype=float)
            for ind_stokes in range(datahf.shape[2]):
                for ind_f in range(datalf.shape[1]):
                    f_interp = np.interp(ttimehf.jd,ttimelf.jd, np.squeeze(datalf[:, ind_f, ind_stokes]), bounds_error=False, fill_value="extrapolate")
                    tmp_data[:, ind_f, ind_stokes] = f_interp
        data = np.concatenate((tmp_data, datahf), axis=1)
        the_time = ttimehf #/ 3600. + hour + minute / 60. + second / 3600.

    return data, the_time

#--------------------------------------------------------------------------------------
def local_max_finder(datax, datay, second_order=False, minima=False):
    """
    Find local maxima or minima in a dataset.

    Parameters:
    datax : array-like
        The abscissa array.
    datay : array-like
        The ordinate array.
    second_order : bool, optional
        If True, use second-order detection (default is False).
    minima : bool, optional
        If True, find minima instead of maxima (default is False).

    Returns:
    position : numpy.ndarray
        Array of indices where the extrema occur.

    HISTORY: Original IDL version by C. Briand
             23/06/2025 - Translated in Python by Mistral.ai
    -
    # Example usage:
        datax = np.linspace(0, 10, 100)
        datay = np.sin(datax)

        # Find local maxima
        max_positions = local_max_finder(datax, datay)
        print("Local maxima positions:", max_positions)

        # Find local minima
        min_positions = local_max_finder(datax, datay, minima=True)
        print("Local minima positions:", min_positions)

        # Find local maxima using second-order detection
        max_positions_second_order = local_max_finder(datax, datay, second_order=True)
        print("Local maxima positions (second order):", max_positions_second_order)
    """
    dims = np.shape(datax)
    position = np.empty(dims[0], dtype=int)
    data_x = np.array(datax)
    data_y = np.array(datay)

    # Check for keyword, flip the sign of the y values if finding minima
    if minima:
        data_y = -data_y

    j = 0

    # Iterate through elements
    if second_order:
        for i in range(2, len(data_y) - 2):
            # Check if the current point is a local maximum using second-order conditions
            if (data_y[i-2] < data_y[i-1]) and (data_y[i-1] < data_y[i]) and (data_y[i+2] < data_y[i+1]) and (data_y[i+1] < data_y[i]):
                position[j] = i
                j += 1
    else:
        for i in range(1, len(data_y) - 1):
            # Check if the current point is a local maximum
            if (data_y[i-1] < data_y[i]) and (data_y[i] > data_y[i+1]):
                position[j] = i
                j += 1

    # Return an array of the indices where the extrema occur
    return position[:j]

# -----------------------------------------------------------------------------------
def LULU(input_array, lengthX, check=False):
    '''
    Lower - Upper selection of length duration

    INPUT:
    INPUT_ARRAY: 1D float array
    LENGTHX: The length to test
    CHECK: True to display the grpahs

    OUTPUT:
    LX, UX

    History; Original idea from P. Teysseyre
            First version in  IDL by C. Briand, adapted for HF emission
            Translated in Python by ChatGPT 21/06/2025

    Use example
    input_array = np.random.rand(100)  # Exemple de tableau d'entrée
    lengthX = 5
    LULU(input_array, lengthX, check=True)
    '''
    npt = len(input_array)
    minxi = np.zeros(npt)
    maxxi = np.zeros(npt)
    LX = np.zeros(npt)
    UX = np.zeros(npt)

    # L Operator
    for i in range(lengthX):
        minxi[i] = np.min(input_array[0:i+1])
    for i in range(lengthX, npt):
        minxi[i] = np.min(input_array[i-lengthX:i+1])

    for i in range(npt - lengthX):
        LX[i] = np.max(minxi[i:i+lengthX+1])
    for i in range(npt - lengthX, npt):
        LX[i] = np.max(minxi[i:])

    # U Operator
    for i in range(npt - lengthX):
        maxxi[i] = np.max(input_array[i:i+lengthX+1])
    for i in range(npt - lengthX, npt):
        maxxi[i] = np.max(input_array[i:])

    for i in range(lengthX):
        UX[i] = np.min(maxxi[0:i+1])
    for i in range(lengthX, npt):
        UX[i] = np.min(maxxi[i-lengthX:i+1])

    # Plotting
    if check:
        plt.figure(figsize=(12, 6))

        plt.subplot(2, 1, 1)
        plt.plot(input_array, label='Input Array', linewidth=2, color='black')
        plt.plot(LX, label='Lower Bound (LX)', color='blue', linewidth=2)
        plt.title(f'L: Annihilates Upper for L <= {lengthX}')
        plt.legend()

        plt.subplot(2, 1, 2)
        plt.plot(input_array, label='Input Array', linewidth=2, color='black')
        plt.plot(UX, label='Upper Bound (UX)', color='red', linewidth=2)
        plt.title(f'U: Annihilates Lower for L <= {lengthX}')
        plt.legend()

        plt.tight_layout()
        plt.show()

    return LX, UX

# ------------------------------------------------------------------------------------------
def fpower_for_fit(Xin, A, compute_derivatives=False):
    """
    Fit adapted for frequency-dependence of EM-radio emission.
    G(x) = A0 * f^A1

    Parameters:
    Xin : array-like
        Input array.
    A : array-like
        Array of parameters for the fit.
    compute_derivatives : bool, optional
        If True, compute the partial derivatives (default is False).

    Returns:
    G : array-like
        Result of the fitting method.
    pder : list of array-like, optional
        Partial derivatives if compute_derivatives is True.

    HISTORY:
        Original version in IDL from C. Briand
        23/06/2025 Translated by mistral.ai
    """
    G = A[0] * Xin ** A[1]

    if compute_derivatives and len(A) >= 2:
        pder = [
            Xin ** A[1],
            A[0] * A[1] * Xin ** (A[1] - 1) * np.log(Xin)
        ]
        return G, pder
    else:
        return G

# ---------------------------------------------------------------------------
def gaussian_for_fit(Xin, *A, compute_derivatives=False):
    """
    Fitting method using a single normalized Gaussian.
    Bx = np.exp(-(Xin - A[1])**2 / (2*A[2]**2))
    F = A[0] * Bx + A[3]

    Parameters:
    Xin : array-like
        Input array.
    A : array-like - 3 coefficients 
        Array of parameters for the Gaussian.
    compute_derivatives : bool, optional
        If True, compute the partial derivatives (default is False).

    Returns:
    F : array-like
        Result of the fitting method.
    pder : list of array-like, optional
        Partial derivatives if compute_derivatives is True.

    HISTORY: Original version IDL from C. Briand
            23/06/2025 - Translated in Python by Mistral.ia

        # Example usage:
        Xin = np.linspace(0, 10, 100)  # Example input array
        A = [1.0, 5.0, 1.0, 0.0]  # Example parameters

        # Compute F without derivatives
        F = gaussian_for_fit(Xin, A)
        print("F:", F)

        # Compute F with derivatives
        F, pder = gaussian_for_fit(Xin, A, compute_derivatives=True)
        print("F:", F)
        print("Partial derivatives:", pder)
    """
    Bx = np.exp(-(Xin - A[1])**2 / (2*A[2]**2))
    F = A[0] * Bx + A[3]

    if compute_derivatives and len(A) >= 4:
        pder = [
            Bx,
            -A[0] * (Xin - A[1]) / (A[2]**2) * Bx,
            A[0] * (Xin - A[1])**2 / (A[2]**3) * Bx,
            0
        ]
        return F, pder
    else:
        return F

#-------------------------------------------------------------------------------------------
def smooth(y, box_pts):
        box = np.ones(box_pts)/box_pts
        y_smooth = np.convolve(y, box, mode='same')
        return y_smooth

#-------------------------------------------------------------------------------------------
def smoothing_method_choice(x,y,method_smooth=['SavGol',5,3],flag_check=0): # type: ignore
    '''
    Purpose: Proposes several smoothing methods:
    Possible choice
        "SimpleSmooh" --> A smooth over a box of size box_pts / One parameter: Box length for smoothing
        "Cubic"       --> Cubic Spline / No parameter
        "Spline": the LAM parameter : TBD: ne fonctionne pas encore correctement
        "SavGol" : Savitzky-Golay / Two parameters: Length_box & Poly_degree 

    Flag_check: Set to 1 to display the smoothing

    Default: SavGol Filtering and no display

    History: 24/06/2025: Original IDL version by C. Briand
                        Translated in Python by ChatGpt and check by C.Briand
    '''
    
    if method_smooth[0] == 'SimpleSmooth':
        box_pts = method_smooth[1]
        timeProf_filtered = smooth(y,box_pts)
        if flag_check==1:
            plt.plot(x,y,'.')
            plt.plot(x,timeProf_filtered,color='red')

    if method_smooth[0] == 'Cubic':
        from scipy.interpolate import UnivariateSpline
        timeProf_filtered= UnivariateSpline(x, y, k=3)
        if flag_check==1:
            plt.plot(x,y,'.')
            plt.plot(x,timeProf_filtered(x),'.',color='red')
        
    if method_smooth[0] == 'Spline':
        timeProf_filtered = make_smoothing_spline(x,y,lam=method_smooth[1])
        if flag_check==1:
            plt.plot(x,y,'.')
            plt.plot(x,timeProf_filtered(x),'.',color='red')

    if method_smooth[0] == 'SavGol':
        # Savitzky-Golay filter
        timeProf_filtered=savgol_filter(y,method_smooth[1],method_smooth[2] )
        if flag_check==1:
            plt.plot(x,y,'.',label='Original')
            plt.plot(x,timeProf_filtered,color='red',label='SavGol('+str(method_smooth[1])+','+str(method_smooth[2])+')')
            plt.legend()

    return timeProf_filtered

# ------------------------------------------------------------------------------------------
def spectrum_invfreq(spec, freq_input, ttime,check=False,color_map='Greys',red='Yes'):
    ''' 
    PURPOSE: Computes the spectrum in T- 1/F 
        If the density varies in 1/r^2 the T-1/F should display linear variation.
        Any deviation from a straight lines indicates that the density has a heliographic
        dependence not in 1/r^2
        cf. Cairns et al. 2014

    INPUTS:
        SPEC: 2D-array with the Time-Frequency (X,Y) spectrum; 
        FREQ_INPUT: The 1D array with the linear frequencies 
    
    OUTPUT:
        SPEC_INV_LINEAR: 2D-array with the Time-1/Frequency (X,Y) spectrum
        INV_FREQ_LINEAR: The 1/F  linear array
    
    KEYWORD: CHECK: True to display the original T-F & T-1/F spectrum
            COLOR_MAP: the color map for the final display. Default: Grey
            RED : Set to 'YES' to reduce the resolution for display (only). Otherwise use the full resolution
                Default: YES (usefull for NenuFAR's data)

    HISTORY: Original IDL version by C. Briand
            22/06/2025 - Translated in Python by ChatGpt and check by C.Briand 

    Example:
        spec = np.random.rand(100, 50)  # 
        freq_input = np.linspace(1, 100, 50)  
        spec_inv_linear, inv_freq_linear = spectrum_invfreq(spec, freq_input, check=True)
    '''
    
    # Computes the 1/f scale
    inv_freq = 1.0 / freq_input
    
    nbp = spec.shape
    
    # Sampling step for the new linear grid 
    dstep = (np.max(inv_freq) - np.min(inv_freq)) / nbp[1]
    
    # Generate the 1/F linear grid 
    inv_freq_linear = np.arange(nbp[1]) * dstep + np.min(inv_freq)
    
    # Interpolation of the original data to the new linear grid 
    spec_inv_linear = np.zeros_like(spec)
    
    for ind_time in range(nbp[0]):
        # Needs the frequency range to be in INCREASING order --> [::-1]
        interp_values = np.interp(inv_freq_linear, inv_freq[::-1], spec[ind_time, ::-1].ravel())#, kind='cubic', fill_value="extrapolate")
        spec_inv_linear[ind_time, :] = interp_values
        
        
    # Display when check is 1
    if check:
        if red == 'Yes':
            spec_ToDisplay = 10*np.log(spec[::5,::5]).astype(np.float32) # lower the resolution for faster display- Affect only the display
        else:
            spec_ToDisplay = 10*np.log(spec) # Full resolution - Affect only the display
        
        vmax = np.nanmedian(abs(spec_ToDisplay))+ 5*np.nanstd(spec_ToDisplay)
        vmin = np.nanmedian(spec_ToDisplay)- 5*np.nanstd(spec_ToDisplay)
        print(vmin,vmax)
        if vmin <0:
            vmin = 0
       
        fig = plt.figure(figsize=(10,6))
        ax1 = fig.add_subplot(211)
        # Original spectrum
        
        spec1 = ax1.imshow(spec_ToDisplay.T, aspect='auto', origin='lower', cmap=color_map,vmin = vmin,vmax=vmax,extent=[np.min(ttime),np.max(ttime),np.min(freq_input),np.max(freq_input)] )
        fig.colorbar(spec1, ax=ax1,label='dB')
        ax1.set_title('Original Spectrum')
        ax1.set_xlabel('Time (UT)')
        ax1.set_ylabel('Frequency (MHz)')
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S')) 
        ax1.xaxis.set_major_locator(MaxNLocator(5))

        #  1/f spectrum
        ax2 = fig.add_subplot(212)
        if red == 'Yes':
            spec_inv_ToDisplay=10*np.log(spec_inv_linear[::5,::5]).astype(np.float32)
        else:
            spec_inv_ToDisplay=10*np.log(spec_inv_linear)
       
        
        spec2 = ax2.imshow(spec_inv_ToDisplay.T, aspect='auto', origin='upper', cmap=color_map,vmin = vmin,vmax=vmax,extent=[np.min(ttime),np.max(ttime),np.max(inv_freq_linear), np.min(inv_freq_linear)])
        fig.colorbar(spec2, ax=ax2,label='dB')
        ax2.set_title('Interpolated Spectrum  (1/f)')
        ax2.set_xlabel('Time (UT)')
        ax2.set_ylabel('Frequency (MHz$^{-1}$)')
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S')) 
        ax2.xaxis.set_major_locator(MaxNLocator(5))
        
        fig.canvas.header_visible = False
        plt.tight_layout()
        plt.show()

    return spec_inv_linear, inv_freq_linear

#----------------------------------------------------------------------------
def time_freq_profile(time_decimal,frequency,data,Fmin,Fmax,Tmin,Tmax):
    '''
    Computes time profiles (over the frequency range Fmin, Fmax) and the frequency profile
    (over the time range Tmin, Tmax)
    
    Inputs:
        TIME_DECIMAL: 1D array with the JD time in hour (cf. datetime_to_decimal_hours for a conversion)
        FREQUENCY   : 1D array with the frequency axis 
        DATA        : 2D (T,F) Array 
        FMIN/FMAX   : Float with Frequency min(max) to compute the time profile (in MHz, eg Fmin = 40)
        TMIN/TMAX   : String with the min(max) time to compute the frequency range (in HH:MM:SS, eg "10:07:00")
    
    Outputs:
        TIME_PROF   : 1D-time profile 
        FREQ_PROF   : 1D-Frequency profile 
    
    HISTORY: C. Briand - June 2025
    '''
    import numpy as np
   
    pos_F = np.where((frequency >= Fmin) & (frequency <= Fmax))[0]
    #print(f"Fmin {Fmin} / Fmax {Fmax} / pos_F {frequency[pos_F]}")
    Tmin_dec = int(Tmin[:2])+int(Tmin[3:5])/60+int(Tmin[6:8])/3600
    Tmax_dec = int(Tmax[:2])+int(Tmax[3:5])/60+int(Tmax[6:8])/3600
    
    pos_T = np.where((time_decimal >= Tmin_dec) & (time_decimal<= Tmax_dec))[0]
    #print(f"Tmin {Tmin} / Tmax {Tmax} / pos_T {time_decimal[pos_T]}")
    time_prof =  np.nanmean(np.squeeze(data[:,pos_F]),axis=1)
    freq_prof  = np.nanmean(np.squeeze(data[pos_T,:]),axis=0) 

    return time_prof,freq_prof

#-----------------------------------------------------------------------------------
def read_altaz_v2(path):
    ''' 
    Reads the Sun coordinates from the altazB files.

    History: Written in IDL by C. Briand - 07/2024
            Translated in Python by Mistral AI - 09/2025
    '''
    import numpy as np
    import os

    # Split the path
    res = path.split('/')
    path_pos = '/' + res[0] + '/nenufar/' + '/'.join(res[2:]) + '/'
    fname_pos = res[-2] + '.altazB'

    azim = []
    elev = []
    the_time_azi = []
    the_date = ''

    with open(os.path.join(path_pos, fname_pos), 'r') as f:
        for line in f:
            line = line.strip()
            if line and line[0] != ';':
                tmp_pos = line.split()
                azim.append(float(tmp_pos[3]))
                elev.append(float(tmp_pos[4]))

                time_str = tmp_pos[0][11:19]
                hh, mm, ss = map(float, time_str.split(':'))
                the_time_azi.append(hh + mm/60 + ss/3600)

                the_date = tmp_pos[0][:10]

    return np.array(azim), np.array(elev), np.array(the_time_azi), the_date
# -----------------------------------------------------------------------------
def read_goes(the_date,resol='flx1s',check=0,make_plot=0,goes_number='18',):
    '''
    PURPOSE: Reads the GOES XRS data.
        Checks if the file exists in a given directory. If not, downloads the file from GOES servers.
        Relevant data files can be downloaded _[here](https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes16/l2/data/xrsf-l2-avg1m_science/2020/06/)_.
      To run this code, it may be necessary to update the filename version string (“v2-1-0”) to match available files.
      Other data links and information about EXIS data can be found  _[here](https://www.ngdc.noaa.gov/stp/satellite/goes-r.html)_

    INPUT: 
    - THE_DATE: string with the date - format 'YYYYMMDD'
    - RESOL: String with two possible values : 'avg1m', 'flx1s'. This last is the default. AVG1M: 1minute average; FLX1S: 1s resolution)

    OUTPUTS:
    - DATETIME0: 1D float array with the time, in hours. 0h at the begining of the day
    - FF: a structure with many variables. To get the X-flux : ff.variables['var_name[ii]'] with var_name = ["xrsa_flux", "xrsb_flux"]
        xrsb_flux contains the soft X-Ray data
    
    KEYWORDS:
    - goes_number: the number of the GOES satellite (18 by default)
    - CHECK: to print some information
    - make_plot: to display the soft and hard X-ray

    HISTORY: Original version from J. Machol (https://cires-stp.github.io/goesr-spwx-examples/examples/exis/xrs_example.html)
             Oct. 2025 - Adapted by C. Briand to handle errors
    '''
    __author__ = "jmachol, cbriand"
        
    num_vars = 2
    
    dir0 = os.path.expanduser("~/GOES/")
    file0 = "sci_xrsf-l2-"+resol+"_g"+goes_number+"_d"+the_date+"_v2-2-1.nc"	
    
    flag_error=1 # no error
    try:
    # Check wether the directory exist - otherwise creates it
        os.makedirs(os.path.expanduser(dir0), exist_ok=True)

    # Check wether the file exist - if not, download it
        file_path = os.path.expanduser(dir0 + file0)
        if not os.path.exists(file_path):
            print(f"File {file0} doesn't exist locally. Downloading...")

            # URL Construction
            url_path = f"https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes{goes_number}/l2/data/xrsf-l2-flx1s_science/{the_date[0:4]}/{the_date[4:6]}/"
            url = url_path + file0

            # File download
            try:
                r = requests.get(url, timeout=10)
                r.raise_for_status()  # Generate an error in case of failure (ex: 404, 500)
                with open(file_path, "wb") as f:
                    f.write(r.content)
                print(f"File {file0} successfully downloaded!")
            except RequestException as e:
                print(f"Error during download: {e}")
                flag_error = 0 # Download error detected
                datetime0=0
                ff=0
        else:
            print(f"The file {file0} already exists.")

    except Exception as e:
        print(f"Unknown error: {e}")
# -----
    if flag_error:
        #Open netcdf file for reading data
        ff = nc.Dataset(dir0 + file0)
        
        #Time conversion
        datetime0 = cftime.num2pydate(ff.variables["time"][:], ff["time"].units)
        platform = getattr(ff, "platform")
        if check:
            print("Filename:  ", file0)
            print("start time in file [{}]: {}".format(ff["time"].units, ff.variables["time"][0]))
            print("start and end times:", datetime0[0], datetime0[-1])
            #Print some variable names and values
            for ii in np.arange(num_vars):
                var = list(ff.variables.keys())[ii]
                val = ff.variables[var][:]
                print("{}[0]: {:8g}".format(var, val[0]))
        
            #Print a global attribute
            #icic
            print("satellite: ", platform)
            
            # Print all variable names
            print("\nAll variable names")
            print(list(ff.variables.keys()), "\n")
        
        var_name = ["xrsa_flux", "xrsb_flux"]
        if make_plot == 1:
            chan_color = ["mediumorchid", "green", "darkviolet", "indigo", "b",
                        "darkcyan", "greenyellow", "yellow", "gold", "orange",
                        "orangered", "darkred"][0:num_vars]
            plt.figure(0, figsize=[10, 7])
            for ii in range(num_vars):
                plt.plot(
                    datetime0[:],
                    ff.variables[var_name[ii]][:],
                    linewidth=1,
                    color=chan_color[ii],
                    label="{} {}".format(platform, var_name[ii]),
                )

            plt.ylim(1e-8)
            plt.yscale("log")
            plt.legend(loc="upper right", prop={"size": 12})
            plt.xlabel("Time [UT]")
            plt.ylabel("X-Ray Flux [{}]".format(ff[var_name[0]].units))
            plt.show()


    return datetime0,ff,flag_error
#-----------------------------------------------------------------------
def clear_button_handlers(button):
    button._click_handlers.callbacks.clear()

class FileSelector:
    ''' 
    02/2026: Use to select the file to analyse
    '''
    def __init__(self):
        #print("FileSelector instance created")

        self.selected_file_path = None
        self.result = {}

        self.options_year = [(str(y), str(y)) for y in range(2023, 2027)]
        self.options_month = [
            ('January', '01'), ('February', '02'), ('March', '03'),
            ('April', '04'), ('May', '05'), ('June', '06'),
            ('July', '07'), ('August', '08'), ('September', '09'),
            ('October', '10'), ('November', '11'), ('December', '12')
        ]

        self.dropdown_year = widgets.Dropdown(
            options=self.options_year,
            value='2025',
            description='Choose a year:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='250px')
        )

        self.dropdown_month = widgets.Dropdown(
            options=self.options_month,
            value='09',
            description='Choose a month:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='250px')
        )

        self.button_validate = widgets.Button(
            description='Validate',
            button_style='success',
            icon='check'
        )

        # Deux zones d'affichage distinctes
        self.output_validation = widgets.Output()
        self.output_selection = widgets.Output()

        self.dropdown_files = widgets.Dropdown(
            options=[],
            description='Select file:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='600px'),
            disabled=True
        )

        # Nettoyer les anciens handlers avant d'en attacher un nouveau
        clear_button_handlers(self.button_validate)
        self.button_validate.on_click(self.on_validate_clicked)

        # Même chose pour l'observateur sur dropdown_files
        # On enlève l'observateur s'il existe (en pratique, on s'assure que c'est attaché une seule fois)
        if hasattr(self, '_file_observer'):
            self.dropdown_files.unobserve(self._file_observer)
        self._file_observer = self.on_file_selected
        self.dropdown_files.observe(self._file_observer)

    def on_validate_clicked(self, b):
        self.button_validate.disabled = True
        with self.output_validation:
            clear_output(wait=True)
            year = self.dropdown_year.value
            month = self.dropdown_month.value
            self.result['year'] = year
            self.result['month'] = month
            print(f"Selection validated: Year={year}, Month={month}")

            path = f'/databf/nenufar-tf/LT11/{year}/{month}/'
            file_list = glob.glob(path + '*SUN*')

            if len(file_list) == 0:
                print("No observation for this month. Please select another period.")
                self.dropdown_files.options = []
                self.dropdown_files.disabled = True
            else:
                self.dropdown_files.options = [(f.split('/')[-1], f) for f in file_list]
                self.dropdown_files.disabled = False
                print(f"{len(file_list)} file(s) found. Please select one above.")
        self.button_validate.disabled = False

    def on_file_selected(self, change):
        if change['type'] == 'change' and change['name'] == 'value':
            self.selected_file_path = change['new']
            if self.selected_file_path:
                with self.output_selection:
                    clear_output(wait=True)
                    print(f"Selected file:\n{self.selected_file_path}")

    def display(self):
        self.output_validation.clear_output(wait=True)
        self.output_selection.clear_output(wait=True)
        display(widgets.VBox([
            widgets.HBox([self.dropdown_year, self.dropdown_month, self.button_validate]),
            self.dropdown_files,
            self.output_validation,
            self.output_selection
        ]))
# ---------------------------------------------------------------------------
def select_quiet_period(num_stokes, data_HR,
                        scale_factor,
                        time_decimal, ylim_min, ylim_max,
                        ttime_HR,
                        t_start, t_end,
                        f_start, f_end):
    """
    Displays a figure with a spectrogram and 4 sliders to select a time-frequency quiet period.

    Args:
        num_stokes (int): 0 for I, 1-3 for Q, U, V
        data_HR (np.ndarray): high resolution data, shape (4, ...)
        scale_factor (float): factor for vmax/vmin calculation
        time_decimal (np.ndarray): decimal time vector for x-axis
        ylim_min, ylim_max (float): frequency limits for y-axis
        ttime_HR (np.ndarray): UT time vector for secondary axis
        t_start, t_end (float): min/max time limits for sliders
        f_start, f_end (float): min/max frequency limits for sliders

    Returns:
        tuple: (x_min_slider, x_max_slider, y_min_slider, y_max_slider)
    """

    # Select the Stokes parameter
    if num_stokes == 0:
        the_stokes = np.squeeze(data_HR[num_stokes, ::20, ::20])
    elif 1 <= num_stokes <= 3:
        the_stokes = np.squeeze(np.abs(data_HR[num_stokes, ::20, ::20]))
    else:
        raise ValueError('num_stokes must be between 0 and 3 inclusive')

    plt.close('all')
    fig, ax1 = plt.subplots(figsize=(10, 5))

    vmax = (1 - scale_factor) * np.nanmax(10 * np.log10(the_stokes.T))
    vmin = (1 + scale_factor) * np.nanmin(10 * np.log10(the_stokes.T))

    im = ax1.imshow(
        10 * np.log10(the_stokes.T),
        origin='lower',
        aspect='auto',
        vmax=vmax,
        vmin=vmin,
        cmap="Blues",
        interpolation='none',
        extent=[np.min(time_decimal), np.max(time_decimal), ylim_min, ylim_max]
    )

    ax1.set_ylabel("Frequency (MHz)")
    ax1.set_xlabel("Time (decimal)")
    ax1.set_title("Limits")
    fig.colorbar(im, ax=ax1)

    ax2 = ax1.twiny()
    ax2.set_xlim(np.min(ttime_HR), np.max(ttime_HR))
    ax2.set_xlabel('Time (UT)')

    lines = []

    def update_plot(x_min, x_max, y_min, y_max):
        # Remove previous limit lines
        for line in lines:
            line.remove()
        lines.clear()
        # Draw vertical and horizontal limit lines
        line_x_min = ax1.axvline(x=x_min, color='r', linestyle='--', linewidth=2)
        line_x_max = ax1.axvline(x=x_max, color='r', linestyle='-.', linewidth=2)
        line_y_min = ax1.axhline(y=y_min, color='b', linestyle='--', linewidth=2)
        line_y_max = ax1.axhline(y=y_max, color='b', linestyle='-.', linewidth=2)
        lines.extend([line_x_min, line_x_max, line_y_min, line_y_max])

        # Update title with current limits
        ax1.set_title(f"Limits: X=[{x_min:.3f}, {x_max:.3f}], Y=[{y_min:.3f}, {y_max:.3f}]", fontsize=9)
        fig.canvas.draw_idle()
        fig.canvas.header_visible = False  

    # Create sliders for min/max time and frequency
    x_min_slider = FloatSlider(min=t_start, max=t_end, step=0.0001,
                              value=(t_start + t_end) / 2 - (t_end - t_start) / 10,
                              description="Min Time", readout_format='.5f')
    x_max_slider = FloatSlider(min=t_start, max=t_end, step=0.0001,
                              value=(t_start + t_end) / 2 + (t_end - t_start) / 10,
                              description="Max Time", readout_format='.5f')
    y_min_slider = FloatSlider(min=f_start, max=f_end, step=0.1,
                              value=(f_start + f_end) / 2 - (f_end - f_start) / 10,
                              description="Min Freq")
    y_max_slider = FloatSlider(min=f_start, max=f_end, step=0.1,
                              value=(f_start + f_end) / 2 + (f_end - f_start) / 10,
                              description="Max Freq")

    sliders = HBox([x_min_slider, x_max_slider, y_min_slider, y_max_slider])
    display(sliders)

    interactive_plot = interactive(
        update_plot,
        x_min=x_min_slider,
        x_max=x_max_slider,
        y_min=y_min_slider,
        y_max=y_max_slider
    )

    return x_min_slider, x_max_slider, y_min_slider, y_max_slider
# --------------------------------------------------------------------------
def process_background_removal(freq_prof, freq_HR, the_stokes, data_HR, num_stokes,
                                  time_decimal, Fmin_profile, Fmax_profile, Tmin, Tmax):
    """
    Interactive function to:
    - Determine the background using the LULU method,
    - Smooth the background with a Savitzky-Golay filter, to remove outliers
    - Divides the Stokes data by the background level. The data are thus normalized.
    
    Parameters:
    - freq_prof, freq_HR: frequency profiles
    - the_stokes, data_HR: Stokes data
    - num_stokes: index of the Stokes parameter to process
    - time_decimal, Fmin_profile, Fmax_profile, Tmin, Tmax: temporal and frequency parameters for the profile
    
    Returns:
    - BCG_final: smoothed background that will be subtracted from the data
    - the_stokes_withoutBG: Stokes data without background
    - new_time_prof, new_freq_prof: time-frequency profiles after background subtraction
    """

    BCG = None
    BCG_final = None

    def on_slider_change_LULU(slider_lulu):
        nonlocal BCG,num_stokes
        if num_stokes ==0:
            BCG = LULU(10*np.log10(freq_prof), slider_lulu, check=True)
        else:
            BCG = LULU(freq_prof, slider_lulu, check=True)
        #update_filter(200)  # Valeur initiale du lissage

    def update_filter(smooth_val):
        nonlocal BCG_final
        if BCG is None:
            print("Please select the size of the structure")
            return
        BCG_lulu = np.array(BCG)[0,:]
        BCG_final = signal.savgol_filter(BCG_lulu, smooth_val, 3, mode='mirror')

        # Plot des résultats
        plt.figure(figsize=(12, 6))
        plt.plot(freq_HR, BCG_lulu, '.', label='LULU Results')
        plt.plot(freq_HR, BCG_final, label='Selected Background')
        plt.xlabel('Frequency [kHz]')
        plt.ylabel('Log (AU)')
        plt.legend()
        plt.show()

    # Interlaced interactive Widgets 
    def on_filter_slider_change(smooth_val):
        update_filter(smooth_val)

    # First LULU slider
    interact(on_slider_change_LULU, slider_lulu=IntSlider(min=5, max=60, step=1, value=30, description='LengthX'))

    # Second slider for the smoothing
    interact(on_filter_slider_change, smooth_val=IntSlider(min=50, max=400, step=5, value=200, description='Smoothing value'))
 
    # Once BCG_final is defined, removes it from the data
    the_stokes_withoutBG = np.zeros((the_stokes.shape[0], the_stokes.shape[1]))

    if BCG_final is not None:
        num = int(BCG_final.shape[0])
        if (num % 2) == 0:
            ref_for_int = int(BCG_final.shape[0]/2)
        else:
            ref_for_int = int((BCG_final.shape[0]+1)/2)

        tmp = np.squeeze(data_HR[num_stokes,:,:])
        for j in range(tmp.shape[0]):
            if num_stokes ==0:
                the_stokes_withoutBG[j,:] = tmp[j,:] / 10**(BCG_final/10)  
            #   the_stokes_withoutBG[j,:] = tmp[j,:] - 10**(BCG_final/10)  
            else:
                the_stokes_withoutBG[j,:] = tmp[j,:] / BCG_final 
            #   the_stokes_withoutBG[j,:] = tmp[j,:] - BCG_final 

        new_time_prof, new_freq_prof = time_freq_profile(time_decimal, freq_HR, abs(the_stokes_withoutBG),
                                                             Fmin_profile, Fmax_profile, Tmin, Tmax)

        return BCG_final, the_stokes_withoutBG, new_time_prof, new_freq_prof
    else:
        print("BCG_final not define. Please use the sliders.")
        return None, None, None, None
# --------------------------------------------------------------------------
def optimal_grid(N):
    '''
      Defines the optimal number of rows and columns for multi-plots from
      the array N
      '''
    cols = math.ceil(math.sqrt(N))
    rows = math.ceil(N / cols)
    return rows, cols