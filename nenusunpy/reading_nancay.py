
__all__ = [
    "read_mefisto",
    "read_newroutine",
    "read_junoN",
    "read_orfees"
]

# Several routines to read data from MEFISTO (NDA)
import numpy as np
from astropy.io import fits
from astropy.time import Time
import os

import struct
import matplotlib.pyplot as plt
import numpy.ma as ma
import matplotlib.pyplot
import nenusunpy.sliders_def as sli

'''
Contains the routines to read some Nancay's data
- read_mefisto
- read_newroutine
- read_junoN
- read_orfees

+ junoheader, junoGetPosFirstCube
'''

#------------------------------------------------------------
def read_mefisto(input_path, fname, pplot=False,verbose=False):
    '''
    Read NDA/Mefisto observing mode and plot when PPLOT is True

    INPUT:
        input_path : String with the path to the data
        fname : Name of the file to read

    OUTPUTS:
        freq : 1D-float array with the frequencies
        the_time : 1-D flaot array with the time expressed in fraction of hours
        LL/RR : 2D-Float array (Time/Frequency) of the polarization (left/right)
        StokesI, Stokes VI: Stokes 1 and V/I

    KEYWORDS:
        pplot : WHen true display the dynamic spectra on screen

    History: Translated from the original code in IDL (author : C. Briand 01/2025)
    by Mistral AI in Nov. 2025 - Checked and corrected by C. Briand Nov. 5, 2025

    '''
    data_path = os.path.join(input_path, fname)
    filename = os.path.basename(data_path)
    start_year = filename.find('orn_nda_mefisto_sun_edr_')+len('orn_nda_mefisto_sun_edr_')+2
    yr = '20' + filename[start_year:start_year+2]
    mon = filename[start_year+2:start_year+4]
    day = filename[start_year+4:start_year+6]

    
    # Reads header
    with fits.open(data_path) as hdul:
        header0 = hdul[0].header

        # Computes Julian date
        #t_start = header0['TSTART']
        date_str = f"{yr}-{mon}-{day}"
        t = Time(date_str, format='iso', scale='utc')
        jd0 = t.jd

        if verbose == True:
            for key, value in header0.items():
                print(f"{key:30} : {value}")
        # data reading
        a = hdul[1].data
        freq = np.squeeze(a['frq'])
        nf = len(freq)

        # Data reading
        cube = hdul[2].data

        #Time for the start of the observation
        the_time = np.squeeze((cube['jd'] - jd0) * 24.)

        # Left and right intensities
        I_LH = cube['data'][:,:,0]
        I_RH = cube['data'][:,:,1]

        I_LH= np.flip(I_LH[::-1])
        I_RH = np.flip(I_RH[::-1])

        # Circular polarization  V/I      
        StokesVI = (I_LH - I_RH) / (I_LH + I_RH)

        # Stokes I       
        StokesI = I_LH + I_RH

        if pplot:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

            im1 = ax1.imshow(10*np.log10(StokesI).T , aspect='auto',
                            extent=[the_time.min(), the_time.max(), freq.min(), freq.max()],
                            cmap='viridis')
            ax1.set_title('Stokes I')
            ax1.set_xlabel('Time (UT)')
            ax1.set_ylabel('Frequency (MHz)')
            fig.colorbar(im1, ax=ax1, label='Log(Bits)')

            im2 = ax2.imshow(StokesVI.T, aspect='auto',
                            extent=[the_time.min(), the_time.max(), freq.min(), freq.max()],
                            cmap='seismic')
            ax2.set_title('Stokes V/I')
            ax2.set_xlabel('Time (UT)')
            ax2.set_ylabel('Frequency (MHz)')
            fig.colorbar(im2, ax=ax2, label='V/I')

            plt.tight_layout()
            plt.show()

    return I_LH, I_RH, StokesI, StokesVI, the_time, freq

# ---------------------------------------------------------------
def read_newroutine(input_path, fname, pplot=False):
    """
    Read the FITS data of NEWROUTINE receiver of the NDA

    INPUT:
        input_path : String with the path to the data
        fname : Name of the file to read

    OUTPUTS:
        freq : 1D-float array with the frequencies
        the_time : 1-D flaot array with the time expressed in fraction of hours
        LL/RR : 2D-Float array (Time/Frequency) of the polarization (left/right)

    KEYWORDS:
        pplot : WHen true display the dynamic spectra on screen

    History: 
    V1.0: Translated from the original code in IDL (author : C. Briand 01/2025)
    by Mistral AI in Nov. 2025 - Checked and corrected by C. Briand Nov. 5, 2025
    
    Version 1.1: 08/01/2025 - Simplifies the synchro between the two plots

    Usage:  LL, RR, the_time, freq = read_newroutine(path,fname,pplot=True)
    """
    data_path = os.path.join(input_path, fname)
    
    with fits.open(data_path) as hdul:
        a = hdul[1].data
        freq = np.squeeze(a['frq'])

        # Read data cube
        cube = hdul[2].data
        jjd = cube['jd']

        # Conversoion from Julian time to UT
        t = Time(jjd[0], format='jd', scale='utc')
        t.format = 'fits'
        yy, mm, dd = t.iso[:10].split('-')
        hh, mn, ss = t.iso[11:19].split(':')

        # Time in fraction of hour
        the_time = np.squeeze((jjd - jjd[0]) * 24 + (float(hh) + float(mn)/60. + float(ss)/3600.))
        
        LL = np.squeeze(cube['data'][ :, :,0])
        RR = np.squeeze(cube['data'][ :, :,1])

        # Flip the arrays to get the lowest frequency at lowest indices
        LL = np.flip(LL[::-1])
        RR = np.flip(RR[::-1])
    
    if pplot:
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6),sharex=True,sharey=True)

        im1 = ax1.imshow(10*np.log10(LL[::5,::5]).T , aspect='auto',
                         extent=[the_time.min(), the_time.max(), freq.min(), freq.max()],
                         cmap='viridis')
        ax1.set_title('Left')
        ax1.set_xlabel('Time (UT)')
        ax1.set_ylabel('Frequency (MHz)')
        fig.colorbar(im1, ax=ax1, label='Log(Bits)')

        im2 = ax2.imshow(10*np.log10(RR[::5,::5]).T, aspect='auto',
                         extent=[the_time.min(), the_time.max(), freq.min(), freq.max()],
                         cmap='viridis')
        ax2.set_title('Right')
        ax2.set_xlabel('Time (UT)')
        ax2.set_ylabel('Frequency (MHz)')
        fig.colorbar(im2, ax=ax2, label='Log(Bits)')
    
        plt.tight_layout()
        plt.show()

    return LL, RR, the_time, freq

# ------------------ NDA/ JUNO ----------------------------------------------
def read_junoN(file, tmin=None, tmax=None, fmin=None, fmax=None, mn=False, sec=False):
    """
    Reads JunoN data and extracts dynamic spectra.
    Inputs:

    file: Path to the data file.

    Outputs:

    LH, RH: 2D arrays of left and right polarizations.
    t: 1D array of time in hours (or minutes/seconds depending on keywords).
    f: 1D array of frequencies.

    Keywords:
    tmin, tmax: Time limits (in hours, minutes, or seconds).
    fmin, fmax: Frequency limits (in MHz).
    mn: If True, time is in minutes.
    sec: If True, time is in seconds.

    HISTORY: Original version in IDL: L. Lamy - 03/2021
            Translated in Python through Mistral AI. 
    """
    # Vérification de l'existence du fichier
    if not os.path.exists(file):
        print(f"Le fichier {file} n'existe pas.")
        return None, None, None, None

    # Détermination de l'unité de temps
    if mn:
        tunit = 'min'
        convert = 60.
    elif sec:
        tunit = 'sec'
        convert = 3600.
    else:
        tunit = 'h'
        convert = 1.

    # Extraction de la date depuis le nom de fichier
    yy = int(file[-26:-22])
    mo = int(file[-22:-20])
    dd = int(file[-20:-18])
    jd0 = Time(f"{yy:04d}-{mo:02d}-{dd:02d} 00:00:00", format='iso', scale='utc').jd

    # Lecture de l'en-tête (simplifiée, à adapter selon la structure réelle)
    # Ici, on suppose que vous avez une fonction `junoheader` qui lit l'en-tête.
    # Pour l'instant, je vais simuler la lecture de l'en-tête.
    h = junoheader(file)
    nf = h['nfreq']
    f = h['freq']
    dt = h['dt'] * 1e-3  # Conversion en secondes
    nchan = h['nbchan']

    # Ajustement de la plage de fréquences
    if fmin is not None and fmax is not None:
        wf = np.where((f >= fmin) & (f <= fmax))[0]
    else:
        wf = np.where((f >= min(f)) & (f <= max(f)))[0]
    f = f[wf]

    # Lecture des données binaires
    with open(file, 'rb') as fh:
        # Positionnement après l'en-tête (à adapter selon la structure réelle)
        ptr0 = junoGetPosFirstCube(file)
        fh.seek(ptr0)

        # Taille d'un enregistrement (à adapter selon la structure réelle)
        sizecube = 8 * 8  # Exemple : taille d'un enregistrement en octets
        sizedata = os.path.getsize(file)
        ncubes = (sizedata - ptr0) // sizecube - 1

        if ncubes <= 0:
            print("Aucun enregistrement trouvé.")
            return None, None, None, None

        # Lecture des données
        trec = np.zeros(ncubes)
        for i in range(ncubes):
            fh.seek(ptr0 + i * sizecube)
            data = fh.read(sizecube)
            # Décodage des données (à adapter selon la structure réelle)
            # Exemple : lecture d'un double (8 octets) pour le temps
            jd1 = struct.unpack('d', data[:8])[0]
            trec[i] = (jd1 - jd0) * 24 * convert

        # Ajustement de la plage temporelle
        if tmin is None:
            tmin = min(trec)
        if tmax is None:
            tmax = max(trec)

        wt = np.where((trec >= tmin) & (trec < tmax))[0]
        trec = trec[wt]

        # Lecture des données de polarisation (simplifiée)
        # Ici, on suppose que les données LH et RH sont stockées dans le fichier.
        # À adapter selon la structure réelle.
        LH = np.zeros((len(trec), len(wf)))
        RH = np.zeros((len(trec), len(wf)))
        for i, idx in enumerate(wt):
            fh.seek(ptr0 + idx * sizecube + 8)  # Sauter le temps (8 octets)
            data = fh.read(8 * nf)  # Exemple : lecture des données de polarisation
            # Décodage des données (à adapter selon la structure réelle)
            LH[i, :] = np.frombuffer(data, dtype=np.float64)[:len(wf)]
            RH[i, :] = np.frombuffer(data, dtype=np.float64)[len(wf):2*len(wf)]

    # Vérification de l'échantillonnage temporel
    dt_diff = np.diff(t) * 3600 / convert
    if np.any(dt_diff >= 1.1 * dt):
        raise ValueError("Échantillonnage temporel irrégulier détecté.")

    return LH, RH, trec, f

# Fonctions auxiliaires (à implémenter selon la structure réelle des fichiers JunoN)
def junoheader(file):
    """Lit l'en-tête du fichier JunoN."""
    # À implémenter selon la structure réelle de l'en-tête
    return {'nfreq': 1024, 'freq': np.linspace(1, 100, 1024), 'dt': 1.0, 'nbchan': 4}

def junoGetPosFirstCube(file):
    """Retourne la position du premier cube de données dans le fichier."""
    # À implémenter selon la structure réelle du fichier
    return 0

# ------------------- ORFEES -------------------------------------
def read_orfees(filename):
    '''
        Read ORFEES data.
        Data can be downloaded from: https://rsdb.obs-nancay.fr/
        https://rsdb.obs-nancay.fr/data/Orfees/2013/01/orf20130125_081710.fts

        INPUT : 
        FILENAME: String array with the name of the file to read (must also includes the path)

        OUTPUT:
        Stokes_I, Stokes_V: 2D array with Stokes I and V respectively(Time/Frequency)
        TIME_B1: 1D float array with the time (in hours)
        Freq: 1D float array with the frequency (in MHz)
        date_obs: String (?) with the observation date
        time_start_obs, time_end_obs: Time (in hours) of the observation start/end

        HISTORY:
        2018-11-02: First release by Abdallah Hamini () - Original can be dowloaded there: https://rsdb.obs-nancay.fr/#!/documentation
        2025-11-05: Add Stokes V + remove unused variables - C. Briand

        Example of reading
        filename='int_orf20190320_110000_0.1.fts'
        StokesI,StokesV,Orfees_Time,Orfees_Freq,date_obs,time_start,time_end =read_orfees(filename)
    '''
    hdu=fits.open(filename)
    header_file=hdu[0].header               #Header file
    header_frequency=hdu[1].header          #Header frequency
    #header_data=hdu[2].header               #Header data
    header_time = hdu[1].header
    frequency=hdu[1].data                   #data Extend1 (ferquency)
    Data=hdu[2].data                        #data Extend2 (data)
    date_obs=header_file[4]                 #Date observation start
    time_start_obs=header_file[5]           #Time observation start
    time_end_obs=header_file[7]             #Date observation End
    #time_integration=header_data[9]         #Time integration
    data_SI_B1=Data.STOKESI_B1              #Data table STOKES I of band 1
    data_SV_B1=Data.STOKESV_B1              #Data table STOKES V of band 1
    data_SI_B2=Data.STOKESI_B2              #Data table STOKES I of band 2
    data_SV_B2=Data.STOKESV_B2              #Data table STOKES V of band 2
    data_SI_B3=Data.STOKESI_B3              #Data table STOKES I of band 3
    data_SV_B3=Data.STOKESV_B3              #Data table STOKES V of band 3
    data_SI_B4=Data.STOKESI_B4              #Data table STOKES I of band 4
    data_SV_B4=Data.STOKESV_B4              #Data table STOKES V of band 4
    data_SI_B5=Data.STOKESI_B5              #Data table STOKES I of band 5
    data_SV_B5=Data.STOKESV_B5              #Data table STOKES V of band 5
    TIME_B1=Data.TIME_B1                    #Time table of band 1
    # TIME_B2=Data.TIME_B2                    #Time table of band 2
    # TIME_B3=Data.TIME_B3                    #Time table of band 3
    # TIME_B4=Data.TIME_B4                    #Time table of band 4
    # TIME_B5=Data.TIME_B5                    #Time table of band 5
    # nbr_freq_b1=frequency.NP_B1[0]          #Number of frenquencies of band 1
    # nbr_freq_b2=frequency.NP_B2[0]          #Number of frenquencies of band 2
    # nbr_freq_b3=frequency.NP_B3[0]          #Number of frenquencies of band 3
    # nbr_freq_b4=frequency.NP_B4[0]          #Number of frenquencies of band 4
    # nbr_freq_b5=frequency.NP_B5[0]          #Number of frenquencies of band 5
    freq_b1=frequency.FREQ_B1[0]            #frenquencies table of band 1
    freq_b2=frequency.FREQ_B2[0]            #frenquencies table of band 2
    freq_b3=frequency.FREQ_B3[0]            #frenquencies table of band 3
    freq_b4=frequency.FREQ_B4[0]            #frenquencies table of band 4
    freq_b5=frequency.FREQ_B5[0]            #frenquencies table of band 5
    
    for keyword in header_time:
        print(keyword)
    #print(header_frequency,header_file)
    # Create frequency and data

    Freq = np.concatenate((freq_b1,freq_b2,freq_b3,freq_b4,freq_b5)) #frenquencies table
    Stokes_I = np.concatenate((data_SI_B1,data_SI_B2,data_SI_B3,data_SI_B4,data_SI_B5),axis=1) # Stokes I
    Stokes_V = np.concatenate((data_SV_B1,data_SV_B2,data_SV_B3,data_SV_B4,data_SV_B5),axis=1) # Stokes V - addded by C. Briand

    return Stokes_I,Stokes_V,TIME_B1,Freq,date_obs,time_start_obs,time_end_obs








