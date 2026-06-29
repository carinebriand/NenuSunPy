
__all__ = [
    "calib_NDA_V1",
    "calib_NDA_v2"
]


import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from nenusunpy.reading_nancay import read_newroutine
from nenusunpy.reading_nancay import read_mefisto
import nenusunpy.sliders_def as sli
import glob

def calib_NDA_V1(mode, year, month, day, thres_calib = 8E9, pplot=False, check=False):
    """
    Calibrates the data from NewRoutine and Mefisto NDA modes. Data are
    finally expressed in Jansky
    Call the reading routines included in READING_NANCAY.PY

    Parameters:
    -----------
    mode : str
        'NR' for NewRoutine or 'MF' for Mefisto.
    year : str
        4-character string indicating the year (e.g., '1990').
    month : str
        2-character string indicating the month (e.g., '01' for January).
    day : str
        2-character string indicating the day (e.g., '01').
    thres_calib: Float with the amplitude threshold of the highest step

    pplot : bool, optional - If True, plots the final results.
    check : bool, optional - If True, plots intermediate results.

    Returns:
    --------
    calibrated_l_jy, calibrated_r_jy : 2D numpy arrays (Time/frquency)
        Calibrated dynamic spectra (left and right polarizations) in Jansky. 
    axe_time : 1D numpy array with time in hours.
    freq : 1D numpy array with the frequency axis in MHz.

    USAGE: 
    -----
    calibrated_l_jy, calibrated_r_jy, axe_time, freq = calib_NDA_v1('NR', '2025', '11', '05', pplot=True, check=False)
    
    AUTHORS: 
    -------
    IDL original versions: P. Zarka, L. & C. Briand - 2022
    11/2025: Translated in PYTHON through Mistral AI & Corrected by C. Briand 
    V1: Calibration factors depends on the polarization only
    """
    plt.close("all")
    # Define paths based on mode
    if mode == 'NR':
        path_general = '/databf/nda/NewRoutine/soleil/'
        path_donnee = f"{year}/{month}/"
        pattern = f"{path_general}{path_donnee}*{year[2:]}{month}{day}*.fits"
        filename = glob.glob(pattern)[0]
    if mode == 'MF':
        path_general = '/databf/nda/Mefisto/soleil/'
        path_donnee = f"{year}/{month}/"
        pattern = f"{path_general}{path_donnee}*{year[2:]}{month}{day}*.fits"
        filename = glob.glob(pattern)[0]
    if mode == 'TR': # Transit
        path_general = '/databf/nda/NewRoutine/transits/'
        path_donnee = f"{year}/"
        pattern = f"{path_general}{path_donnee}*{year[2:]}{month}{day}*.fits"
        print(pattern)
        filename = glob.glob(pattern)[0]

  
 
    print(f"Analyzing: {filename}")

    # Read data based on mode
    if mode == 'NR':
        lh, rh, nda_time, freq = read_newroutine(path_general, filename, pplot=False)
        resol = (nda_time[100]-nda_time[0])*3600/100 #0.5  # Resolution in seconds
        pos_freq=np.where((freq >=45) & (freq <=70))[0] # Avoid RFI
    if mode == 'MF':
        lh, rh, StokesI, StokesVI, nda_time, freq = read_mefisto(path_general, filename, pplot=False)
        resol = (nda_time[100]-nda_time[0])*3600/100 #0.1  # Resolution in seconds
    if mode == 'TR':
        lh, rh, nda_time, freq = read_newroutine(path_general, filename, pplot=False)
        resol = (nda_time[100]-nda_time[0])*3600/100 #0.5  # Resolution in seconds
        pos_freq=np.where((freq >=45) & (freq <=70))[0] # Avoid RFI

    print(f"Mode {mode}")
    print(f"Observing time: {nda_time.min()} / {nda_time.max()}")
    print(f"Resolution: {(nda_time[100]-nda_time[0])*3600/100}")
    # Determine calibration times
    #I . Calibration Phase
    #I.1 - Determine the Calibration Times

    # Calibration sequences consist in four steps of 10 seconds each: a complete calibration sequence lasts 40 seconds. 
    # The first step concerns very low intensities, which is usually difficult to distinguish from the background. 

    calib_duration = 9.2  # Duration of calibration in seconds
    skip_LastMinutes = 5*int(60/resol)
    axe_time = nda_time[:-skip_LastMinutes] # skip the last minutes, containing a longer calibration sequence
    Npt_PerStep = int(calib_duration / resol)
    
    network = 'LH'

    # Computes the time profile (averaged over the frequency range selected above)
    if mode == 'NR':
        if network == 'RH':
            mean_int = np.mean(rh[:-skip_LastMinutes, pos_freq], axis=1)  
        else:
            mean_int = np.mean(lh[:-skip_LastMinutes, pos_freq], axis=1)  
    else:
        if network == 'RH':
            mean_int = np.mean(rh[:-skip_LastMinutes,:], axis=1)
        else:
            mean_int = np.mean(lh[:-skip_LastMinutes,:], axis=1)
    # Plot intermediate results if check is True
    
    # Look for signal above the threshold (sets in the variable thres_calib). 
    # UU: indices of the last calibration step (all points)
    uu = np.where(mean_int >= thres_calib )[0] 
    
    if len(uu) > 0:
        tmp = uu-np.roll(uu,1)
        aa = uu[np.where(tmp >= 1)[0]]
        aa=np.append(aa,uu[0])
        aa = np.array(sorted(aa))
        pos_skip = np.where((aa-3*Npt_PerStep) <0)[0]
        
        if len(pos_skip >0):
            aa = np.delete(aa, pos_skip)
            print('skip the first calibration sequence, which is not complete')
        
        # ----
        # Large solar activity may hide the calibration step. Based on the periodicity
        # of the calibration, retain only those multiple of the first calibration
        
        integers = np.arange(0, 7)
        values = axe_time[aa]-axe_time[aa[0]]
        margin = 0.003

        for integer in integers:
            candidates = np.where((values >= integer) & (values < integer + margin) | ((values <= integer) & (values > integer - margin)))[0]
            if len(candidates) >0:
                if integer == 0:
                    retained_index = candidates[0]
                else:
                    retained_index=np.append(retained_index,candidates[0])
        
        # -----------
        index_calib = aa[retained_index]
       
        if check:
            plt.figure(figsize=(12,5))
            plt.plot(axe_time,mean_int,marker='.')
            plt.xlabel('Time (Hours)')
            plt.axhline(y=thres_calib, color='r', linestyle='--', label='Y = 23')
            for idx in index_calib:
                plt.axvline(x=axe_time[idx], color='b', linestyle='-.', alpha=0.5)
            plt.ylabel('Intensity (Bits)')
            plt.yscale('linear')
            plt.title(network)
            plt.show()

        # Plot intermediate results if check is True
        if check:
            pos_freq = np.round(len(freq)/2).astype(int)
            
            N = len(index_calib) 
            if N % 2 !=0:
                N=N+1
            
            fig, axes = plt.subplots( int(N/2), 2,figsize=(12, 7))
            axes = axes.flatten()
            for i,ind_calib in enumerate(range(len(index_calib))):
                ax = axes[i] 

                ax = axes[int(ind_calib)]
                ax.plot(axe_time[index_calib[ind_calib]-3*Npt_PerStep:index_calib[ind_calib]+Npt_PerStep-1],
                        rh[index_calib[ind_calib]-3*Npt_PerStep:index_calib[ind_calib]+Npt_PerStep-1,pos_freq],
                        label='RH')
                ax.plot(axe_time[index_calib[ind_calib]-3*Npt_PerStep:index_calib[ind_calib]+Npt_PerStep-1],
                        lh[index_calib[ind_calib]-3*Npt_PerStep:index_calib[ind_calib]+Npt_PerStep-1,pos_freq],
                        label='LH')
                ax.axvline(x=axe_time[index_calib[ind_calib]-3*Npt_PerStep], color='b', linestyle='-.', alpha=0.5)
                ax.axvline(x=axe_time[index_calib[ind_calib]+Npt_PerStep-1], color='b', linestyle='-.', alpha=0.5)
                ax.set_xlabel('Time (hours)')
                ax.set_ylabel('Intensity (Bits)')
            fig.suptitle('Example of calibration sequence (original)')
            
            if N != len(index_calib):
                axes[-1].axis('off')  # remove any unsued plot
            fig.canvas.header_visible = False
            plt.tight_layout()
            plt.show()

        # 1.2 Initialize calibration intensity array
        nb_calib = len(index_calib)
        int_bits_calib = np.zeros((4, nb_calib, 2))

        # Calculate mean intensity within each calibration sub-band of each calibration period
        for ind_calib in range(nb_calib):
            for ind_network in range(2):
                if ind_network == 0:
                    int_net = np.median(rh[index_calib[ind_calib]-3*Npt_PerStep:int(index_calib[ind_calib] + Npt_PerStep - 1),:],axis=1)
                else:
                    int_net = np.median(lh[index_calib[ind_calib]-3*Npt_PerStep:int(index_calib[ind_calib] + Npt_PerStep - 1),:],axis=1)

                for ind in range(4):
                    int_bits_calib[ind, ind_calib, ind_network] = np.mean(int_net[int(ind*Npt_PerStep):int((ind+1)*(Npt_PerStep-1))]) 

        # Convert to dB
        int_db_input = np.array([20.51, 30.51, 40.51, 50.51])  # Reference levels in dB
        coeff_calib = np.zeros((2, 2))

        # Fit calibration coefficients
        for ind_network in range(2):
            uu = np.array([
            np.median(int_bits_calib[0, :, ind_network]),
            np.median(int_bits_calib[1, :, ind_network]),
            np.median(int_bits_calib[2, :, ind_network]),
            np.median(int_bits_calib[3, :, ind_network])
            ])
            xx = np.log10(uu)
            coeff_calib[:, ind_network] = np.polyfit(xx, int_db_input, 1)
            print(f"Network {ind_network} / Coeff {coeff_calib} / XX {xx}")
        # Plot calibration coefficients if check is True
        if check:
            plt.figure(figsize=(10, 8))
            for ind_calib in range(4):
                plt.subplot(2, 2, int(ind_calib)+1)
                for ind_network in range(2):
                    plt.plot(np.log10(int_bits_calib[ind_calib, :, ind_network]),marker='+')
                    plt.axhline(y=xx[ind_calib])
                    #plt.axhline(y=coeff_calib[ind_calib,ind_network ])
                plt.title('SubCalib'+str(ind_calib))   
                plt.xlabel('Calibration Sequence #')
                plt.ylabel('BITS')
            plt.show()
            plt.tight_layout()

        # Apply (frequency independent) calibration - data are then in dB
        calibrated_r_db = coeff_calib[1, 0] + coeff_calib[0, 0] * np.log10(rh)
        calibrated_l_db = coeff_calib[1, 1] + coeff_calib[0, 1] * np.log10(lh)

        # Plot calibrated data if check is True
        if check:
            plt.figure(figsize=(12,6))
            plt.plot(nda_time[index_calib[0]-3*Npt_PerStep:int(index_calib[0]+Npt_PerStep-1)],
                    calibrated_l_db[index_calib[0]-3*Npt_PerStep:int(index_calib[0]+Npt_PerStep-1),pos_freq],
                    label='LH',marker='+')
            plt.plot(nda_time[index_calib[0]-3*Npt_PerStep:int(index_calib[0]+Npt_PerStep-1)],
                    calibrated_r_db[index_calib[0]-3*Npt_PerStep:int(index_calib[0]+Npt_PerStep-1),pos_freq],
                    label='RH')
            plt.xlabel('Time (hours)')
            plt.ylabel('Intensity (dB)')
            plt.legend()
            #fig.canvas.header_visible = False
            plt.title('Calibration sequence after calibration')
            plt.show()

        # Convert dB to Jansky
        T_ref = 290.0  # Ambient temperature in Kelvin
        calibrated_l_jy = np.zeros_like(calibrated_l_db)
        calibrated_r_jy = np.zeros_like(calibrated_r_db)

        for ind_freq in range(len(freq)):
            ae = 24.0 * (T_ref / freq[ind_freq])**2
            if ae > 3500.0:
                ae = 3500.0
            cjy = T_ref * (2 * 1.380649e-23) / ae / 1e-26  # Conversion factor to Jansky )

            calibrated_l_jy[:,ind_freq] = cjy * 10**(calibrated_l_db[:,ind_freq] / 10) # Jansky (1Jy = 1e-26 W/(m^2.Hz))
            calibrated_r_jy[:,ind_freq] = cjy * 10**(calibrated_r_db[:,ind_freq] / 10)

        # Plot final results if pplot is True
        if pplot:
            vmin = 1e-2 
            vmax = 10 # 1E5SFU
            fig, (ax1, ax2,ax3) = plt.subplots(3, 1, figsize=(12, 8),sharex=True,sharey=True)
            im1 = ax1.imshow(np.log(calibrated_l_jy.T/1E4) ,vmin=vmin,vmax=vmax,
                aspect='auto',extent=[nda_time.min(), nda_time.max(), freq.min(), freq.max()],
                cmap='viridis')
            ax1.set_title(f"Left Polarization {year}/{month}/{day} - {mode}")
            ax1.set_xlabel('Time (UT)')
            ax1.set_ylabel('Frequency (MHz)')
            fig.colorbar(im1, ax=ax1, label='log$_{10}$(SFU)')


            im2 = ax2.imshow(np.log(calibrated_r_jy.T/1E4),vmin=vmin,vmax=vmax,
                aspect='auto',extent=[nda_time.min(), nda_time.max(), freq.min(), freq.max()],
                cmap='viridis')
            ax2.set_title('Right Polarization')
            ax2.set_xlabel('Time (UT)')
            ax2.set_ylabel('Frequency (MHz)')
            fig.colorbar(im2, ax=ax2, label='log$_{10}$(SFU)')

            im3 = ax3.imshow(((calibrated_l_jy - calibrated_r_jy) /(calibrated_l_jy + calibrated_r_jy)).T,
                aspect='auto',extent=[nda_time.min(), nda_time.max(), freq.min(), freq.max()],
                cmap='seismic')
            ax3.set_title('(Left-Right)/(Left+Right)')
            ax3.set_xlabel('Time (UT)')
            ax3.set_ylabel('Frequency (MHz)')
            fig.colorbar(im3, ax=ax3, label='V/I')

            updating = False
        
            ax1.callbacks.connect('xlim_changed', lambda event: sli.on_xlims_change3axis(event, ax1, ax2, ax3,fig))
            ax1.callbacks.connect('ylim_changed', lambda event: sli.on_xlims_change3axis(event, ax1, ax2, ax3,fig))
            ax2.callbacks.connect('xlim_changed', lambda event: sli.on_xlims_change3axis(event, ax1, ax2, ax3,fig))
            ax2.callbacks.connect('ylim_changed', lambda event: sli.on_xlims_change3axis(event, ax1, ax2, ax3,fig))
            ax3.callbacks.connect('xlim_changed', lambda event: sli.on_xlims_change3axis(event, ax1, ax2, ax3,fig))
            ax3.callbacks.connect('ylim_changed', lambda event: sli.on_xlims_change3axis(event, ax1, ax2, ax3,fig))
            fig.canvas.header_visible = False
            plt.tight_layout()
            plt.show()
    else:
        print('No calibration sequence found. Return RAW data ')
        plt.figure(figsize=(12,5))
        plt.plot(axe_time,mean_int)
        plt.xlabel('Time (Hours)')
        plt.axhline(y=thres_calib, color='r', linestyle='--', label='Y = 23')
        
        plt.ylabel('Intensity (Bits)')
        plt.yscale('linear')
        plt.title(network)
        plt.show()

        calibrated_l_jy=lh
        calibrated_r_jy = rh

    return calibrated_l_jy, calibrated_r_jy, nda_time, freq
#-----------------------------------------------------------------------------------
def calib_NDA_v2(mode, year, month, day, pplot=False, check=False):
    """
    Calibrates the data chain after the antenna for NewRoutine or Mefisto.

    Parameters:
    -----------
    mode : str
        'NR' for NewRoutine or 'MF' for Mefisto.
    year : str
        4-character string indicating the year (e.g., '1990').
    month : str
        2-character string indicating the month (e.g., '01' for January).
    day : str
        2-character string indicating the day (e.g., '01').
    pplot : bool, optional
        If True, plots the final results.
    check : bool, optional
        If True, plots intermediate results.

    Returns:
    --------
    calibrated_g_jy2, calibrated_d_jy2 : 2D numpy arrays
        Calibrated dynamic spectra (left and right polarizations) in Jansky.
    axe_time : 1D numpy array
        Time axis in hours.
    freq : 1D numpy array
        Frequency axis in MHz.

    USAGE: 
    -----
    calibrated_g_jy2, calibrated_d_jy2, axe_time, freq = calib_complete_NR_v2('NR', 2025, 11, 5, pplot=True, check=False)
    
    
    AUTHORS: 
    -------
    IDL original versions: P. Zarka, L. & C. Briand - 2022
            Translated in PYTHON through Mistral AI - 11/2025
            V1: Calibration factors depends on the polarization only
            V2: Includes the frequency dependence of the calibration factors
    """
    plt.close("all")
    # Define paths based on mode
    if mode == 'NR':
        path_general = '/databf/nda/NewRoutine/soleil/'
    elif mode == 'MF':
        path_general = '/databf/nda/Mefisto/soleil/'
    else:
        raise ValueError("Invalid mode. Use 'NR' or 'MF'.")

    path_donnee = f"{year}/{month}/"

    # Determine filename based on mode
    if mode == 'NR':
        # Simulate file_search logic (adjust as needed)
        pattern = f"{path_general}{path_donnee}*{year[2:]}{month}{day}*.fits"
        filename = glob.glob(pattern)[0]
    elif mode == 'MF':
        filename = f"S{year[2:]}{month}{day}_Spectro.fits"

    print(f"Analyzing: {filename}")

    # Read data based on mode
    if mode == 'NR':
        lh, rh, axe_time, freq = read_newroutine(path_general, filename, pplot=True)
        seuil_calib = 8e9  # Threshold for calibration
    elif mode == 'MF':
        lh, rh, StokesI, StokesVI, axe_time, freq = read_mefisto(path_general, filename, pplot=False)
        #with fits.open(f"{path_general}{path_donnee}{filename}") as hdul:
        #   data_struct = hdul[1].data
        #    freq = data_struct['frq']
        #    data_struct = hdul[3].data
        #    rh = np.transpose(data_struct['data'][:, 0, :])  # RH polarization
        #    lh = np.transpose(data_struct['data'][:, 1, :])  # LH polarization
        #    jd = data_struct['jd']  # Julian dates
        seuil_calib = 1e9  # Threshold for calibration

    # Convert Julian dates to time axis in hours
    #caldat = Time(jd[0], format='jd', scale='utc')
    #hh, mm, ss = caldat.iso.split()[1].split(':')
    #axe_time = (jd - jd[0]) * 24 + (float(hh) + float(mm)/60 + float(ss)/3600)  # In hours

    # Determine calibration times
    
    #I . Calibration Phase
    #I.1 - Determine the Calibration Times

    # Calibrations consists in four steps of 10 seconds each. Thus a complete calibration sequence lasts 40 seconds. 
    # The first step concerns very low intensities, which is difficult to distinguish from the background. 
    # Use a dsec much greater than 40 seconds (e.g., 100 seconds).

    resol = 0.5  # Resolution in seconds
    duree_calib = 4 * 10  # Duration of calibration in seconds
    start_time = int(np.ceil(3 * 10 / resol)) # Starting index for calibration
    
    pos_freq=np.where((freq >=45) & (freq <=70))[0]
    # Calculate mean intensity
    if mode == 'NR':
        mean_int = np.mean(lh[:, pos_freq], axis=1)  # Avoid RFI
    else:
        mean_int = np.mean(lh, axis=1)

# Plot intermediate results if check is True
    if check:
        plt.figure()
        plt.plot(axe_time,mean_int)
        plt.xlabel('Time (Hours)')
        plt.ylabel('Intensity ')
        plt.title('LH')
        plt.show()

    # Calibrations correspond to the times when the average intensity of the image exceeds a threshold. 
    # This threshold was set for a calibration day. I assume that this value does not vary throughout a single day. 
    # This should be verified for different days.
  
    uu = np.where(mean_int[start_time:] >= seuil_calib)[0] + start_time
    aa = np.unique(uu[::10])  
    time_calib = aa - 3 * 10 / resol 
    #print('Time calib',type(time_calib))

    if time_calib[0]-3*10/resol < 0:
        time_calib[0] = 3*10/resol

    #rint(type(time_calib),time_calib[0]-3*10/resol,time_calib[0]+4*10/resol)
    # Plot intermediate results if check is True
    if check:
        plt.figure()
        plt.plot(axe_time[time_calib[0]-3*10/resol:time_calib[0]+4*10/resol],
                 rh[400, time_calib[0]-3*10/resol:time_calib[0]+4*10/resol],
                 label='RH')
        plt.plot(axe_time[time_calib[0]-3*10/resol:time_calib[0]+4*10/resol],
                 lh[400, time_calib[0]-3*10/resol:time_calib[0]+4*10/resol],
                 label='LH')
        plt.xlabel('Time (hours)')
        plt.ylabel('Intensity (dB)')
        plt.legend()
        plt.title('Calibration Check')
        plt.show()

    # 1.2 - Precisely Determine the Position of Each Calibration in a Calibration Sequence
    # During calibration periods, the flux in bits is constant within 2%.
    nb_calib = len(time_calib[0:5]) # suppress the last calibration of the day that last 20sec instead of 10

    if mode == 'NR':
        freq_min, freq_max = 29.5, 80.0
    elif mode == 'MF':
        freq_min, freq_max = 17.0, 30.0

    pp = np.where(freq >= freq_min)[0]
    pp2 = np.where(freq >= freq_max)[0]
    pos_freq_start, pos_freq_end = pp[0], pp2[0]

    # Initialize calibration intensity array
    int_bits_calib = np.zeros((4, nb_calib, 2, pos_freq_end - pos_freq_start + 1))

    # Calculate mean intensity for each calibration band
    for ind_calib in range(nb_calib):
        for ind_network in range(2):
            if ind_network == 0:
                int_net = rh[:, int(time_calib[ind_calib]):int(time_calib[ind_calib] + duree_calib/resol - 4)]
            else:
                int_net = lh[:, int(time_calib[ind_calib]):int(time_calib[ind_calib] + duree_calib/resol - 4)]

            for ind in range(4):
                int_bits_calib[ind, ind_calib, ind_network, :] = np.mean(
                    int_net[pos_freq_start:pos_freq_end+1, int(ind*20):int((ind+1)*19)], axis=1)

    # Convert to dB
    int_db_input = np.array([20.51, 30.51, 40.51, 50.51])  # Reference levels in dB
    coeff_calib = np.zeros((2, 2, pos_freq_end - pos_freq_start + 1))

    # Fit calibration coefficients
    for ind_freq in range(pos_freq_end - pos_freq_start + 1):
        for ind_network in range(2):
            uu = np.array([
                np.mean(int_bits_calib[0, :, ind_network, ind_freq]),
                np.mean(int_bits_calib[1, :, ind_network, ind_freq]),
                np.mean(int_bits_calib[2, :, ind_network, ind_freq]),
                np.mean(int_bits_calib[3, :, ind_network, ind_freq])
            ])
            xx = np.log10(uu)
            coeff_calib[:, ind_network, ind_freq] = np.polyfit(xx, int_db_input, 1)

    # Plot calibration coefficients if check is True
    if check:
        plt.figure(figsize=(10, 8))
        plt.subplot(2, 2, 1)
        plt.plot(freq[pos_freq_start:pos_freq_end+1], coeff_calib[0, 0, :])
        plt.title('RH - Coeff 0')
        plt.subplot(2, 2, 2)
        plt.plot(freq[pos_freq_start:pos_freq_end+1], coeff_calib[1, 0, :])
        plt.title('RH - Coeff 1')
        plt.subplot(2, 2, 3)
        plt.plot(freq[pos_freq_start:pos_freq_end+1], coeff_calib[0, 1, :])
        plt.title('LH - Coeff 0')
        plt.subplot(2, 2, 4)
        plt.plot(freq[pos_freq_start:pos_freq_end+1], coeff_calib[1, 1, :])
        plt.title('LH - Coeff 1')
        plt.tight_layout()
        plt.show()

    # Apply calibration
    calibrated_d_db = coeff_calib[0, 0] + coeff_calib[1, 0] * np.log10(rh)
    calibrated_g_db = coeff_calib[0, 1] + coeff_calib[1, 1] * np.log10(lh)

    # Plot calibrated data if check is True
    if check:
        plt.figure()
        plt.plot(axe_time[int(time_calib[0]-3*10/resol):int(time_calib[0]+4*10/resol)],
                 calibrated_g_db[400, int(time_calib[0]-3*10/resol):int(time_calib[0]+4*10/resol)],
                 label='LH')
        plt.plot(axe_time[int(time_calib[0]-3*10/resol):int(time_calib[0]+4*10/resol)],
                 calibrated_d_db[400, int(time_calib[0]-3*10/resol):int(time_calib[0]+4*10/resol)],
                 label='RH')
        plt.xlabel('Time (hours)')
        plt.ylabel('Intensity (dB)')
        plt.legend()
        plt.title('Calibrated Data Check')
        plt.show()

    # Convert dB to Jansky
    T_ref = 290.0  # Ambient temperature in Kelvin
    calibrated_g_jy = np.zeros_like(calibrated_g_db)
    calibrated_d_jy = np.zeros_like(calibrated_d_db)

    for ind_freq in range(len(freq)):
        ae = 24.0 * (T_ref / freq[ind_freq])**2
        if ae > 3500.0:
            ae = 3500.0
        cjy = T_ref * (2 * 1.380649e-23) / ae / 1e-26  # Conversion factor to Jansky

        calibrated_g_jy[ind_freq, :] = cjy * 10**(calibrated_g_db[ind_freq, :] / 10)
        calibrated_d_jy[ind_freq, :] = cjy * 10**(calibrated_d_db[ind_freq, :] / 10)

    # Transpose for time/frequency format
    calibrated_g_jy = np.transpose(calibrated_g_jy)
    calibrated_d_jy = np.transpose(calibrated_d_jy)

    # Plot final results if pplot is True
    if pplot:
        plt.figure(figsize=(12, 8))
        plt.subplot(1, 3, 1)
        plt.imshow(calibrated_g_jy[:, pos_freq_start:] / 1e4,
                   aspect='auto',
                   extent=[axe_time.min(), axe_time.max(), freq[pos_freq_start].min(), freq[pos_freq_start].max()],
                   cmap='viridis')
        plt.colorbar(label='SFU')
        plt.title('Left Polarization')
        plt.xlabel('Time (hours)')
        plt.ylabel('Frequency (MHz)')

        plt.subplot(1, 3, 2)
        plt.imshow(calibrated_d_jy[:, pos_freq_start:] / 1e4,
                   aspect='auto',
                   extent=[axe_time.min(), axe_time.max(), freq[pos_freq_start].min(), freq[pos_freq_start].max()],
                   cmap='viridis')
        plt.colorbar(label='SFU')
        plt.title('Right Polarization')
        plt.xlabel('Time (hours)')
        plt.ylabel('Frequency (MHz)')

        plt.subplot(1, 3, 3)
        plt.imshow(((calibrated_g_jy[:, pos_freq_start:] - calibrated_d_jy[:, pos_freq_start:]) /
                    (calibrated_g_jy[:, pos_freq_start:] + calibrated_d_jy[:, pos_freq_start:])) * 100,
                   aspect='auto',
                   extent=[axe_time.min(), axe_time.max(), freq[pos_freq_start].min(), freq[pos_freq_start].max()],
                   cmap='viridis')
        plt.colorbar(label='Polarization (%)')
        plt.title('(Left-Right)/(Left+Right)')
        plt.xlabel('Time (hours)')
        plt.ylabel('Frequency (MHz)')

        plt.tight_layout()
        plt.show()

    # Correct for instrumental frequency response
    nb_calib = 1
    tmp_freq = np.mean(calibrated_g_jy[int(time_calib[nb_calib]+100):int(time_calib[nb_calib+1]-100), :], axis=0)
    pos = np.where((freq > 50) & (freq < 55))[0]  # Central zone for intensity reference
    avg_freq_g = tmp_freq / np.mean(tmp_freq[pos])

    tmp_freq = np.mean(calibrated_d_jy[int(time_calib[0]+100):int(time_calib[1]-100), :], axis=0)
    avg_freq_d = tmp_freq / np.mean(tmp_freq[pos])

    calibrated_g_jy2 = calibrated_g_jy / avg_freq_g
    calibrated_d_jy2 = calibrated_d_jy / avg_freq_d

    return calibrated_g_jy2, calibrated_d_jy2, axe_time, freq

