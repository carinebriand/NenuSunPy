
'''
Main routines to determine the velocity beam from drift rate (Binarization, Hough transform, density models)
From radioTools & detectRadioBurst of Peijin Zhang
Adapted for NenuFAR. 
Provide a more easy access to different density models; increase the number
of model provided

__Author__="Carine Briand"
__Version__="1.0"
__credits__ = ["Peijin Zhang & Carine Briand"]
__Date__="12/2025"
__email__ = "carine.briand@obspm.fr"
'''
import numpy as np
import matplotlib.dates as mdates
#import scipy
from scipy import interpolate,optimize
from scipy.optimize import fsolve as fsolver 
from skimage.transform import probabilistic_hough_line

const_c = 2.998e10
R_S = 6.96e10         # the radius of the sun 
c   = 2.998e10        # speed of light
c_r = c/R_S           # Light velocity expressed in Solar radius/second

# ---------------------------------------------------------
def omega_pe_r(ne_r,r):
    # Plasma frequency density relationship - in rad/s for Ne in cm-3
    return 8.93e3* (ne_r(r))**(0.5) * 2 * np.pi
# ----------------------------------------------------------------------- 
def alvarez(r):
    #in cm-3
    return (2.75E6*(r-0.95)**(-2.28))
# ----------------------------------------------------------------------- 
def baumbach(r):
    #in cm-3
    return (2.99E8*r**(-16) + 1.55E8*r**(-6))

# ----------------------------------------------------------------------- 
def leblanc98(r):
    #in cm-3
    return (3.3e5* r**(-2.)+ 4.1e6 * r**(-4.)+8.0e7* r**(-6.))

# ----------------------------------------------------------------------- 
def parkerfit(r):
    #in cm-3
    h1=20.0/960.
    nc=3e11*np.exp(-(r-1.0e0)/h1)
    return (4.8e9/r**14. + 3e8/r**6.+1.39e6/r**2.3+nc)
# ----------------------------------------------------------------------- 
def saito77(r):
    #in cm-3
    return (1.36e6 * r**(-2.14) + 1.68e8 * r**(-6.13))

# ----------------------------------------------------------------------- 
def dndr_leblanc98(r):
    return (-2.*3.3e5* r**(-3.) -4.*4.1e6 * r**(-5.) -6.*8.0e7* r**(-7.))

# ----------------------------------------------------------------------- 
def newkirk(r):
    print('Newkirk')
    return (4.2e4*10. **(4.32/r))
    
# ----------------------------------------------------------------------- 
def f_Ne(N_e): 
    # Plasma frequency density relationship - in Hz for Ne in cm-3
    return 8.93e3 * (N_e)**(0.5)

# ----------------------------------------------------------------------- 
def Ne_f(f):
    # in cm-3 from f in Hz
    return (f/8.93e3)**2.0

# ----------------------------------------------------------------------- 
def freq_to_R(f_pe,ne_r = parkerfit):
    """
    Distance to the Sun for a given frequency (in Solar radius)
    f_pe : in Hz
    ne_r: the density model 
    Starting height for wave frequency f
    CB - 10/12/2025 - Change 1.1 for 1.05
    """
    func  = lambda R : f_pe - (omega_pe_r(ne_r,R)) /2/np.pi
    R_solution = fsolver(func, 1.05) # solve the R
    return R_solution # [R_s]

# ----------------------------------------------------------------------- 
def freq_to_R(f_pe, ne_r = parkerfit):
    """
    Starting height for wave frequency f
    CB - 10/12/2025 - Change 1.1 for 1.05
    """
    func  = lambda R : f_pe - (omega_pe_r(ne_r,R)) /2/np.pi
    R_solution = fsolver(func, 1.05) # solve the R
    
    return R_solution # [R_s]

# ----------------------------------------------------------------------- 
def R_to_freq(R, ne_r = parkerfit):
    """
    Wave frequency from R
    """
    return omega_pe_r(ne_r,R) /2/np.pi 
# ----------------------------------------------------------------------- 
def freq_drift_f_t(t,v,t0,dm = parkerfit ):
    # t0 is the time at 100MHz
    # t [s]
    # f [MHz]
    # v [c]
    r0 =  freq_to_R(100e6,dm)
    dt = (t-t0)
    dR = dt * v *  c_r
    R_new = r0+dR
    return  R_to_freq(R_new, ne_r = dm)/1e6

# ----------------------------------------------------------------------- 
def freq_drift_t_f(f,v,t0,dm = parkerfit):
    # t0 is the time at 100MHz
    # t [s]
    # f [MHz]
    # v [c]

    R_new =  freq_to_R(f*1e6, ne_r = dm)
    dt = (R_new- freq_to_R(100e6,dm))/(v*c_r)
    return t0+dt
# ----------------------------------------------------------------------- 
def idx_val_pos(f_fits, target):
    return np.abs(np.array(f_fits)-target).argmin()

# -----------------------------------------------------------------------        
def binarization(data_fits_new,N_order=4,peak_r=1.01):
    # with high order local-max method 
    bmap = np.ones_like(data_fits_new)
    N_pad = N_order
    local_max_arr = np.pad(data_fits_new,((N_pad,N_pad),(0,0)))
    for idx in range(N_pad-1):
        bmap=bmap* ((peak_r*local_max_arr[N_pad+idx+1:-N_pad+idx+1,:]<
                            local_max_arr[N_pad+idx:-N_pad+idx,:]) & 
                    (peak_r*local_max_arr[N_pad-idx-1:-N_pad-idx-1,:]<
                            local_max_arr[N_pad-idx:-N_pad-idx,:]) )
    return bmap

# ----------------------------------------------------------------------- 
def hough_detect(bmap,dyspec,threshold=50,line_gap=10,line_length=25,
            theta=np.linspace(np.pi/2-np.pi/8,np.pi/2-1/180*np.pi,300)):
    lines = probabilistic_hough_line(bmap, threshold=threshold,line_gap=line_gap,line_length=line_length,
                                 theta=theta)
    return lines

 # -----------------------------------------------------------------------    
norm = np.linalg.norm
def point_to_line_distance(p1,p2,p3):
    d = np.abs(norm(np.cross(p2-p1, p1-p3)))/norm(p2-p1)
    return d
# ----------------------------------------------------------------------- 
def point_to_point_distance(p1,p2):
    return norm(p1-p2)

# ----------------------------------------------------------------------- 
def line_grouping(lines,min_dist=3, threshmode=2): # pix
    """
    Parameters
    ----------
    lines : list
        list of lines detected by hough transform.
    min_dist : float, optional  # pix
        minimum distance between two lines to be grouped together.
    threshmode : int, optional
        DESCRIPTION. 1: only distance of point to line
                    2: distance of point to line and angle between lines
    """
    # group the detected lines into group in regard of events
    lines = sorted(lines, key=lambda i: (i[0][1]+i[1][1])/2)
    line_sets = [[lines[0]]]
    for idx,line in enumerate(lines[0:-1]):
        (A,B),(C,D) = np.array([lines[idx], lines[idx+1] ])

        # use the longer line as the reference
        l_AB = norm(A-B)
        l_CD = norm(C-D)
        if l_AB<l_CD:
            A,B,C,D = C,D,A,B
        
        # point to line distance
        Line_dist_thresh = np.min([point_to_line_distance(A,B,C),point_to_line_distance(A,B,D)])< min_dist
        Line_dist_thresh2 = np.min([point_to_line_distance(A,B,C),point_to_line_distance(A,B,D)])< min_dist*1.5

        # two lines segment not too far away
        Point_dist_thresh = np.min([point_to_point_distance(A,C),point_to_point_distance(A,D),
                                    point_to_point_distance(B,C),point_to_point_distance(B,D)])< np.max(
                                        [point_to_point_distance(A,B),point_to_point_distance(C,D)])
       
        if threshmode==1:
            final_thresh = Line_dist_thresh
        elif threshmode==2:
            final_thresh = Line_dist_thresh & Point_dist_thresh
        elif threshmode==3:
            if B[0]>C[0] and B[1]>C[1]:
                final_thresh = Line_dist_thresh2 & Point_dist_thresh

        if final_thresh:
            # the line join
            line_sets[len(line_sets)-1].append(lines[idx+1])
        else:
            # new set
            line_sets.append([lines[idx+1]])
    
    return line_sets


# ----------------------------------------------------------------------- 
def get_info_from_linegroup(line_sets,t_fits,f_fits,dm=parkerfit):
    # dm = density model
    # mapping from t and f to index of x and y
    
    # mapping from t and f to index of x and y
    t_idx_arr = np.arange(0, t_fits.shape[0])
    f_idx_arr = np.arange(0, f_fits.shape[0])
    
    t_interf = interpolate.interp1d(t_idx_arr, t_fits)
    f_interf = interpolate.interp1d(f_idx_arr, f_fits)
    
    v_beam = []
    f_range_burst = []
    t_range_burst = []
    model_curve_set = []
    t_set_arr_set = []
    f_set_arr_set = []
    t_set_arr = []
    f_set_arr = []
    t_model_arr = []
    f_model_arr = []

    for lines in line_sets:
        if len(lines)==1:
            continue
        try:
            x_set=[]
            y_set=[]
            for line in lines:
                x_set.append(line[0][1])
                x_set.append(line[1][1])
                y_set.append(line[0][0])
                y_set.append(line[1][0])

            t_set_arr = (t_interf(x_set) - np.min(t_fits))*3600
            f_set_arr = f_interf(y_set)
                        
            popt, pcov = optimize.curve_fit(lambda t, v, t0: freq_drift_f_t(t, v, t0,dm=dm),
                t_set_arr,f_set_arr,p0=(0.1, np.min(t_set_arr)),method="lm")
        
            t_model_arr  = np.linspace(freq_drift_t_f(np.min(f_set_arr),*popt) ,
                                       freq_drift_t_f(np.max(f_set_arr),*popt),50) 
            f_model_arr = freq_drift_f_t(t_model_arr,popt[0],popt[1])

            t_model_arr = t_model_arr/3600+np.min(t_fits)

            model_curve_set.append([t_model_arr,f_model_arr])
            t_range_burst.append( [freq_drift_t_f(np.min(f_set_arr),*popt)[0]/(3600)+np.min(t_fits) ,
                                   freq_drift_t_f(np.max(f_set_arr),*popt)[0]/(3600)+np.min(t_fits) ] )
            f_range_burst.append([np.min(f_set_arr),np.max(f_set_arr)])
            v_beam.append(popt[0])
            t_set_arr_set.append(t_set_arr)
            f_set_arr_set.append(f_set_arr)
        except:
            pass

    
    return (v_beam, f_range_burst, t_range_burst, model_curve_set,
            t_set_arr_set,f_set_arr_set,
           t_model_arr,f_model_arr)
# ----------------------------------------------------------------------- 
def append_into_json(old_json, v_beam, f_range_burst, t_range_burst):
    
    event_detail = []
    for idx,v_cur in enumerate(v_beam):
        event_detail.append({
            'v_beam':v_cur,
            'freq_range':((f_range_burst[idx])),
            'time_range':((t_range_burst[idx])),
            'str_time':mdates.num2date(t_range_burst[idx][0]).strftime("%H:%M:%S")})
    
    old_json['event']={
        'detection': True,
        'type':'III',
        'detail': event_detail}
    
    return old_json