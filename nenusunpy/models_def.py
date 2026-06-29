__all__ = [
    "fromFreq_To_Distance",
    "fromDistance_toNe"
]

from sympy import symbols, nsolve
import numpy as np

# ------------------------------------------------------------------------
def fromFreq_To_Distance(Frequency,start_distance = 1.01,factor=1,model='Parker'):
    ''' 
    Convert observed frequency into density (cm-3) and distance to the Sun (in Solar Radius)
    Density models are expressed in cm-3

    INPUT: 
        Frequency: Float array with the frequency (in MHz)
        start_distance: the distance to start the model (float, Default: 1.01)
        Factor: Multiplicative factor for the density model
        model : String with the model to consider. Possible values: Parker, Leblanc, Allen, Saito (Default: Parker)

    OUTPUT: 
        density: The density (in cm^{-3}) from the frequency, interpreted as plasma frequency
        distance: list with the distance to the Sun (in solar radius) for the input-frequencies

    '''
    r = symbols('r') # R/R_sun
    if model == 'Parker':
        Ne_fromModel = factor*(1.39e6*r**(-2.3) + 2e8*r**(-6) +4.8e9*r**(-14))  #cm-3
    if model == 'Leblanc':
        Ne_fromModel = factor* (3.3e5 * r **(-2) + 4.1e6 * r **(-4) + 8e7 * r **(-6)) 
    if model == 'Baumbach-Allen':
        Ne_fromModel = factor*(2.99E8*r**(-16) + 1.55E8*r**(-6)) # (cm-3)
    if model == 'Saito':
        Ne_fromModel = factor*(1.36E6*r**(-2.14) +1.68E8*r**(6.13)) # (cm-3)
    if model == 'Newkirk':
        Ne_fromModel = factor*(4.2E4*10**(4.32/r))
    if model =='Alvarez':
        Ne_fromModel = factor*(2.75E6*(r-0.95)**(-2.28))

    #start_distance = 1.01
    distance =[]
    density = []
    # Interpret the frequency in density from the plasma frequency/ Frequency must be
    # provided in MHz. The densities are in cm-3
    
    density  = [(i*1E3/8.98)**2 for i in Frequency] # en cm-3 with frequencies in MHz

    for i in density:
        sol = nsolve(Ne_fromModel - i, r, start_distance)  
        distance.append(sol)
        
    return density,distance

#------------------------------------------------------------------------------------------
def fromDistance_toNe(factor=1,model='Parker'):
    ''' 
    Convert distance (Solar radii) to Ne (cm-3)
    
    INPUT: 
        Factor: Multiplicative factor for the density model
        model : String with the model to consider. Possible values: Parker, Leblanc, Allen
    OUTPUT:
        Ne_fromModel: Density en cm-3 from the chosen model
        distance    : distance from the Sun in solar radii unit
    '''
    distance = np.array([i/1000 for i in range(1000,2001)])

    if model == 'Parker':
        Ne_fromModel = factor*(1.39e6*distance**(-2.3) + 2e8*distance**(-6) +4.8e9*distance**(-14))  #cm-3
    if model == 'Leblanc':
        Ne_fromModel = factor*(3.3e5 * distance**(-2) + 4.1e6 * distance**(-4) + 8e7 * distance**(-6))
    if model == 'Baumbach-Allen':
        Ne_fromModel = factor*(2.99*distance**(-16) + 1.55*distance**(-6))*1E8 # (cm-3)
    if model == 'Saito':
        Ne_fromModel = factor*(10**{8.08}*distance**2 +10**(8.82)*distance**6+1.55E5*distance**16) # (cm-3)
    if model =='Alvarez':
        Ne_fromModel = factor*(2.75E6*(r-0.95)**(-2.28))
        
    return Ne_fromModel,distance
#---------------------------------------------------------------------------------------

    