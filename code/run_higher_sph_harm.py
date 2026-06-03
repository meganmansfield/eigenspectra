"""

"""
# coding: utf-8

# In[7]:


# Import functions
import numpy as np
import eigencurves
import os

from importlib import import_module


def run_lc_fit(datadict,planetparams,ordmin,ordmax,eigenmin,eigenmax,lcName='lcname',\
    saveDir='saveDir',plot=False,nonegs=True,verbose=False):
    """
    Run eigencurves fitting to retrieve a planet map
    
    Parameters:
    -----------
    norder: int
        Number of the spherical harmonic to fit
    usePath: str
        Path to the npz file for light curves
    afew: int
        How many eigencurves to fit for (if >=10, the best fitting algorithm will run and select the number of eigencurves for you)
    
    Outputs:
    -----------
    None: all data are saved to data/sph_harmonic_coefficients_full_samples
    """
    
    # if os.path.exists(firstfits) == False:
    #     assert os.path.exists(firstfits),"Error: could not locate directory {}".format(firstfits)

    if os.path.exists(saveDir) == False:
        os.makedirs(saveDir)
    outputNPZ='{}/spherearray.npz'.format(saveDir)
    # if isinstance(norder,list):
    #     if isinstance(afew,int):
    #         if afew>=16:
    #             outputNPZ = '{}/spherearray_deg_list_eigenfit.npz'.format(saveDir,norder)
    #         else:
    #             outputNPZ = '{}/spherearray_deg_list_eigen_{}.npz'.format(saveDir,norder,afew)
    #     else:
    #         outputNPZ = '{}/spherearray_deg_list.npz'.format(saveDir,norder)
    # else:
    #     if isinstance(afew,int):
    #         if afew>=16:
    #             outputNPZ = '{}/spherearray_deg_{}_eigenfit.npz'.format(saveDir,norder)
    #         else:
    #             outputNPZ = '{}/spherearray_deg_{}_eigen_{}.npz'.format(saveDir,norder,afew)
    #     else:
    #         outputNPZ = '{}/spherearray_deg_{}.npz'.format(saveDir,norder)
    
    if os.path.exists(outputNPZ):
        print("Found the previously-run file {}. Now exiting".format(outputNPZ))
        return
    else:
        print("No previous run found, so running nested sampling.")
        print("This can take a long time, especially for higher spherical harmonic orders")

        # ### Fit eigencurves to lightcurve
        # print("Fitting eigencurves now for order {}".format(norder))
        spherearray = eigencurves.eigencurves(datadict,planetparams,ordmin,ordmax,\
        eigenmin,eigenmax,saveDir,plot,nonegs,verbose)#_starry
        # spherearray is an array of wavelength x SH coefficents
    
        np.savez(outputNPZ,spherearray)
