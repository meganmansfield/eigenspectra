#Function to fit a map at each wavelength using Eigencurves

#THINGS THAT WILL BE UPDATED IN FUTURE VERSIONS:
#	1. Right now it just loads in a single file, and for the entire pipeline it will load in a file for each wavelength and run the fit for each wavelength
#	2. It will eventually output wavelengths in addition to the spherical harmonic coefficients
#	3. Right now it just selects a number of eigencurves to include. Will eventually optimize this from chi-squared.

#INPUTS:
#	Secondary eclipse light curves at each wavelength (csv for each wavelength)

#OUTPUTS:
#	Coefficients for each of the spherical harmonics
#from lightcurves_sh_starry import sh_lcs
from lightcurves_sh import sh_lcs
from pca_eig import princomp
import numpy as np 
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt 
import emcee
import spiderman as sp
from scipy.optimize import leastsq
# import multiprocessing as mp
import pdb
import eigenmaps
import dynesty
from dynesty import plotting as dyplot
import tracemalloc

tracemalloc.start()

def mpmodel(p,x,y,z,elc,escore,nparams,degree,ecoeff,wavelength,extent,nonegs):
	#Create model lightcurve and calculate residuals
	model = lightcurve_model(p,elc,escore,nparams)
	if nonegs:
		isnegative,minval = check_negative(degree,p,ecoeff,wavelength,extent)
		if isnegative:
			model = np.ones(np.shape(y))#*minval
	return np.array(y-model)

def lnlike(theta,x,y,yerr,elc,escore,nparams,degree,ecoeff,wavelength,extent,nonegs=True):
	#Create model lightcurve and calculate likelihood
	model = lightcurve_model(theta,elc,escore,nparams)
	if nonegs:
		isnegative,minval = check_negative(degree,theta,ecoeff,wavelength,extent)
		if isnegative:
			model = np.ones(np.shape(y))#*minval
			ln_likelihood = -np.inf
		else:
			resid=y-model
			chi2=np.sum((resid/yerr)**2)
			dof=np.shape(y)[0]-1.
			chi2red=chi2/dof
			ln_likelihood=-0.5*(np.sum((resid/yerr)**2 + np.log(2.0*np.pi*(yerr)**2)))
	else:
		resid=y-model
		chi2=np.sum((resid/yerr)**2)
		dof=np.shape(y)[0]-1.
		chi2red=chi2/dof
		ln_likelihood=-0.5*(np.sum((resid/yerr)**2 + np.log(2.0*np.pi*(yerr)**2)))
	return ln_likelihood

def ptform(u):
	x=np.array(u)

	#uniform prior c0 from 0-1 --> no change needed on term 0

	#uniform prior on fstar from 0.5-1.5
	x[1]+=0.5

	#uniform prior on all other terms from -1 to +1
	x[2:]=2.*x[2:]-1.

	return x

def lightcurve_model(p,elc,escore,nparams):
	#Compute light curve from model parameters
	model = p[0]*elc[0,:] + p[1]
	for ind in range(2,nparams):
		model = model + p[ind] * escore[ind-2,:]
	return model

def check_negative(degree,fitparams,ecoeff,wavelength,extent):
	#Check whether the resulting map has any negative values at a resolution of 100 x 100 grid points
	#Create spherical harmonic coefficients
	fcoeffs=np.zeros_like(ecoeff)
	for i in np.arange(np.shape(fitparams)[0]-2):
		fcoeffs[:,i] = fitparams[i+2]*ecoeff[:,i]

	sphericalcoeffs=np.zeros(int((degree)**2.))
	for j in range(0,len(fcoeffs)):
		for i in range(1,int((degree)**2.)):
			sphericalcoeffs[i] += np.real(fcoeffs.T[j,2*i-1]-fcoeffs.T[j,2*(i-1)])
	sphericalcoeffs[0] = fitparams[0]
	
	#Create 2D map
	londim = 32
	latdim = 16
	
	inputArr=np.zeros([1,sphericalcoeffs.shape[0]+1])
	inputArr[:,0] = wavelength
	inputArr[:,1:] = sphericalcoeffs.transpose()
	wavelengths, lats, lons, maps = eigenmaps.generate_maps(inputArr,N_lon=londim, N_lat=latdim)
	#gotta take extent into account
	visible = np.where((lons[0,:]>extent[0])&(lons[0,:]<extent[1]))[0]
	vismap = maps[0][:,visible]
	negbool = np.any(vismap<0.)
	minval = np.min(vismap)

	#Check if any of the samples have a super large imaginary component, in which case they should be discarded too
	checkreal=fcoeffs.T[j,2*i-1]-fcoeffs.T[j,2*(i-1)]
	if np.any(np.abs(np.imag(checkreal)) > 1e-10):  # e.g. 1e-10
		negbool = True

	return negbool,minval

def makeplot(degree,fitparams,ecoeff,planetparams,eclipsetimes,eclipsefluxes,eclipseerrors):
	#writing this function to easily make a plot to show how well the least squares fit is doing
	fcoeffs=np.zeros_like(ecoeff)
	for i in np.arange(np.shape(fitparams)[0]-2):
		fcoeffs[:,i] = fitparams[i+2]*ecoeff[:,i]

	sphericalcoeffs=np.zeros(int((degree)**2.))
	for j in range(0,len(fcoeffs)):
		for i in range(1,int((degree)**2.)):
			sphericalcoeffs[i] += np.real(fcoeffs.T[j,2*i-1]-fcoeffs.T[j,2*(i-1)])
	sphericalcoeffs[0] = fitparams[0]

	t0=planetparams['t0']
	per=planetparams['per']
	a_abs=planetparams['a_abs']
	inc=planetparams['inc']
	ecc=planetparams['ecc']
	planetw=planetparams['w']
	rprs=planetparams['rprs']
	ars=planetparams['ars']
	sparams0=sp.ModelParams(brightness_model='spherical')	#no offset model
	sparams0.nlayers=20

	sparams0.t0=t0				# Central time of PRIMARY transit [days]
	sparams0.per=per			# Period [days]
	sparams0.a_abs=a_abs			# The absolute value of the semi-major axis [AU]
	sparams0.inc=inc			# Inclination [degrees]
	sparams0.ecc=ecc			# Eccentricity
	sparams0.w=planetw			# Argument of periastron
	sparams0.rp=rprs				# Planet to star radius ratio
	sparams0.a=ars				# Semi-major axis scaled by stellar radius
	sparams0.p_u1=0.			# Planetary limb darkening parameter
	sparams0.p_u2=0.			# Planetary limb darkening parameter

	sparams0.degree=degree	#maximum harmonic degree
	sparams0.la0=0.
	sparams0.lo0=0.
	sparams0.sph=list(sphericalcoeffs)

	times=eclipsetimes
	templc=sparams0.lightcurve(times)

	sp.plot_square(sparams0)

	plt.figure()
	plt.plot(times,templc,color='r',zorder=1)
	plt.errorbar(eclipsetimes,eclipsefluxes,yerr=eclipseerrors,linestyle='none',color='k',zorder=0)
	# plt.show()
	plt.close('all')

	return templc

def eigencurves(dict,planetparams,ordmin=3,ordmax=6,eigenmin=2,eigenmax=6,\
	saveDir='saveDir',plot=False,nonegs=True,verbose=False):
	#unpack data dictionary
	# prof = cProfile.Profile()
	# prof.enable()
	waves=dict['wavelength (um)']
	times=dict['time (days)']
	fluxes=dict['flux (ppm)']	#2D array times, waves
	errors=dict['flux err (ppm)']

	#unpack parameters dictionary
	t0=planetparams['t0']
	per=planetparams['per']
	a_abs=planetparams['a_abs']
	inc=planetparams['inc']
	ecc=planetparams['ecc']
	planetw=planetparams['w']
	rprs=planetparams['rprs']
	ars=planetparams['ars']

	extent=np.zeros(2)
	extent[0]=(np.min(times)-t0)/per*2.*np.pi-np.pi/2.-np.pi
	extent[1]=(np.max(times)-t0)/per*2.*np.pi+np.pi/2.-np.pi
	
	#This file is going to be a 3D numpy array 
	## The shape is (nsamples,n parameters,n waves)
	## where nsamples is the number of posterior MCMC samples
	## n parameters is the number of parameters
	## and n waves is the number of wavelengths looped over
	bestfitoutput=[]
	
	if np.shape(fluxes)[0]==np.shape(waves)[0]:
		rows=True
	elif np.shape(fluxes)[0]==np.shape(times)[0]:
		rows=False
	else:
		assert (np.shape(fluxes)[0]==np.shape(times)[0]) | (np.shape(fluxes)[0]==np.shape(waves)[0]),"Flux array dimension must match wavelength and time arrays."

	ecoeffList, escoreList,elatentList = [], [], []
	eigencurvecoeffList = []

	biclist=np.zeros((np.shape(waves)[0],int(ordmax-ordmin+1),int(eigenmax-eigenmin+1)))
	bestcoefflist=np.zeros((np.shape(waves)[0],int(ordmax-ordmin+1),int(eigenmax-eigenmin+1),int(eigenmax+2)))
	degbest=np.zeros(np.shape(waves)[0])
	eigenbest=np.zeros(np.shape(waves)[0])

	for counter in np.arange(np.shape(waves)[0]):
		#initialize for later
		tbic=10**10.
		bestfitoutput.append([-1])
		ecoeffList.append([-1])
		escoreList.append([-1])
		elatentList.append([-1])
		eigencurvecoeffList.append([-1])

		wavelength=waves[counter] #wavelength this secondary eclipse is for
		waveround=np.round(wavelength,decimals=2)
		eclipsetimes=times	#in days
		if rows:
			if np.shape(waves)[0]==1:
				eclipsefluxes=fluxes*10.**-6.
				eclipseerrors=errors*10.**-6.
			else:
				eclipsefluxes=fluxes[counter,:]*10.**-6.
				eclipseerrors=errors[counter,:]*10.**-6.
		else:
			if np.shape(waves)[0]==1:
				eclipsefluxes=fluxes*10.**-6.
				eclipseerrors=errors*10.**-6.
			else:
				eclipsefluxes=fluxes[:,counter]*10.**-6.
				eclipseerrors=errors[:,counter]*10.**-6.

		for degnum in np.arange(ordmin,ordmax+1):
			for eigennum in np.arange(eigenmin,eigenmax+1):
				if verbose:
					print('')
					print('')
					print('Fitting for degree='+str(degnum)+', nparams='+str(eigennum))
				#	Calculate spherical harmonic maps using SPIDERMAN
				lc,t = sh_lcs(t0=t0,per=per,a_abs=a_abs,inc=inc,ecc=ecc,w=planetw,\
				rp=rprs,a=ars,ntimes=eclipsetimes,degree=degnum)
				# for i in range(16):
				# 	plt.figure()
				# 	plt.plot(t,lc[i,:])
				# 	plt.show()

				# just analyze time around secondary eclipse (from start to end of observations)
				starttime=np.min(eclipsetimes)
				endtime=np.max(eclipsetimes)
				ok=np.where((t>=starttime) & (t<=endtime))
				et = t[ok]
				elc=np.zeros((np.shape(lc)[0],np.shape(ok)[1]))
				for i in np.arange(np.shape(lc)[0]):
					elc[i,:] = lc[i,ok]

				#  PCA
				ecoeff,escore,elatent = princomp(elc[1:,:].T)
				escore=np.real(escore)

				nparams=int(eigennum+2)

				sampler=dynesty.NestedSampler(lnlike,ptform,nparams,\
					logl_args=(eclipsetimes,eclipsefluxes,eclipseerrors,elc,escore,nparams,\
					degnum,ecoeff,wavelength,extent,nonegs),sample='rwalk') #FINDME HERE
				sampler.run_nested()
				results=sampler.results

				if plot:
					tfig, taxes = dyplot.traceplot(results)
					tfig.savefig('{}/dynesty_trace_plot_wave_{}_deg_{}_eigen_{}.png'.format(saveDir,waveround,degnum,eigennum))
					plt.close('all')

					# Plot the 2-D marginalized posteriors.
					cfig, caxes = dyplot.cornerplot(results)
					cfig.savefig('{}/dynesty_corner_plot_wave_{}_deg_{}_eigen_{}.png'.format(saveDir,waveround,degnum,eigennum))
					plt.close('all')

				if verbose:
					print(results.summary())

				bestfit=np.zeros(nparams+1)
				bestcoeffs=results.samples[np.argmax(results.logl)]
				bestfit[1:]=bestcoeffs#results.samples[np.argmax(results.logl)]

				if verbose:
					print('Negative flux check: '+str(check_negative(degnum,bestfit[1:],ecoeff,wavelength,extent)))
				print('Fignum:'+str(plt.get_fignums()))
				resid=mpmodel(bestfit[1:],eclipsetimes,eclipsefluxes,eclipseerrors,elc,\
					np.array(escore),nparams,degnum,ecoeff,wavelength,extent,nonegs)
				chi2f=np.sum((resid//eclipseerrors)**2.)
				bestfit[0]=chi2f
				loglike=-0.5*(np.sum((resid//eclipseerrors)**2 + np.log(2.0*np.pi*(eclipseerrors)**2)))
				bicf=-2.*loglike + nparams*np.log(np.shape(eclipseerrors)[0])

				biclist[counter,degnum-ordmin,eigennum-eigenmin]=bicf
				bestcoefflist[counter,degnum-ordmin,eigennum-eigenmin,:nparams]=bestcoeffs

				if plot: #FINDME: NOTE FOR LATER THESE FIGURES DON'T SAVE ANYWHERE
					# translate coefficients
					fcoeffbest=np.zeros_like(ecoeff)
					for i in np.arange(np.shape(bestcoeffs)[0]-2):
						fcoeffbest[:,i] = bestcoeffs[i+2]*ecoeff[:,i]

					# how to go from coefficients to best fit map
					spheresbest=np.zeros(int((degnum)**2.))
					for j in range(0,len(fcoeffbest)):
						for i in range(1,int((degnum)**2.)):
							spheresbest[i] += np.real(fcoeffbest.T[j,2*i-1]-fcoeffbest.T[j,2*(i-1)])
					spheresbest[0] = bestcoeffs[0]#c0_best

					params0=sp.ModelParams(brightness_model='spherical')	#no offset model
					params0.nlayers=20

					params0.t0=t0				# Central time of PRIMARY transit [days]
					params0.per=per			# Period [days]
					params0.a_abs=a_abs			# The absolute value of the semi-major axis [AU]
					params0.inc=inc			# Inclination [degrees]
					params0.ecc=ecc			# Eccentricity
					params0.w=planetw			# Argument of periastron
					params0.rp=rprs				# Planet to star radius ratio
					params0.a=ars				# Semi-major axis scaled by stellar radius
					params0.p_u1=0.			# Planetary limb darkening parameter
					params0.p_u2=0.			# Planetary limb darkening parameter

					params0.degree=degnum	#maximum harmonic degree
					params0.la0=0.
					params0.lo0=0.
					params0.sph=list(spheresbest)

					times=eclipsetimes
					templc=params0.lightcurve(times)

					sp.plot_square(params0)

					plt.figure()
					plt.plot(times,templc,color='r',zorder=1)
					plt.errorbar(eclipsetimes,eclipsefluxes,yerr=eclipseerrors,linestyle='none',color='k',zorder=0)
					plt.savefig('test.png') #FINDME
					# plt.show()
					plt.close('all')

				if bicf<tbic:
					print("Testing: new best fit found for:"+str(degnum)+str(eigennum))
					# pdb.set_trace()
					tbic=bicf
					del bestfitoutput[-1]
					del ecoeffList[-1]
					del escoreList[-1]
					del elatentList[-1]
					del eigencurvecoeffList[-1]

					# translate coefficients
					fcoeffbest=np.zeros_like(ecoeff)
					for i in np.arange(np.shape(bestcoeffs)[0]-2):
						fcoeffbest[:,i] = bestcoeffs[i+2]*ecoeff[:,i]

					# how to go from coefficients to best fit map
					spheresbest=np.zeros(int((degnum)**2.))
					for j in range(0,len(fcoeffbest)):
						for i in range(1,int((degnum)**2.)):
							spheresbest[i] += np.real(fcoeffbest.T[j,2*i-1]-fcoeffbest.T[j,2*(i-1)])
					spheresbest[0] = bestcoeffs[0]#c0_best
					bestfitoutput.append(spheresbest)

					ecoeffList.append(ecoeff)
					escoreList.append(escore)
					eigencurvecoeffList.append(results.samples)
					elatentList.append(elatent)
					# pdb.set_trace()
				print('Fignum:'+str(plt.get_fignums()))
				snapshot = tracemalloc.take_snapshot()
				top_stats = snapshot.statistics("lineno")
				print("memory usage control:")

				for stat in top_stats[:10]:
					print(stat)

				top_stats = snapshot.statistics("traceback")
				print('traceback:')
				for stat in top_stats[:3]:
				    print(stat)
				    for line in stat.traceback.format():
				        print("   ", line)
		bestindex=np.unravel_index(biclist[counter].argmin(),biclist[counter].shape)
		bicbest=biclist[counter,bestindex[0],bestindex[1]]

		if verbose:
			print('Best degree='+str(ordmin+bestindex[0])+'; Best num eigencurves='+str(eigenmin+bestindex[1]))
		degbest[counter]=ordmin+bestindex[0]
		eigenbest[counter]=eigenmin+bestindex[1]

		if np.max(biclist)>100:
			vmax=100
		else:
			vmax=np.max(biclist)
		plt.figure()
		plt.imshow(biclist[counter]-np.min(biclist[counter]),extent=[eigenmin-0.5,eigenmax+0.5,ordmax+0.5,ordmin-0.5],vmax=vmax)
		plt.colorbar()
		plt.title('$\Delta$BIC, wave={}'.format(waveround))
		plt.xlabel('Number of Eigencurves')
		plt.ylabel('Degree')
		# plt.savefig(saveDir+'/delta_waveind_'+str(counter))
		plt.savefig('{}/BIC_wave_{}.png'.format(saveDir,waveround))
		# plt.show()
		plt.close('all')
	# prof.disable()
	# prof.print_stats()	
	
	finaldict={'wavelength (um)':waves,'BIC':biclist,'bestcoeffs':bestcoefflist,\
				'best fit degree':degbest,'N Params Used':eigenbest,\
				'best fit coefficients':bestfitoutput,\
				'ecoeffList': ecoeffList,'escoreList': escoreList,\
				'eigencurve coefficients':eigencurvecoeffList,\
				'elatentList':elatentList,\
				'best spheres':spheresbest,'degmin':ordmin,\
				'eigenmin':eigenmin} #'spherical coefficients':alltheoutput,
	return finaldict
