# /data/mustard/takafumi/code/casa-6.2.1-7-pipeline-2021.2.0.128/bin/casa --nologger –nogui -c "simalma_m51.py"


import os
# Set simalma to default parameters
default("simalma")
# Our project name will be "m51", and all simulation products will be placed in a subdirectory "m51/"
#os.system('curl https://casaguides.nrao.edu/images/3/3f/M51ha.fits.txt -f -o M51ha.fits')
tobs="3600s"
simalma(project=f"m51_large_{tobs}_30ls_x2",
    overwrite = True, # Model sky = Halpha image of M51 
    skymodel = "M51ha.fits", # Set model image parameters:
    indirection = "J2000 23h59m59.96s -34d59m59.50s",
    incell = "0.015arcsec",
    inbright = "0.0000333",
    incenter = "330.076GHz",
    inwidth = "50MHz",
    antennalist = ["alma.cycle8.3.cfg"],
    totaltime = tobs,
    pwv=0.6,
    mapsize = "0.1arcmin",
    image = False,
    dryrun = False)
