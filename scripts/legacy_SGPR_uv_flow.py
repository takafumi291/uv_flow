# %%
# This run uvflow to learn simulated data for m51
# real and imaginary parts separately

import os
import argparse
from pyuvdata import UVData
import numpy as np
import gpflow
import tensorflow as tf
import pickle
import robustgp
import gc

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="train gaussian process for simulated m51 data (real/imag parts independently)")

    parser.add_argument("--kernel", type=str , default='RBF',
      help="Matern12/Matern32/Matern52/RBF")
    parser.add_argument("--n_inducing", type=int, default=200,
      help="number of inducing variables")
    parser.add_argument("--imag_or_real", type=str, default='real',
      help="imaginary part of real part to learn")

    args = parser.parse_args()

# %%
n_sample = None
n_inducing = args.n_inducing
kernel = args.kernel
data2learn = args.imag_or_real

kernelmap = {'Matern12': gpflow.kernels.Matern12(), 'Matern32': gpflow.kernels.Matern32(), 'Matern52': gpflow.kernels.Matern52(), 'RBF': gpflow.kernels.RBF()}

# run simalma_m51.py to make simulated measurement set.
sim = './m51/m51.alma.cycle8.3.noisy.ms'
simfile = os.path.join(sim)

# %%
uvd = UVData.from_file(simfile, file_type='ms', ignore_single_chan=False, use_future_array_shapes=False)
#write_file = os.path.join(data_dir, cont.replace('.ms', '.uvfits'))
#vd.write_uvfits(write_file)

#uvd.data_array.shape
#(Nblts, 1, Nfreqs, Npols)

# %%
#data(u,v) = conj(data(-u,-v))
def uvdata(u, v, data, data2learn):
    # map the data to positive u using conjugate symmetry
    mask = u >= 0
    u_new = np.concatenate((u[mask], -u[~mask]))
    v_new = np.concatenate((v[mask], -v[~mask]))
    if data2learn == 'real':
        data_new = np.concatenate((data[mask], np.conj(data[~mask]))).real
    elif data2learn == 'imag':
        data_new = np.concatenate((data[mask], np.conj(data[~mask]))).imag
    return u_new, v_new, data_new

u, v, d=uvdata(uvd.uvw_array[:,0], uvd.uvw_array[:,1], uvd.data_array[:,0,:,:].mean(axis=1).mean(axis=1), data2learn)

d_norm = np.percentile(d, 99)-np.percentile(d, 1)

# define 2d data uvd.uvw_array[:,0], uvd.uvw_array[:,1] and uvd.data_array[:,0,0,0].real #and uvd.data_array[:,0,0,0].imag
X = np.concatenate((u[:,None], v[:,None]), axis=1)
Y = d/d_norm # avarage Nfreqs, Npols
Y = Y[:,None]

del uvd, u, v, d
gc.collect()

# robust initiallisation of inducing variables
k = gpflow.kernels.SquaredExponential() # Matern12,Matern32,Matern52 apparently doesn't work for the inisialization
init_method = robustgp.ConditionalVariance()
inducing_variable = init_method.compute_initialisation(X, n_inducing, k)[0]

# If you choose tf.float64
Xsamp = tf.cast(X, tf.float64)
Ysamp = tf.cast(Y, tf.float64)
inducing_variable = tf.cast(inducing_variable, tf.float64)

model = gpflow.models.SGPR(
    (Xsamp, Ysamp),
    kernel=kernelmap[kernel],
    inducing_variable=inducing_variable,
)

# Assuming nsample and n_inducing are defined earlier in your script
if n_sample == None:
    savedir = f"./saved_model_{data2learn}_nind{n_inducing}_{kernel}"
else:
    savedir = f"./saved_model_{data2learn}_nsamp{n_sample}_nind{n_inducing}_{kernel}"

if os.path.exists(savedir):
    with open(savedir, 'rb') as fp:
        model = pickle.load(fp)
else:
    print('Training the model')
    opt = gpflow.optimizers.Scipy()
    opt.minimize(model.training_loss, model.trainable_variables)
    with open(savedir, 'wb') as fp:
        pickle.dump(model, fp)
