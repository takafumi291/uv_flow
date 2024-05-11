# %%
# This script visualize the results
# TODO robust initialization of GP model
# TODO appropriate scaling

# %%
import os
from pyuvdata import UVData
import gpflow
import numpy as np
import tensorflow as tf
import os
import pickle

# run simalma_m51.py to make simulated measurement set.
sim = './m51/m51.alma.cycle8.3.noisy.ms'
simfile = os.path.join(sim)

# %%
uvd = UVData.from_file(simfile, file_type='ms', ignore_single_chan=False, use_future_array_shapes=False)
#write_file = os.path.join(data_dir, cont.replace('.ms', '.uvfits'))
#vd.write_uvfits(write_file)

# %%
uvd.data_array.shape
#(Nblts, 1, Nfreqs, Npols)

# %%
# conjugate symmetry
#data(u,v) = conj(data(-u,-v))
def uvdata(u, v, data):
    # map the data to positive u using conjugate symmetry
    mask = u >= 0
    u_new = np.concatenate((u[mask], -u[~mask]))
    v_new = np.concatenate((v[mask], -v[~mask]))
    data_new = np.concatenate((data[mask], np.conj(data[~mask])))
    return u_new, v_new, data_new

u, v, d=uvdata(uvd.uvw_array[:,0], uvd.uvw_array[:,1], uvd.data_array[:,0,:,:].mean(axis=1).mean(axis=1))

# Define data
X = np.concatenate((u[:,None], v[:,None]), axis=1)
Y_real = d.real
Y_imag = d.imag
Y = np.stack((Y_real, Y_imag), axis=-1)  # Shape [n_samples, 2]

rng = np.random.default_rng(1234)
nsample = None
if nsample:
    sample_size = min(nsample, len(X))
    indices = rng.choice(len(X), size=sample_size, replace=False)
    Xsamp = X[indices]
    Ysamp = Y[indices]
else:
    Xsamp = X
    Ysamp = Y

# Generate inducing points
n_inducing = 400
inducing_points = rng.choice(Xsamp, size=n_inducing, replace=False)

# TensorFlow data types
Xsamp = tf.cast(Xsamp, tf.float64)
Ysamp = tf.cast(Ysamp, tf.float64)
inducing_points = tf.cast(inducing_points, tf.float64)

# Kernels for each output dimension
kernel_real = gpflow.kernels.RBF()
kernel_imag = gpflow.kernels.RBF()
kernels = gpflow.kernels.SeparateIndependent([kernel_real, kernel_imag])

# Inducing variables for each output dimension
inducing_vars = gpflow.inducing_variables.SeparateIndependentInducingVariables(
    [gpflow.inducing_variables.InducingPoints(inducing_points) for _ in range(2)]
)

# Model
model = gpflow.models.SVGP(
    kernel=kernels,
    likelihood=gpflow.likelihoods.Gaussian(),
    inducing_variable=inducing_vars,
    num_latent_gps=2  # one for real and one for imaginary
)

data = (Xsamp, Ysamp)
savedir = f"./saved_model_complex_{nsample}_{n_inducing}"
if os.path.exists(savedir):
    with open(savedir, 'rb') as fp:
        model = pickle.load(fp)
else:
    print('Training the model')
    opt = gpflow.optimizers.Scipy()
    opt.minimize(model.training_loss_closure(data), variables=model.trainable_variables)
    with open(savedir, 'wb') as fp:
        pickle.dump(model, fp)

# %%



