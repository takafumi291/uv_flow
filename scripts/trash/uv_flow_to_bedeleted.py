# %%
# This script runs a simple GP regression on the visibilities of a simulated ALMA observation of M51.
# Multiple outputs with separate inducing points / separate vgp. One for the real part and one for the imaginary part.

# %%
import os
import tensorflow as tf
from pyuvdata import UVData
import numpy as np
import gpflow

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

# Define data
X = uvd.uvw_array[:, 0:2]
Y_real = uvd.data_array[:, 0, :, :].mean(axis=1).mean(axis=1).real
Y_imag = uvd.data_array[:, 0, :, :].mean(axis=1).mean(axis=1).imag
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
n_inducing = 300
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

# Save/load logic
save_dir = f"./saved_model_complex_{nsample}_{n_inducing}"
if not os.path.exists(save_dir):
    # Data iterator setup for stochastic training
    # Optimizer setup and training
    opt = gpflow.optimizers.Scipy()
    opt.minimize(model.training_loss_closure(data), variables=model.trainable_variables)

    os.makedirs(save_dir, exist_ok=True)

    model.comp_predict_f = tf.function(
    lambda Xnew: model.predict_f(Xnew, full_cov=False),
    input_signature=[tf.TensorSpec(shape=[None, 2], dtype=tf.float64)],
    )
    model.comp_predict_y = tf.function(
        lambda Xnew: model.predict_y(Xnew, full_cov=False),
        input_signature=[tf.TensorSpec(shape=[None, 2], dtype=tf.float64)],
    )

    tf.saved_model.save(model, save_dir)
    print(f"Model saved to {save_dir}")

else:
    model = tf.saved_model.load(save_dir)
    
    print(f"Model loaded from {save_dir}")

