# %%
# This run uvflow to learn simulated data for m51
# real and imaginary parts separately
# SVGP variant: O(M^2 + bM) memory, minibatched NatGrad+Adam training

import os
#os.environ["TF_USE_LEGACY_KERAS"] = "1"
import argparse
from pyuvdata import UVData
import numpy as np
import gpflow
from gpflow.optimizers import NaturalGradient
from gpflow.utilities import set_trainable
import tensorflow as tf
import pickle
#import robustgp
import gc
import time
import platform

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="train SVGP gaussian process for simulated m51 data (real/imag parts independently)")

    parser.add_argument("--kernel", type=str, default='RBF',
      help="Matern12/Matern32/Matern52/RBF")
    parser.add_argument("--n_inducing", type=int, default=200,
      help="number of inducing variables")
    parser.add_argument("--imag_or_real", type=str, default='real',
      help="imaginary part of real part to learn")
    parser.add_argument("--batch_size", type=int, default=4096,
      help="minibatch size for SVGP training")
    parser.add_argument("--n_epochs", type=int, default=5,
      help="number of training iterations")
    parser.add_argument("--dtype", type=str, default='float64', choices=['float32', 'float64'],
      help="floating-point precision for training")
    parser.add_argument("--filename", type=str, default="m51", help="ms_name")

    args = parser.parse_args()

# %%
n_sample = None
n_inducing = args.n_inducing
kernel = args.kernel
data2learn = args.imag_or_real
batch_size = args.batch_size
dtype = getattr(tf, args.dtype)   # tf.float32 or tf.float64
gpflow.config.set_default_float(args.dtype)   # align GPflow internal ops
# n_iters defined later

kernelmap = {'Matern12': gpflow.kernels.Matern12(), 'Matern32': gpflow.kernels.Matern32(), 'Matern52': gpflow.kernels.Matern52(), 'RBF': gpflow.kernels.RBF()}

# run simalma_m51.py to make simulated measurement set.
sim = f'./{args.filename}/{args.filename}.alma.cycle8.3.noisy.ms'
simfile = os.path.join(sim)
# %%
uvd = UVData.from_file(simfile, file_type='ms', ignore_single_chan=False)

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

u, v, d=uvdata(uvd.uvw_array[:,0], uvd.uvw_array[:,1], uvd.data_array[:,:,:].mean(axis=1).mean(axis=1), data2learn)

d_norm = np.percentile(d, 99)-np.percentile(d, 1)

# define 2d data
X = np.concatenate((u[:,None], v[:,None]), axis=1)
Y = d/d_norm
Y = Y[:,None]

N = len(X)   # total training points — MUST be the true N for correct ELBO rescaling
# pre-shuffle once so minibatches are unbiased samples of all N
perm = np.random.default_rng(0).permutation(N)
X = X[perm]
Y = Y[perm]
n_iters = int(args.n_epochs*N/batch_size)
print("n_iters", n_iters, "batch_size", batch_size, "data_num", N)

del uvd, u, v, d
gc.collect()

# robust initiallisation of inducing variables
# k = gpflow.kernels.SquaredExponential() # Matern12,Matern32,Matern52 apparently doesn't work for the inisialization
# init_method = robustgp.ConditionalVariance()
# inducing_variable = init_method.compute_initialisation(X, n_inducing, k)[0]

# initialize inducing variables without robustgp
# use uniform spacing in r^2 = u^2 + v^2 to avoid over-sampling near (0, 0)

# initialize inducing variables without robustgp
# use uniform spacing in r^2 = u^2 + v^2
# restrict to u >= 0, matching the mapped training data

if False:
    rng = np.random.default_rng(1)

    r2 = np.sum(X**2, axis=1)

    r2_ind = rng.uniform(0, np.max(r2), size=n_inducing)
    theta_ind = rng.uniform(-0.5 * np.pi, 0.5 * np.pi, size=n_inducing)

    r_ind = np.sqrt(r2_ind)

    inducing_variable = np.column_stack([
        r_ind * np.cos(theta_ind),
        r_ind * np.sin(theta_ind),
    ])

rng = np.random.default_rng(1)

r2 = np.sum(X**2, axis=1)
r_max = np.sqrt(np.max(r2))

r_ind = rng.uniform(0, r_max, size=n_inducing)
theta_ind = rng.uniform(-0.5 * np.pi, 0.5 * np.pi, size=n_inducing)

inducing_variable = np.column_stack([
    r_ind * np.cos(theta_ind),
    r_ind * np.sin(theta_ind),
])

# keep only points within the observed v range
# vmin, vmax = np.min(X[:, 1]), np.max(X[:, 1])
# inducing_variable[:, 1] = np.clip(inducing_variable[:, 1], vmin, vmax)

# If you choose dtype
Xsamp = tf.cast(X, dtype)
Ysamp = tf.cast(Y, dtype)
inducing_variable = tf.cast(inducing_variable, dtype)

model = gpflow.models.SVGP(
    kernel=kernelmap[kernel],
    likelihood=gpflow.likelihoods.Gaussian(),
    inducing_variable=inducing_variable,
    num_data=N,   # rescales minibatch likelihood by N/b so ELBO is unbiased
    whiten=True,
)
set_trainable(model.inducing_variable, True)

# Assuming nsample and n_inducing are defined earlier in your script
if n_sample == None:
    savedir = f"./saved_model_svgp_{args.filename}_{data2learn}_nind{n_inducing}_{kernel}_epochn{args.n_epochs}_nbatch{args.batch_size}_{args.dtype}"
else:
    savedir = f"./saved_model_svgp_{args.filename}_svgp_{data2learn}_nsamp{n_sample}_nind{n_inducing}_{kernel}_epochn{args.n_epochs}_nbatch{args.batch_size}_{args.dtype}"

if os.path.exists(savedir):
    with open(savedir, 'rb') as fp:
        model = pickle.load(fp)
# else:
#     print('Training the model')

#     # minibatch dataset from in-memory arrays; drop_remainder avoids shape retracing on last batch
#     ds = tf.data.Dataset.from_tensor_slices((Xsamp, Ysamp))
#     ds = ds.shuffle(buffer_size=min(N, 200000), reshuffle_each_iteration=True)
#     ds = ds.repeat().batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
#     data_iter = iter(ds)

#     # NatGrad on variational params (q_mu, q_sqrt); Adam on kernel, inducing locations, likelihood
#     variational_params = [(model.q_mu, model.q_sqrt)]
#     set_trainable(model.q_mu, False)
#     set_trainable(model.q_sqrt, False)
#     natgrad = NaturalGradient(gamma=0.1)
#     adam = tf.optimizers.Adam(0.01)
#     #adam = tf.keras.optimizers.legacy.Adam(0.01)
#     other_vars = model.trainable_variables   # captured after q_mu/q_sqrt excluded

#     @tf.function
#     def loss_fn(batch_X, batch_Y):
#         return -model.elbo((batch_X, batch_Y))

#     @tf.function
#     def adam_step(batch_X, batch_Y):
#         with tf.GradientTape() as tape:
#             l = loss_fn(batch_X, batch_Y)
#         g = tape.gradient(l, other_vars)
#         adam.apply_gradients(zip(g, other_vars))
#         return l

#     for it in range(n_iters):
#         batch_X, batch_Y = next(data_iter)
#         set_trainable(model.q_mu, True); set_trainable(model.q_sqrt, True)
#         natgrad.minimize(lambda: loss_fn(batch_X, batch_Y), variational_params)
#         set_trainable(model.q_mu, False); set_trainable(model.q_sqrt, False)
#         l = adam_step(batch_X, batch_Y)
#         if it % 500 == 0 or it == n_iters - 1:
#             print(f"  iter {it:5d}  -ELBO/batch {float(l):.4f}")

#     with open(savedir, 'wb') as fp:
#         pickle.dump(model, fp)

else:
    print('Training the model')

    t0 = time.perf_counter()

    # minibatch dataset from in-memory arrays; drop_remainder avoids shape retracing on last batch
    ds = tf.data.Dataset.from_tensor_slices((Xsamp, Ysamp))
    ds = ds.shuffle(buffer_size=min(N, 200000), reshuffle_each_iteration=True)
    ds = ds.repeat().batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
    data_iter = iter(ds)

    variational_params = [(model.q_mu, model.q_sqrt)]
    set_trainable(model.q_mu, False)
    set_trainable(model.q_sqrt, False)
    natgrad = NaturalGradient(gamma=0.1)
    adam = tf.optimizers.Adam(0.01)
    other_vars = model.trainable_variables

    @tf.function
    def loss_fn(batch_X, batch_Y):
        return -model.elbo((batch_X, batch_Y))

    @tf.function
    def adam_step(batch_X, batch_Y):
        with tf.GradientTape() as tape:
            l = loss_fn(batch_X, batch_Y)
        g = tape.gradient(l, other_vars)
        adam.apply_gradients(zip(g, other_vars))
        return l

    for it in range(n_iters):
        batch_X, batch_Y = next(data_iter)

        set_trainable(model.q_mu, True)
        set_trainable(model.q_sqrt, True)
        natgrad.minimize(lambda: loss_fn(batch_X, batch_Y), variational_params)

        set_trainable(model.q_mu, False)
        set_trainable(model.q_sqrt, False)
        l = adam_step(batch_X, batch_Y)

        if it % 500 == 0 or it == n_iters - 1:
            print(f"  iter {it:5d}  -ELBO/batch {float(l):.4f}")

    with open(savedir, 'wb') as fp:
        pickle.dump(model, fp)

    wall_time = time.perf_counter() - t0

    report_file = savedir + "_timing.txt"

    with open(report_file, "w") as f:
        f.write(f"wall_time_s {wall_time:.3f}\n")
        f.write(f"wall_time_hr {wall_time/3600:.3f}\n")
        f.write(f"N {N}\n")
        f.write(f"n_inducing {n_inducing}\n")
        f.write(f"batch_size {batch_size}\n")
        f.write(f"n_iters {n_iters}\n")
        f.write(f"kernel {kernel}\n")
        f.write(f"dtype {args.dtype}\n")
        f.write(f"cpu {platform.processor()}\n")
        f.write(f"tensorflow {tf.__version__}\n")
        f.write(f"gpflow {gpflow.__version__}\n")

        gpus = tf.config.list_physical_devices("GPU")
        f.write(f"gpu {gpus}\n")

    print(f"Timing information written to {report_file}")