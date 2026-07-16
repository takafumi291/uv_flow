## uv_flow

A machine learns interferometric visibility. Compression of interferometric visibility data using Sparse Variational Gaussian Processes (SVGP) See Tsukui+26 


## Confirmed environment

Python **3.11.15**. The versions below are the ones the current
notebooks and `scripts/uv_flow_svgp.py` have been run against
successfully.

| Package | Version |
| --- | --- |
| numpy | 2.4.6 |
| scipy | 1.17.1 |
| matplotlib | 3.10.9 |
| astropy | 7.2.0 |
| gpflow | 2.9.2 |
| tensorflow | 2.19.1 |
| tensorflow-probability | 0.24.0 |
| pyuvdata | 3.2.6 |
| pynufft | 2025.2.1 |
| python-casacore | 3.7.1 |

## Mock ALMA observation
You can generate same mock observations by running simalma_*.py files based on M51 data
Filenames mean x times low S/N and x times longer integration etc.

## Running

Train one SVGP per visibility part (real and imaginary are modelled
independently) e.g.:

```bash
cd scripts

# real part
python uv_flow_svgp.py \
    --filename m51_large_1800s_10ls \
    --imag_or_real real \
    --kernel Matern52 \
    --n_inducing 500 \
    --batch_size 4096 \
    --n_epochs 100 \
    --dtype float64

# imaginary part
python uv_flow_svgp.py \
    --filename m51_large_1800s_10ls \
    --imag_or_real imag \
    --kernel Matern52 \
    --n_inducing 500 \
    --batch_size 4096 \
    --n_epochs 100 \
    --dtype float64
```

Output is written to
`./saved_model_svgp_{filename}_{imag_or_real}_nind{n_inducing}_{kernel}_epochn{n_epochs}_nbatch{batch_size}_{dtype}`.

### CLI options

| Flag | Default | Description |
| --- | --- | --- |
| `--filename` | `m51_large_1800s_10ls` | ms directory name (You need to modify uv_flow_svgp.py path to align your data structure)
| `--imag_or_real` | `real` | Which part of the complex visibility to fit — `real` or `imag`. Train both (two runs) to reconstruct the full field. |
| `--kernel` | `Matern52` | Base kernel — `Matern12`, `Matern32`, `Matern52`, or `RBF`. |
| `--n_inducing` | `200` | Number of inducing points `M`. Stored model size is `O(M²)`, independent of the number of visibilities `N`. |
| `--batch_size` | `4096` | SVGP minibatch size. Large batches reduce gradient variance. |
| `--n_epochs` | `100` | How many times on average the model see each data. Total steps = `n_epochs * N / batch_size`. |
| `--dtype` | `float64` | Training precision — `float32` or `float64`. `float32` may need a smaller learning rate because of gradient noise. |

## Loading results

See `scripts/uv_flow_imaging_casacore_*.ipynb` for an example of loading a trained model (`pickle.load`) and gridding predictions back to an image.
