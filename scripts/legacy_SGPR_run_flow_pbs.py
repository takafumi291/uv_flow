
import argparse
import subprocess

def submit_job(kernel, n_inducing, node, imag_or_real):
    queue = 'largemem' if node > 28 else 'smallmem'
    pbs_script = f"""
#!/bin/bash
#PBS -N uv_flow_{kernel}_{n_inducing}_{imag_or_real}
#PBS -o /priv/avatar/takafumi/uv_flow/scripts/pbslogs/uv_flow_{kernel}_{n_inducing}_{imag_or_real}_output.txt
#PBS -e /priv/avatar/takafumi/uv_flow/scripts/pbslogs/uv_flow_{kernel}_{n_inducing}_{imag_or_real}_error.txt
#PBS -q {queue}
#PBS -l ncpus=56
#PBS -l nodes=avatar{node}
#PBS -M tsukuitk23@gmail.com
#PBS -m abe

cd /avatar/takafumi/uv_flow/scripts/
source ~/.bashrc
conda activate py39_uvflow
python3.9 uv_flow.py --kernel {kernel} --n_inducing {n_inducing} --imag_or_real {imag_or_real}
"""

    with open("temp_job.pbs", "w") as file:
        file.write(pbs_script)

    # Submit the job
    subprocess.run(["qsub", "temp_job.pbs"], check=True)

def get_user_input(prompt, default=None, type_func=str):
    """Get input from the user with a default value."""
    user_input = input(f"{prompt} [{default}]: ")
    return type_func(user_input) if user_input else default


if __name__ == '__main__':
    # Defaults
    default_kernel = "RBF"
    default_ninducing = 200
    default_nsamp = None
    default_imag_or_real = 'real'

    # Command-line interaction for inputs
    node = get_user_input("Enter avatar node", type_func=int, default=33)
    kernel = get_user_input("Enter the kernel type e.g.,RBF, Matern52, Matern32", default=default_kernel)
    n_inducing = get_user_input("Enter the number of inducing points", type_func=int, default=default_ninducing)
    imag_or_real = get_user_input("Enter which to learn real or imag", type_func=str, default=default_imag_or_real)
    #nsamp = get_user_input("Enter the number of samples (optional, press enter for default: None)", default=default_nsamp, type_func=int)

    submit_job(kernel, n_inducing, node, imag_or_real)
