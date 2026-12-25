# RTX 2050 notebook setup (Windows + WSL2)

Current TensorFlow releases use CUDA GPU support through Linux or WSL2. Native Windows TensorFlow has no CUDA GPU support after TensorFlow 2.10. See the [TensorFlow pip installation guide](https://www.tensorflow.org/install/pip) and [Microsoft CUDA on WSL guide](https://learn.microsoft.com/windows/ai/directml/gpu-cuda-in-wsl).

## Run it

1. Install/update the NVIDIA Windows driver, enable WSL2, and install an Ubuntu distribution. Confirm GPU access inside Ubuntu with `nvidia-smi`.
2. Open Ubuntu and run:

   ```bash
   cd /mnt/d/iot_DA_project
   python3 -m venv .venv-gpu
   source .venv-gpu/bin/activate
   python -m pip install --upgrade pip
   python -m pip install -r requirements-gpu.txt
   python -m ipykernel install --user --name exoplanet-gpu --display-name "Python (Exoplanet GPU)"
   jupyter lab --no-browser
   ```

3. Open the Jupyter URL printed in the Ubuntu terminal, open `notebook-exo-rtx2050.ipynb`, and select the **Python (Exoplanet GPU)** kernel.
4. Run the first setup/import cell and confirm it prints a GPU device before running the modeling cells. If no GPU is listed, check WSL2 driver passthrough and the WSL GPU setup.

The notebook fetches the Kepler dataset via KaggleHub, so the first run needs internet access. Training uses smaller batches and 10-epoch defaults to keep memory use reasonable on an RTX 2050. The standalone image CNN and repeated cross-validation experiments are disabled by default because they add substantial disk, runtime, and GPU-memory costs.
