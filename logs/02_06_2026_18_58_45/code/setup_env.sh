source ~/miniconda3/etc/profile.d/conda.sh || source ~/anaconda3/etc/profile.d/conda.sh || true
conda create -n sim2real_v2 python=3.9 -y
conda activate sim2real_v2
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install opencv-python tqdm tensorboard imgaug matplotlib scikit-learn
