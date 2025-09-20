#!/bin/bash
# setup_metaaf_fixed.sh
# 创建全新的MetaAF兼容环境

echo "Creating a new conda environment named 'metaaf_env'..."
conda create -n meta_env python=3.10 -y
conda activate meta_env

pip install --upgrade pip
pip install setuptools wheel

# 安装兼容的依赖
pip install numpy==1.23.5
pip install ml-dtypes==0.2.0  # 安装特定版本的ml-dtypes


pip install "jax[cuda12-pip]==0.4.10" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
pip install "jaxlib==0.4.10+cuda12.cudnn88" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html

# 安装其他所需包
pip install "dm-haiku==0.0.10" "optax==0.1.4" 
pip install scikit-learn matplotlib tqdm

# 如果使用MetaAF
cd /home/hanbin/meta_af/MetaAF
pip install -e .