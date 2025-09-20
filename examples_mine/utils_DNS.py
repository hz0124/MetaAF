"""
DNS数据集处理和MetaAF系统相关的工具函数和类定义
"""

import os
import sys
import pickle
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from scipy.io import wavfile
from scipy.signal import resample
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

import jax
import jax.numpy as jnp
import haiku as hk
from torch.utils.data import Dataset

# 添加MetaAF路径
sys.path.append("/home/hanbin/meta_af/MetaAF")
from metaaf.filter import OverlapSave
from metaaf.meta import MetaAFTrainer
from metaaf.data import NumpyLoader

class AudioNormalizer:
    """音频归一化处理类"""
    
    def __init__(self, method='fixed_range', **kwargs):
        """
        初始化归一化器
        
        Args:
            method: 归一化方法
                - 'fixed_range': 除以固定值 (默认32768)
                - 'max_abs': 除以最大绝对值
                - 'zscore': 减去均值除以标准差
                - 'minmax': 缩放到[min_val, max_val]范围
            **kwargs: 其他参数
        """
        self.method = method
        self.params = kwargs
        
        # 存储归一化参数用于反归一化
        self.normalization_stats = {}
        
    def normalize(self, audio, identifier=None):
        """
        对音频进行归一化
        
        Args:
            audio: 音频数组
            identifier: 音频标识符，用于存储归一化参数
        
        Returns:
            normalized_audio, stats
        """
        audio = np.array(audio, dtype=np.float32)
        stats = {'method': self.method}
        
        if self.method == 'fixed_range':
            # 传统方法：除以固定值
            fixed_val = self.params.get('fixed_val', 32768.0)
            normalized = audio / fixed_val
            stats['fixed_val'] = fixed_val
            
        elif self.method == 'max_abs':
            # 除以最大绝对值
            max_abs_val = np.max(np.abs(audio))
            if max_abs_val > 0:
                normalized = audio / max_abs_val
                stats['max_abs_val'] = float(max_abs_val)
            else:
                normalized = audio
                stats['max_abs_val'] = 1.0
                
        elif self.method == 'zscore':
            # Z-score标准化
            mean_val = np.mean(audio)
            std_val = np.std(audio)
            if std_val > 1e-8:  # 避免除零
                normalized = (audio - mean_val) / std_val
            else:
                normalized = audio - mean_val
            stats['mean'] = float(mean_val)
            stats['std'] = float(std_val)
            
        elif self.method == 'minmax':
            # Min-Max标准化到指定范围
            min_val = self.params.get('min_val', -1.0)
            max_val = self.params.get('max_val', 1.0)
            
            audio_min = np.min(audio)
            audio_max = np.max(audio)
            
            if audio_max > audio_min:
                normalized = (audio - audio_min) / (audio_max - audio_min)
                normalized = normalized * (max_val - min_val) + min_val
            else:
                normalized = np.full_like(audio, (min_val + max_val) / 2)
            
            stats.update({
                'audio_min': float(audio_min),
                'audio_max': float(audio_max),
                'target_min': min_val,
                'target_max': max_val
            })
            
        else:
            raise ValueError(f"未知的归一化方法: {self.method}")
        
        # 存储归一化参数
        if identifier is not None:
            self.normalization_stats[identifier] = stats
            
        return normalized, stats
    
    def denormalize(self, normalized_audio, stats):
        """
        反归一化音频
        
        Args:
            normalized_audio: 归一化后的音频
            stats: 归一化时的统计参数
        
        Returns:
            denormalized_audio
        """
        normalized_audio = np.array(normalized_audio)
        method = stats['method']
        
        if method == 'fixed_range':
            return normalized_audio * stats['fixed_val']
            
        elif method == 'max_abs':
            return normalized_audio * stats['max_abs_val']
            
        elif method == 'zscore':
            return normalized_audio * stats['std'] + stats['mean']
            
        elif method == 'minmax':
            # 先从目标范围恢复到[0,1]
            target_range = stats['target_max'] - stats['target_min']
            normalized_01 = (normalized_audio - stats['target_min']) / target_range
            # 再恢复到原始范围
            original_range = stats['audio_max'] - stats['audio_min']
            return normalized_01 * original_range + stats['audio_min']
            
        else:
            raise ValueError(f"未知的归一化方法: {method}")
    
    def get_stats(self, identifier):
        """获取指定音频的归一化统计参数"""
        return self.normalization_stats.get(identifier, {})

class DNSNoisyDatasetSegmented(Dataset):
    def __init__(self, data_dir, N=4096, hop_size=None, total_size=None, target_sr=16000, 
                 file_split='train', train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, 
                 random_seed=42, normalizer=None):
        """
        DNS数据集的分段处理类
        
        Args:
            data_dir: 数据目录路径
            N: 每个样本的长度
            hop_size: 滑动窗口步长，如果为None则使用N（无重叠）
            total_size: 限制总样本数量，如果为None则使用所有可能的片段
            target_sr: 目标采样率
            file_split: 'train', 'val', 'test' 或 'all'
            train_ratio, val_ratio, test_ratio: 文件级别的划分比例
            random_seed: 随机种子，确保可重复性
            normalizer: AudioNormalizer实例，用于音频归一化
        """
        self.clean_dir = os.path.join(data_dir, "clean")
        self.noisy_dir = os.path.join(data_dir, "noisy") 
        self.target_sr = target_sr
        self.N = N
        self.hop_size = hop_size if hop_size is not None else N
        self.file_split = file_split
        self.normalizer = normalizer if normalizer is not None else AudioNormalizer()
        
        # 获取所有有效的文件ID
        all_fileids = self._get_all_fileids()
        
        # 按文件级别划分数据集
        if file_split == 'all':
            self.fileids = all_fileids
        else:
            self.fileids = self._split_files(all_fileids, train_ratio, val_ratio, test_ratio, random_seed)
        
        # 构建所有可能的片段索引
        self.segments = self._build_segments()
        
        # 限制总样本数量
        if total_size is not None and len(self.segments) > total_size:
            # 随机采样而不是简单截取前N个
            np.random.seed(random_seed)
            indices = np.random.choice(len(self.segments), total_size, replace=False)
            self.segments = [self.segments[i] for i in sorted(indices)]
        
        print(f"文件分割: {file_split}")
        print(f"使用 {len(self.fileids)} 个音频文件")
        print(f"生成 {len(self.segments)} 个音频片段")
        print(f"归一化方法: {self.normalizer.method}")
        if len(all_fileids) > 0:
            print(f"数据利用率: {len(self.segments) * N / (len(self.fileids) * 480000) * 100:.1f}%")

    def _get_all_fileids(self):
        """获取所有有效的文件ID"""
        noisy_files = os.listdir(self.noisy_dir)
        fileids = []
        
        for f in noisy_files:
            if f.endswith('.wav') and 'fileid_' in f:
                fileid_part = f.split('fileid_')[1].split('.')[0]
                try:
                    fileid = int(fileid_part)
                    clean_file = os.path.join(self.clean_dir, f"clean_fileid_{fileid}.wav")
                    if os.path.exists(clean_file):
                        fileids.append(fileid)
                except ValueError:
                    continue
        
        return sorted(fileids)

    def _split_files(self, all_fileids, train_ratio, val_ratio, test_ratio, random_seed):
        """按文件级别划分数据集"""
        # 确保比例和为1
        total_ratio = train_ratio + val_ratio + test_ratio
        train_ratio /= total_ratio
        val_ratio /= total_ratio
        test_ratio /= total_ratio
        
        # 第一次划分：分离出测试集
        train_val_files, test_files = train_test_split(
            all_fileids, 
            test_size=test_ratio, 
            random_state=random_seed
        )
        
        # 第二次划分：从剩余文件中分离训练集和验证集
        val_size_adjusted = val_ratio / (train_ratio + val_ratio)
        train_files, val_files = train_test_split(
            train_val_files, 
            test_size=val_size_adjusted, 
            random_state=random_seed
        )
        
        print(f"文件划分统计:")
        print(f"  训练集: {len(train_files)} 个文件")
        print(f"  验证集: {len(val_files)} 个文件") 
        print(f"  测试集: {len(test_files)} 个文件")
        
        # 返回对应split的文件列表
        if self.file_split == 'train':
            return train_files
        elif self.file_split == 'val':
            return val_files
        elif self.file_split == 'test':
            return test_files
        else:
            raise ValueError(f"无效的file_split: {self.file_split}")

    def _build_segments(self):
        """构建所有片段索引"""
        segments = []
        for fileid in self.fileids:
            clean_file = os.path.join(self.clean_dir, f"clean_fileid_{fileid}.wav")
            try:
                sr, audio = wavfile.read(clean_file)
                audio_length = len(audio)
                
                # 计算可以提取的片段数量
                num_segments = (audio_length - self.N) // self.hop_size + 1
                
                for seg_idx in range(num_segments):
                    start_idx = seg_idx * self.hop_size
                    end_idx = start_idx + self.N
                    if end_idx <= audio_length:
                        segments.append((fileid, start_idx, end_idx))
                        
            except Exception as e:
                print(f"无法读取文件 {clean_file}: {e}")
                continue
        
        return segments

    def load_audio_scipy(self, file_path):
        """使用 scipy 加载音频，避免 librosa 依赖"""
        try:
            sr, audio = wavfile.read(file_path)
            # 转换为 float32，但不进行归一化（留给normalizer处理）
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32)
            elif audio.dtype == np.int32:
                audio = audio.astype(np.float32)
            elif audio.dtype == np.uint8:
                audio = (audio.astype(np.float32) - 128) * 256  # 转换为int16范围
            
            # 重采样（如果需要）
            if sr != self.target_sr:
                audio = resample(audio, int(len(audio) * self.target_sr / sr))
                sr = self.target_sr
                
            return audio, sr
        except Exception as e:
            print(f"无法读取文件 {file_path}: {e}")
            return None, None

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        fileid, start_idx, end_idx = self.segments[idx]
        
        # 读取 clean 文件
        clean_file = os.path.join(self.clean_dir, f"clean_fileid_{fileid}.wav")
        clean, _ = self.load_audio_scipy(clean_file)
        
        # 找到对应的 noisy 文件
        noisy_files = [f for f in os.listdir(self.noisy_dir) if f"fileid_{fileid}" in f]
        if not noisy_files:
            raise FileNotFoundError(f"找不到 fileid_{fileid} 对应的 noisy 文件")
        
        noisy_file = os.path.join(self.noisy_dir, noisy_files[0])
        noisy, _ = self.load_audio_scipy(noisy_file)
        
        if clean is None or noisy is None:
            raise ValueError(f"无法加载 fileid_{fileid} 的音频文件")
        
        # 提取指定片段
        clean_segment = clean[start_idx:end_idx]
        noisy_segment = noisy[start_idx:end_idx]
        
        # 使用归一化器处理音频
        segment_id = f"{fileid}_{start_idx}_{end_idx}"
        clean_normalized, clean_stats = self.normalizer.normalize(clean_segment, f"{segment_id}_clean")
        noisy_normalized, noisy_stats = self.normalizer.normalize(noisy_segment, f"{segment_id}_noisy")

        # 确保所有数据都是数值类型，避免字符串传递给JAX
        # 将方法名转换为数字代码
        method_mapping = {'fixed_range': 0, 'max_abs': 1, 'zscore': 2, 'minmax': 3}
        
        # 创建数值化的统计信息（移除字符串）
        clean_stats_numeric = {k: v for k, v in clean_stats.items() if k != 'method'}
        clean_stats_numeric['method_id'] = method_mapping.get(clean_stats.get('method', 'fixed_range'), 0)
        
        noisy_stats_numeric = {k: v for k, v in noisy_stats.items() if k != 'method'}
        noisy_stats_numeric['method_id'] = method_mapping.get(noisy_stats.get('method', 'fixed_range'), 0)

        return {
            "signals": {
                "u": noisy_normalized.astype(np.float32)[:, None],
                "d": clean_normalized.astype(np.float32)[:, None],
            },
            "metadata": {
                "fileid": fileid,
                "start_idx": start_idx,
                "end_idx": end_idx,
                "clean_stats": clean_stats_numeric,  # 添加数值化的统计信息
                "noisy_stats": noisy_stats_numeric,  # 添加数值化的统计信息
                "original_clean": clean_segment.astype(np.float32),
                "original_noisy": noisy_segment.astype(np.float32),
            },
        }


class SystemID(OverlapSave, hk.Module):
    """MetaAF系统识别滤波器"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # select the analysize window
        self.analysis_window = jnp.ones(self.window_size)

    def __ols_call__(self, u, d, metadata):
        # collect a buffer sized anti-aliased filter
        w = self.get_filter(name="w")

        # this is n_frames x n_freq x channels or 1 x F x 1 here
        y = w * u
        e = y - d

        return {
            "out": y[0],
            "u": u,
            "d": d,
            "e": e,
            "y": y,
            "grad": jnp.conj(u) * e,
            "loss": jnp.vdot(e, e).real / (e.size),
        }


def _SystemID_fwd(u, d, metadata=None, init_data=None, **kwargs):
    """SystemID前向传播包装函数"""
    gen_filter = SystemID(**kwargs)
    return gen_filter(u=u, d=d)


def filter_loss(out, data_samples, metadata):
    """滤波器损失函数"""
    return out["loss"]


def meta_train_loss(losses, outputs, data_samples, metadata, outer_index, outer_learnable):
    """元训练损失函数"""
    out = jnp.concatenate(outputs["out"], 0)
    EPS = 1e-9
    return jnp.log(jnp.mean(jnp.abs(out - data_samples["d"]) ** 2) + EPS)


def meta_val_loss(losses, outputs, data_samples, metadata, outer_learnable):
    """元验证损失函数"""
    out = jnp.reshape(
        outputs["out"],
        (outputs["out"].shape[0], -1, outputs["out"].shape[-1]),
    )
    d = data_samples["d"]
    min_len = min(out.shape[1], d.shape[1])
    EPS = 1e-9
    return jnp.log(jnp.mean(jnp.abs(out[:, :min_len] - d[:, :min_len]) ** 2) + EPS)


def create_datasets(data_dir, filter_kwargs, train_size=5000, val_size=1000, test_size=1000, 
                   train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_seed=42,
                   normalization_method='fixed_range', **normalization_params):
    """创建训练、验证、测试数据集"""

    # 创建归一化器
    normalizer_train = AudioNormalizer(method=normalization_method, **normalization_params)
    normalizer_val = AudioNormalizer(method=normalization_method, **normalization_params)
    normalizer_test = AudioNormalizer(method=normalization_method, **normalization_params)

    dataset_train = DNSNoisyDatasetSegmented(
        data_dir, 
        N=4096, 
        hop_size=2048,  # 训练集使用重叠以增加样本数量
        total_size=train_size, 
        file_split='train',
        train_ratio=train_ratio,
        val_ratio=val_ratio, 
        test_ratio=test_ratio,
        random_seed=random_seed,
        normalizer=normalizer_train
    )

    dataset_val = DNSNoisyDatasetSegmented(
        data_dir, 
        N=4096, 
        hop_size=4096,  # 验证集无重叠
        total_size=val_size, 
        file_split='val',
        train_ratio=train_ratio,
        val_ratio=val_ratio, 
        test_ratio=test_ratio,
        random_seed=random_seed,
        normalizer=normalizer_val
    )

    dataset_test = DNSNoisyDatasetSegmented(
        data_dir, 
        N=4096, 
        hop_size=4096,  # 测试集无重叠
        total_size=test_size, 
        file_split='test',
        train_ratio=train_ratio,
        val_ratio=val_ratio, 
        test_ratio=test_ratio,
        random_seed=random_seed,
        normalizer=normalizer_test
    )
    
    return dataset_train, dataset_val, dataset_test


def create_meta_trainer(filter_kwargs, optimizer_kwargs, train_loader, val_loader, test_loader):
    """创建MetaAF训练器"""
    system = MetaAFTrainer(
        _filter_fwd=_SystemID_fwd,
        filter_kwargs=filter_kwargs,
        filter_loss=filter_loss,
        meta_train_loss=meta_train_loss,
        meta_val_loss=meta_val_loss,
        optimizer_kwargs=optimizer_kwargs,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
    )
    return system


def save_checkpoint(outer_learned, train_loss, val_loss, filter_kwargs, optimizer_kwargs, 
                   dataset_config, data_dir, train_ratio, val_ratio, test_ratio, 
                   total_epochs, batch_size, random_seed,  normalization_config=None,
                   base_dir="/home/hanbin/meta_af/MetaAF/examples_mine/result/model"):
    """保存训练checkpoint"""
    base_result_dir = Path(base_dir)
    base_result_dir.mkdir(parents=True, exist_ok=True)

    # 生成时间戳文件夹名
    timestamp = datetime.now().strftime("%Y%m%d%H%M")
    checkpoint_dir_name = f"checkpoint-{timestamp}"
    result_dir = base_result_dir / checkpoint_dir_name
    result_dir.mkdir(parents=True, exist_ok=True)

    print(f"创建checkpoint目录: {result_dir}")

    # 保存训练后的参数
    checkpoint_path = result_dir / "model_params.pkl"
    with open(checkpoint_path, 'wb') as f:
        pickle.dump(outer_learned, f)

    # 保存训练配置和损失历史
    config_data = {
        "timestamp": timestamp,
        "checkpoint_dir": str(result_dir),
        "filter_kwargs": filter_kwargs,
        "optimizer_kwargs": optimizer_kwargs,
        "train_loss": train_loss.tolist(),
        "val_loss": val_loss.tolist(),
        "total_epochs": total_epochs,
        "batch_size": batch_size,
        "dataset_config": dataset_config,
        "data_dir": data_dir,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "random_seed": random_seed,
        "normalization_config": normalization_config if normalization_config else {},
    }

    config_path = result_dir / "training_config.json"
    with open(config_path, 'w') as f:
        json.dump(config_data, f, indent=2)

    # 保存训练摘要
    summary_path = result_dir / "training_summary.txt"
    with open(summary_path, 'w') as f:
        f.write(f"MetaAF Training Summary\n")
        f.write(f"=" * 50 + "\n")
        f.write(f"训练时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Checkpoint目录: {checkpoint_dir_name}\n")
        f.write(f"训练轮数: {total_epochs}\n")
        f.write(f"批次大小: {batch_size}\n")
        f.write(f"训练集大小: {dataset_config['train_size']}\n")
        f.write(f"验证集大小: {dataset_config['val_size']}\n")
        f.write(f"测试集大小: {dataset_config['test_size']}\n")
        f.write(f"最终训练损失: {train_loss.mean(1)[-1]:.6f}\n")
        f.write(f"最终验证损失: {val_loss[-1]:.6f}\n")
        f.write(f"\n归一化配置:\n")
        if normalization_config:
            for key, value in normalization_config.items():
                f.write(f"  {key}: {value}\n")
        
        f.write(f"\n过滤器参数:\n")
        for key, value in filter_kwargs.items():
            f.write(f"  {key}: {value}\n")
        f.write(f"\n优化器参数:\n")
        for key, value in optimizer_kwargs.items():
            f.write(f"  {key}: {value}\n")

    print(f"模型参数保存至: {checkpoint_path}")
    print(f"训练配置保存至: {config_path}")
    print(f"训练摘要保存至: {summary_path}")
    
    return result_dir


def load_checkpoint(checkpoint_dir, model_file="model_params.pkl", config_file="training_config.json"):
    """加载训练好的模型checkpoint"""
    checkpoint_dir = Path(checkpoint_dir)
    
    # 加载模型参数
    model_path = checkpoint_dir / model_file
    if not model_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    with open(model_path, 'rb') as f:
        outer_learned = pickle.load(f)
    
    # 加载配置
    config = None
    config_path = checkpoint_dir / config_file
    if config_path.exists():
        with open(config_path, 'r') as f:
            config = json.load(f)
    
    print(f"成功加载checkpoint: {checkpoint_dir}")
    if config:
        print(f"训练时间戳: {config.get('timestamp', 'Unknown')}")
        print(f"训练轮数: {config.get('total_epochs', 'Unknown')}")
    
    return outer_learned, config


def list_available_checkpoints(base_dir="/home/hanbin/meta_af/MetaAF/examples_mine/result/model"):
    """列出所有可用的checkpoint"""
    base_dir = Path(base_dir)
    if not base_dir.exists():
        print("Checkpoint基础目录不存在")
        return []
    
    checkpoints = []
    for item in base_dir.iterdir():
        if item.is_dir() and item.name.startswith("checkpoint-"):
            if (item / "model_params.pkl").exists():
                checkpoints.append(item)
    
    checkpoints.sort(key=lambda x: x.name, reverse=True)
    
    print("可用的checkpoints:")
    for i, checkpoint in enumerate(checkpoints):
        print(f"  {i+1}. {checkpoint.name}")
        
        config_path = checkpoint / "training_config.json"
        if config_path.exists():
            try:
                with open(config_path, 'r') as f:
                    config = json.load(f)
                print(f"     - 训练轮数: {config.get('total_epochs', 'Unknown')}")
                print(f"     - 数据集大小: {config.get('dataset_config', {}).get('train_size', 'Unknown')}")
            except:
                pass
        print()
    
    return checkpoints


def save_audio_samples(sample_files, save_dir, target_sr=16000):
    """保存音频样本文件"""
    save_dir = Path(save_dir)
    audio_dir = save_dir / "audio_samples"
    audio_dir.mkdir(parents=True, exist_ok=True)
    
    for i, sample in enumerate(sample_files):
        # 归一化音频到合理范围
        def normalize_audio(audio, target_max=0.9):
            audio = np.array(audio)
            max_val = np.max(np.abs(audio))
            if max_val > 0:
                audio = audio * (target_max / max_val)
            return audio
        
        noisy_norm = normalize_audio(sample['noisy'])
        clean_norm = normalize_audio(sample['clean'])
        enhanced_norm = normalize_audio(sample['enhanced'])
        
        # 保存为wav文件
        wavfile.write(audio_dir / f"sample_{i:02d}_noisy.wav", target_sr, (noisy_norm * 32767).astype(np.int16))
        wavfile.write(audio_dir / f"sample_{i:02d}_clean.wav", target_sr, (clean_norm * 32767).astype(np.int16))
        wavfile.write(audio_dir / f"sample_{i:02d}_enhanced.wav", target_sr, (enhanced_norm * 32767).astype(np.int16))
    
    print(f"音频样本保存至: {audio_dir}")
    print(f"保存了 {len(sample_files)} 个样本")


def plot_training_curves(train_loss, val_loss, save_dir=None):
    """绘制训练曲线"""
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].plot(train_loss.mean(1))
    ax[0].set_title("Train Loss Across Epochs")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Loss")

    ax[1].plot(val_loss)
    ax[1].set_title("Val Loss Across Epochs")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Loss")

    plt.tight_layout()
    
    if save_dir:
        save_path = Path(save_dir) / "training_curves.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"训练曲线保存至: {save_path}")
    
    plt.show()