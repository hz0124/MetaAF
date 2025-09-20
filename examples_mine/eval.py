"""
MetaAF模型评估脚本
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
import jax.numpy as jnp
from scipy.io import wavfile
from sklearn.metrics import mean_squared_error, mean_absolute_error

import warnings
warnings.filterwarnings("ignore", category=FutureWarning, message=".*jax.tree_map is deprecated.*")

# 导入自定义工具函数
from utils_DNS import (
    DNSNoisyDatasetSegmented, create_meta_trainer, load_checkpoint, 
    list_available_checkpoints, save_audio_samples, AudioNormalizer
)
from metaaf.data import NumpyLoader

# 设置CUDA设备
os.environ["CUDA_VISIBLE_DEVICES"] = "4"


class ModelEvaluator:
    def __init__(self, checkpoint_dir, data_dir, batch_size=32):
        """
        初始化模型评估器
        
        Args:
            checkpoint_dir: checkpoint目录路径
            data_dir: 数据集根目录
            batch_size: 批次大小
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.data_dir = data_dir
        self.batch_size = batch_size

        # 加载checkpoint
        self.outer_learned, self.config = load_checkpoint(self.checkpoint_dir)
        
        dataset_config = self.config['dataset_config']
        normalization_config = self.config.get('normalization_config', {'method': 'fixed_range', 'params': {'fixed_val': 32768.0}})

        # 创建与训练时相同的归一化器
        self.normalizer = AudioNormalizer(
            method=normalization_config['method'], 
            **normalization_config.get('params', {})
        )

        self.test_dataset = DNSNoisyDatasetSegmented(
            self.data_dir,
            N=dataset_config['N'],
            hop_size=dataset_config['N'],  # 测试时无重叠
            total_size=None,  # 使用全部测试数据
            file_split='test',
            train_ratio=self.config['train_ratio'],
            val_ratio=self.config['val_ratio'],
            test_ratio=self.config['test_ratio'],
            random_seed=self.config['random_seed'],
            normalizer=self.normalizer  # 使用相同的归一化器
        )

        # 重建系统
        self.system = self._rebuild_system()
        
        print(f"成功初始化评估器，checkpoint: {self.checkpoint_dir.name}")
        print(f"使用归一化方法: {normalization_config['method']}")

    def _rebuild_system(self):
        """根据配置重建训练系统"""
        # 从配置中获取参数
        filter_kwargs = self.config['filter_kwargs']
        optimizer_kwargs = self.config['optimizer_kwargs']
        
        test_loader = NumpyLoader(self.test_dataset, batch_size=self.batch_size)
        
        # 重建系统
        system = create_meta_trainer(
            filter_kwargs=filter_kwargs,
            optimizer_kwargs=optimizer_kwargs,
            train_loader=None,  # 评估时不需要
            val_loader=None,
            test_loader=test_loader,
        )
        
        return system
    
    def evaluate_on_test_set_batch(self, save_audio_samples_flag=True, num_audio_samples=5):
        """在测试集上评估模型性能（批量优化版本）"""
        print("正在评估测试集...")
        
        all_predictions_original = []  # 反归一化后的预测
        all_targets_original = []     # 原始目标音频
        all_mse_losses = []
        all_mae_losses = []
        sample_files = []
        
        for batch_idx, batch in enumerate(self.system.test_loader):
            print(f"处理批次 {batch_idx + 1}/{len(self.system.test_loader)}")

            # 将batch数据转换为JAX数组
            batch_jax = {}
            batch_jax["signals"] = {k: jnp.array(v) for k, v in batch["signals"].items()}
            batch_jax["metadata"] = batch.get("metadata", {})
            
            # 批量推理 - 直接处理整个batch
            pred, aux = self.system.infer(batch_jax, self.outer_learned)
            
            # 获取归一化后的预测和目标
            normalized_predictions = np.array(pred[:, :, 0])  # [batch_size, seq_len]

             # 反归一化预测结果和计算指标
            for i in range(normalized_predictions.shape[0]):
                clean_stats_batch = batch["metadata"]["clean_stats"]
    
                # 重构clean_stats为单个样本的格式
                clean_stats = {}
                for key, value in clean_stats_batch.items():
                    if isinstance(value, (list, np.ndarray)) and len(value) > i:
                        clean_stats[key] = value[i]
                    else:
                        clean_stats[key] = value
                
                # 为denormalize方法添加method信息
                method_mapping = {0: 'fixed_range', 1: 'max_abs', 2: 'zscore', 3: 'minmax'}
                clean_stats['method'] = method_mapping.get(clean_stats.get('method_id', 2), 'zscore')
                
                # 反归一化预测结果
                prediction_original = self.normalizer.denormalize(
                    normalized_predictions[i], clean_stats
                )
                
                # 获取原始目标音频
                original_clean_batch = batch["metadata"]["original_clean"]
                if isinstance(original_clean_batch, (list, np.ndarray)):
                    target_original = original_clean_batch[i]
                else:
                    target_original = original_clean_batch
                
                # 确保长度一致
                min_len = min(len(prediction_original), len(target_original))
                prediction_original = prediction_original[:min_len]
                target_original = target_original[:min_len]
                
                # 计算指标（基于原始音频）
                mse = mean_squared_error(target_original, prediction_original)
                mae = mean_absolute_error(target_original, prediction_original)
                
                all_predictions_original.append(prediction_original)
                all_targets_original.append(target_original)
                all_mse_losses.append(mse)
                all_mae_losses.append(mae)
                
                # 保存少量样本用于快速验证（原始音频）
                if save_audio_samples_flag and len(sample_files) < num_audio_samples:
                    original_noisy = batch["metadata"]["original_noisy"][i]
                    
                    sample_files.append({
                        'noisy': original_noisy[:min_len],
                        'clean': target_original,
                        'enhanced': prediction_original,
                        'metadata': batch.get("metadata", {})
                    })
        
        return self._calculate_metrics(all_predictions_original, all_targets_original, 
                                       all_mse_losses, all_mae_losses, sample_files)
       
    def _calculate_metrics(self, predictions, targets, mse_losses, mae_losses, sample_files):
        """计算评估指标"""
        # 基本统计
        overall_mse = np.mean(mse_losses)
        overall_mae = np.mean(mae_losses)
        overall_std_mse = np.std(mse_losses)
        
        # 计算SNR改善
        def calculate_snr(clean, noisy_or_enhanced):
            signal_power = np.mean(clean ** 2)
            noise_power = np.mean((clean - noisy_or_enhanced) ** 2)
            return 10 * np.log10(signal_power / (noise_power + 1e-10))
        
        snr_improvements = []
        for sample in sample_files:
            snr_noisy = calculate_snr(sample['clean'], sample['noisy'])
            snr_enhanced = calculate_snr(sample['clean'], sample['enhanced'])
            snr_improvements.append(snr_enhanced - snr_noisy)
        
        # 计算动态范围统计
        clean_ranges = [np.max(t) - np.min(t) for t in targets]
        pred_ranges = [np.max(p) - np.min(p) for p in predictions]

        # 打印结果
        print(f"\n=== 测试集评估结果 ===")
        print(f"样本数量: {len(mse_losses)}")
        print(f"平均MSE: {overall_mse:.6f} ± {overall_std_mse:.6f}")
        print(f"平均MAE: {overall_mae:.6f}")
        if snr_improvements:
            print(f"平均SNR改善: {np.mean(snr_improvements):.2f} dB")
        print(f"目标音频动态范围: {np.mean(clean_ranges):.2f} ± {np.std(clean_ranges):.2f}")
        print(f"预测音频动态范围: {np.mean(pred_ranges):.2f} ± {np.std(pred_ranges):.2f}")
        
        return {
            'predictions': predictions,
            'targets': targets,
            'mse_losses': mse_losses,
            'mae_losses': mae_losses,
            'sample_files': sample_files,
            'overall_mse': overall_mse,
            'overall_mae': overall_mae,
            'snr_improvements': snr_improvements,
            'clean_ranges': clean_ranges,
            'pred_ranges': pred_ranges
        }
    
    def save_results(self, results, save_dir=None):
        """保存评估结果"""
        if save_dir is None:
            save_dir = self.checkpoint_dir / "evaluation_results"
        else:
            save_dir = Path(save_dir)
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存数值结果
        import json
        numerical_results = {
            'overall_mse': float(results['overall_mse']),
            'overall_mae': float(results['overall_mae']),
            'mse_std': float(np.std(results['mse_losses'])),
            'snr_improvements': [float(x) for x in results['snr_improvements']],
            'mean_snr_improvement': float(np.mean(results['snr_improvements'])) if results['snr_improvements'] else 0.0,
            'individual_mse': [float(x) for x in results['mse_losses']],
            'individual_mae': [float(x) for x in results['mae_losses']],
            'clean_range_mean': float(np.mean(results['clean_ranges'])),
            'clean_range_std': float(np.std(results['clean_ranges'])),
            'pred_range_mean': float(np.mean(results['pred_ranges'])),
            'pred_range_std': float(np.std(results['pred_ranges'])),
            'evaluation_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'checkpoint_name': self.checkpoint_dir.name,
            'normalization_method': self.normalizer.method
        }
        
        with open(save_dir / "test_results.json", 'w') as f:
            json.dump(numerical_results, f, indent=2)
        
        print(f"数值结果保存至: {save_dir / 'test_results.json'}")
        return save_dir
    
    def plot_results(self, results, save_dir):
        """生成可视化结果"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 1. MSE分布
        axes[0, 0].hist(results['mse_losses'], bins=50, alpha=0.7, color='blue')
        axes[0, 0].set_title('MSE Loss Distribution')
        axes[0, 0].set_xlabel('MSE')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].axvline(results['overall_mse'], color='red', linestyle='--', 
                           label=f'Mean: {results["overall_mse"]:.6f}')
        axes[0, 0].legend()
        
        # 2. SNR改善
        if results['snr_improvements']:
            axes[0, 1].bar(range(len(results['snr_improvements'])), results['snr_improvements'])
            axes[0, 1].set_title('SNR Improvement by Sample')
            axes[0, 1].set_xlabel('Sample Index')
            axes[0, 1].set_ylabel('SNR Improvement (dB)')
            axes[0, 1].axhline(np.mean(results['snr_improvements']), color='red', linestyle='--',
                               label=f'Mean: {np.mean(results["snr_improvements"]):.2f} dB')
            axes[0, 1].legend()
        
        # 3. 动态范围比较
        axes[0, 2].scatter(results['clean_ranges'], results['pred_ranges'], alpha=0.6)
        axes[0, 2].plot([0, max(results['clean_ranges'])], [0, max(results['clean_ranges'])], 'r--')
        axes[0, 2].set_xlabel('Target Range')
        axes[0, 2].set_ylabel('Prediction Range')
        axes[0, 2].set_title('Dynamic Range Comparison')
        
        # 4. 预测vs真实散点图
        sample_indices = np.random.choice(len(results['predictions']), min(1000, len(results['predictions'])), replace=False)
        pred_samples = np.concatenate([results['predictions'][i] for i in sample_indices])
        target_samples = np.concatenate([results['targets'][i] for i in sample_indices])
        
        axes[1, 0].scatter(target_samples, pred_samples, alpha=0.5, s=1)
        min_val, max_val = min(target_samples.min(), pred_samples.min()), max(target_samples.max(), pred_samples.max())
        axes[1, 0].plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction')
        axes[1, 0].set_xlabel('Target')
        axes[1, 0].set_ylabel('Prediction')
        axes[1, 0].set_title('Prediction vs Target (Original Scale)')
        axes[1, 0].legend()
        
        # 5. 示例波形
        if results['sample_files']:
            sample = results['sample_files'][0]
            time_axis = np.arange(len(sample['clean'])) / 16000
            
            axes[1, 1].plot(time_axis, sample['noisy'], alpha=0.7, label='Noisy', linewidth=0.8)
            axes[1, 1].plot(time_axis, sample['clean'], alpha=0.7, label='Clean', linewidth=0.8)
            axes[1, 1].plot(time_axis, sample['enhanced'], alpha=0.7, label='Enhanced', linewidth=0.8)
            axes[1, 1].set_xlabel('Time (s)')
            axes[1, 1].set_ylabel('Amplitude (Original Scale)')
            axes[1, 1].set_title('Sample Waveform Comparison')
            axes[1, 1].legend()
            
        # 6. 误差分析
        errors = [np.abs(results['predictions'][i] - results['targets'][i]) for i in range(min(100, len(results['predictions'])))]
        error_means = [np.mean(e) for e in errors]
        axes[1, 2].hist(error_means, bins=30, alpha=0.7, color='orange')
        axes[1, 2].set_title('Mean Absolute Error Distribution')
        axes[1, 2].set_xlabel('Mean Absolute Error')
        axes[1, 2].set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig(save_dir / "evaluation_visualization.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"可视化结果保存至: {save_dir / 'evaluation_visualization.png'}")

    def process_full_audio_files(self, num_files=5, save_dir=None):
        """
        处理完整的音频文件，生成可听的增强音频
        
        Args:
            num_files: 要处理的完整音频文件数量
            save_dir: 保存目录
        """
        print(f"开始处理 {num_files} 个完整音频文件...")
        
        if save_dir is None:
            save_dir = self.checkpoint_dir / "enhanced_audio"
        else:
            save_dir = Path(save_dir)
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # 随机选择一些文件ID进行处理
        selected_fileids = np.random.choice(self.test_dataset.fileids, 
                                        min(num_files, len(self.test_dataset.fileids)), 
                                        replace=False)
        
        for file_idx, fileid in enumerate(selected_fileids):
            print(f"处理文件 {file_idx + 1}/{len(selected_fileids)}: fileid_{fileid}")
            
            try:
                # 加载完整音频文件
                clean_file = os.path.join(self.test_dataset.clean_dir, f"clean_fileid_{fileid}.wav")
                noisy_files = [f for f in os.listdir(self.test_dataset.noisy_dir) if f"fileid_{fileid}" in f]
                
                if not noisy_files:
                    print(f"找不到 fileid_{fileid} 对应的 noisy 文件，跳过")
                    continue
                    
                noisy_file = os.path.join(self.test_dataset.noisy_dir, noisy_files[0])
                
                # 加载音频
                clean_audio_original, _ = self.test_dataset.load_audio_scipy(clean_file)
                noisy_audio_original, sr = self.test_dataset.load_audio_scipy(noisy_file)
                
                if clean_audio_original is None or noisy_audio_original is None:
                    print(f"无法加载 fileid_{fileid} 的音频文件，跳过")
                    continue
                
                # 分段处理音频（避免内存不足）
                segment_length = 4096
                hop_size = 4096  # 无重叠处理
                enhanced_segments_original = []
                
                for start_idx in range(0, len(noisy_audio_original) - segment_length + 1, hop_size):
                    end_idx = start_idx + segment_length
                    
                    # 准备输入数据（原始音频）
                    noisy_segment_original = noisy_audio_original[start_idx:end_idx]
                    clean_segment_original = clean_audio_original[start_idx:end_idx]
                    
                    # 归一化音频段
                    noisy_normalized, noisy_stats = self.normalizer.normalize(noisy_segment_original)
                    clean_normalized, clean_stats = self.normalizer.normalize(clean_segment_original)
                    
                    # 构造batch格式的数据
                    batch_data = {
                        "signals": {
                            "u": jnp.array(noisy_normalized[None, :, None]),  # [1, seq_len, 1]
                            "d": jnp.array(clean_normalized[None, :, None])   # [1, seq_len, 1]
                        },
                        "metadata": {}
                    }
                    
                    # 模型推理
                    pred, aux = self.system.infer(batch_data, self.outer_learned)
                    enhanced_normalized = np.array(pred[0, :, 0])  # 提取结果
                    
                    # 反归一化增强结果
                    enhanced_segment_original = self.normalizer.denormalize(enhanced_normalized, clean_stats)
                    enhanced_segments_original.append(enhanced_segment_original)
                
                # 拼接所有片段
                enhanced_audio_original = np.concatenate(enhanced_segments_original)
                
                # 确保长度一致（可能有轻微差异）
                min_length = min(len(clean_audio_original), len(noisy_audio_original), len(enhanced_audio_original))
                clean_audio_original = clean_audio_original[:min_length]
                noisy_audio_original = noisy_audio_original[:min_length]
                enhanced_audio_original = enhanced_audio_original[:min_length]
                
                # 归一化音频到合理范围用于保存
                def normalize_for_saving(audio, target_max=0.9):
                    max_val = np.max(np.abs(audio))
                    if max_val > 0:
                        audio = audio * (target_max / max_val)
                    return audio
                
                clean_norm = normalize_for_saving(clean_audio_original)
                noisy_norm = normalize_for_saving(noisy_audio_original)
                enhanced_norm = normalize_for_saving(enhanced_audio_original)
                
                # 保存为wav文件
                wavfile.write(
                    save_dir / f"fileid_{fileid}_clean.wav", 
                    sr, 
                    (clean_norm * 32767).astype(np.int16)
                )
                wavfile.write(
                    save_dir / f"fileid_{fileid}_noisy.wav", 
                    sr, 
                    (noisy_norm * 32767).astype(np.int16)
                )
                wavfile.write(
                    save_dir / f"fileid_{fileid}_enhanced.wav", 
                    sr, 
                    (enhanced_norm * 32767).astype(np.int16)
                )
                
                # 计算和保存质量指标（基于原始音频）
                mse = mean_squared_error(clean_audio_original, enhanced_audio_original)
                mae = mean_absolute_error(clean_audio_original, enhanced_audio_original)
                
                # 计算SNR
                def calculate_snr(clean, noisy_or_enhanced):
                    signal_power = np.mean(clean ** 2)
                    noise_power = np.mean((clean - noisy_or_enhanced) ** 2)
                    return 10 * np.log10(signal_power / (noise_power + 1e-10))
                
                snr_noisy = calculate_snr(clean_audio_original, noisy_audio_original)
                snr_enhanced = calculate_snr(clean_audio_original, enhanced_audio_original)
                snr_improvement = snr_enhanced - snr_noisy
                
                print(f"  文件长度: {len(clean_audio_original)/sr:.2f} 秒")
                print(f"  MSE (原始): {mse:.6f}")
                print(f"  SNR改善: {snr_improvement:.2f} dB")
                
            except Exception as e:
                print(f"处理 fileid_{fileid} 时出错: {e}")
                continue
        
        print(f"\n完整音频处理完成!")
        print(f"结果保存在: {save_dir}")
        print(f"每个文件包含三个版本:")
        print(f"  - *_clean.wav: 目标纯净音频")
        print(f"  - *_noisy.wav: 原始带噪音频")
        print(f"  - *_enhanced.wav: 模型增强后音频")
        print(f"所有评估指标基于反归一化后的原始音频计算")
        
        return save_dir

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='评估MetaAF模型')
    parser.add_argument('--checkpoint_dir', type=str, help='Checkpoint目录路径')
    parser.add_argument('--data_dir', type=str, 
                       default="/home/hanbin/dataset/DNS-Challenge/datasets_fullband/training_set",
                       help='数据集目录路径')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--num_audio_samples', type=int, default=5, help='保存的短音频样本数量')
    parser.add_argument('--num_full_files', type=int, default=5, help='要处理的完整音频文件数量')
    parser.add_argument('--list_checkpoints', action='store_true', help='列出所有可用的checkpoints')
    parser.add_argument('--skip_full_audio', action='store_true', help='跳过完整音频文件处理')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("=" * 60)
    print("MetaAF 模型评估")
    print("=" * 60)
    
    # 列出可用checkpoints
    if args.list_checkpoints:
        list_available_checkpoints()
        return
    
    # 检查checkpoint目录
    if not args.checkpoint_dir:
        print("请指定checkpoint目录或使用 --list_checkpoints 查看可用选项")
        return
    
    try:
        # 初始化评估器
        evaluator = ModelEvaluator(args.checkpoint_dir, args.data_dir, args.batch_size)
        
        print("\n=== 第一阶段：批量评估性能指标 ===")
        # 使用优化后的批量评估
        results = evaluator.evaluate_on_test_set_batch(num_audio_samples=args.num_audio_samples)
        
        # 保存结果
        save_dir = evaluator.save_results(results)
        
        # 保存短音频样本用于快速验证
        if results['sample_files']:
            print("\n保存短音频片段用于快速验证...")
            save_audio_samples(results['sample_files'], save_dir / "quick_samples")
        
        # 生成可视化
        evaluator.plot_results(results, save_dir)
        
        if not args.skip_full_audio:  # ✅ 添加条件检查
            print("\n=== 第二阶段：处理完整音频文件 ===")
            # 处理完整音频文件
            enhanced_audio_dir = evaluator.process_full_audio_files(
                num_files=args.num_full_files,  # ✅ 使用 args.num_full_files 而不是硬编码的5
                save_dir=save_dir / "enhanced_audio"
            )
        else:
            print("\n跳过完整音频文件处理")
            enhanced_audio_dir = None
        
        print("=" * 60)
        print("评估完成!")
        print(f"评估结果保存在: {save_dir}")
        if enhanced_audio_dir:
            print(f"完整音频文件保存在: {enhanced_audio_dir}")
        print("所有评估基于反归一化后的原始音频进行，确保公平比较")
        print("=" * 60)
        
    except Exception as e:
        print(f"评估过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()