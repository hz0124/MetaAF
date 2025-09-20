"""
MetaAF模型训练脚本
"""

import os
import sys
import argparse
import jax
import jax.numpy as jnp
from metaaf.data import NumpyLoader

# 导入自定义工具函数
from utils_DNS import (
    create_datasets, create_meta_trainer, save_checkpoint, plot_training_curves
)

# 设置CUDA设备
os.environ["CUDA_VISIBLE_DEVICES"] = "4"


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='训练MetaAF模型')
    
    # 数据相关参数
    parser.add_argument('--data_dir', type=str, 
                       default="/home/hanbin/dataset/DNS-Challenge/datasets_fullband/training_set",
                       help='数据集目录路径')
    parser.add_argument('--train_size', type=int, default=5000, help='训练集样本数量')
    parser.add_argument('--val_size', type=int, default=1000, help='验证集样本数量')
    parser.add_argument('--test_size', type=int, default=1000, help='测试集样本数量')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    
    # 训练相关参数
    parser.add_argument('--total_epochs', type=int, default=25, help='训练轮数')
    parser.add_argument('--val_period', type=int, default=10, help='验证周期')
    parser.add_argument('--random_seed', type=int, default=42, help='随机种子')
    
    # 数据集划分比例
    parser.add_argument('--train_ratio', type=float, default=0.7, help='训练集比例')
    parser.add_argument('--val_ratio', type=float, default=0.15, help='验证集比例')
    parser.add_argument('--test_ratio', type=float, default=0.15, help='测试集比例')
    
    # 模型参数
    parser.add_argument('--window_size', type=int, default=64, help='窗口大小')
    parser.add_argument('--hop_size', type=int, default=32, help='跳跃大小')
    parser.add_argument('--h_size', type=int, default=128, help='隐藏层大小')
    parser.add_argument('--n_layers', type=int, default=3, help='网络层数')
    parser.add_argument('--lam_1', type=float, default=1e-2, help='正则化参数')
    
    # 归一化参数
    parser.add_argument('--normalization_method', type=str, default='fixed_range',
                       choices=['fixed_range', 'max_abs', 'zscore', 'minmax'],
                       help='音频归一化方法')
    parser.add_argument('--fixed_val', type=float, default=32768.0, 
                       help='fixed_range方法的固定值')
    parser.add_argument('--min_val', type=float, default=-1.0,
                       help='minmax方法的最小值')
    parser.add_argument('--max_val', type=float, default=1.0,
                       help='minmax方法的最大值')

    # 保存路径
    parser.add_argument('--save_dir', type=str, 
                       default="/home/hanbin/meta_af/MetaAF/examples_mine/result/model",
                       help='模型保存目录')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("=" * 60)
    print("MetaAF 模型训练")
    print("=" * 60)
    
    # 配置参数
    filter_kwargs = {
        "n_frames": 1,
        "n_in_chan": 1,
        "n_out_chan": 1,
        "window_size": args.window_size,
        "hop_size": args.hop_size,
        "pad_size": 0,
        "is_real": True,
    }

    optimizer_kwargs = {
        "h_size": args.h_size,
        "n_layers": args.n_layers,
        "lam_1": args.lam_1,
        "input_transform": "log1p",
    }

    # 配置归一化参数
    normalization_params = {}
    if args.normalization_method == 'fixed_range':
        normalization_params['fixed_val'] = args.fixed_val
    elif args.normalization_method == 'minmax':
        normalization_params['min_val'] = args.min_val
        normalization_params['max_val'] = args.max_val
    
    normalization_config = {
        'method': args.normalization_method,
        'params': normalization_params
    }
    
    print("训练配置:")
    print(f"  数据目录: {args.data_dir}")
    print(f"  训练样本数: {args.train_size}")
    print(f"  验证样本数: {args.val_size}")
    print(f"  测试样本数: {args.test_size}")
    print(f"  批次大小: {args.batch_size}")
    print(f"  训练轮数: {args.total_epochs}")
    print(f"  归一化方法: {args.normalization_method}")
    if normalization_params:
        print(f"  归一化参数: {normalization_params}")
    print(f"  过滤器参数: {filter_kwargs}")
    print(f"  优化器参数: {optimizer_kwargs}")
    print()
    
    # 创建数据集
    print("创建数据集...")
    dataset_train, dataset_val, dataset_test = create_datasets(
        data_dir=args.data_dir,
        filter_kwargs=filter_kwargs,
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.random_seed,
        normalization_method=args.normalization_method,
        **normalization_params
    )
    
    # 创建数据加载器
    train_loader = NumpyLoader(dataset_train, batch_size=args.batch_size)
    val_loader = NumpyLoader(dataset_val, batch_size=args.batch_size)
    test_loader = NumpyLoader(dataset_test, batch_size=args.batch_size)
    
    print(f"数据加载器创建完成:")
    print(f"  训练集批次数: {len(train_loader)}")
    print(f"  验证集批次数: {len(val_loader)}")
    print(f"  测试集批次数: {len(test_loader)}")
    print()
    
    # 创建训练系统
    print("创建MetaAF训练系统...")
    system = create_meta_trainer(
        filter_kwargs=filter_kwargs,
        optimizer_kwargs=optimizer_kwargs,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader
    )
    print("训练系统创建完成")
    print()
    
    # 开始训练
    print("开始训练...")
    key = jax.random.PRNGKey(args.random_seed)
    key, subkey = jax.random.split(key)
    
    outer_learned, (train_loss, val_loss) = system.train(
        total_epochs=args.total_epochs, 
        val_period=args.val_period, 
        key=subkey
    )
    
    print("训练完成!")
    print(f"最终训练损失: {train_loss.mean(1)[-1]:.6f}")
    print(f"最终验证损失: {val_loss[-1]:.6f}")
    print()
    
    # 保存checkpoint
    print("保存checkpoint...")
    dataset_config = {
        "N": 4096,
        "hop_size_train": 2048,
        "hop_size_val": 4096,
        "train_size": len(dataset_train),
        "val_size": len(dataset_val),
        "test_size": len(dataset_test)
    }
    
    result_dir = save_checkpoint(
        outer_learned=outer_learned,
        train_loss=train_loss,
        val_loss=val_loss,
        filter_kwargs=filter_kwargs,
        optimizer_kwargs=optimizer_kwargs,
        dataset_config=dataset_config,
        data_dir=args.data_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        total_epochs=args.total_epochs,
        batch_size=args.batch_size,
        random_seed=args.random_seed,
        normalization_config=normalization_config,
        base_dir=args.save_dir
    )
    
    # 绘制并保存训练曲线
    print("生成训练曲线...")
    plot_training_curves(train_loss, val_loss, save_dir=result_dir)
    
    print("=" * 60)
    print("训练完成!")
    print(f"Checkpoint保存至: {result_dir}")
    print("要评估模型，请运行:")
    print(f"python eval.py --checkpoint_dir {result_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
