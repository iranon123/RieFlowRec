"""
Efficiency.py - RieFlowRec 效率分析脚本
========================================
独立运行，不修改其他代码文件
用于测量：ODE步数、训练时间、推理时间、GPU显存、性能指标

使用方法:
    python Efficiency.py --dataset Beauty --gpu 0
    python Efficiency.py --dataset Beauty --gpu 0 --compare_baselines
"""

import torch
import numpy as np
import random
import os
import time
import argparse
from tqdm import tqdm
from copy import deepcopy
import warnings

warnings.filterwarnings('ignore')

# 导入项目模块
from Params import parse_args, apply_dataset_config, get_ablation_config
from DataHandler import DataHandler
from Model import GeoFlow, EMA
from Metrics import compute_metrics


def set_seed(seed=2024):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


class EfficiencyAnalyzer:
    """效率分析器"""

    def __init__(self, args, data_handler):
        self.args = args
        self.data = data_handler
        self.device = args.device

    def create_model(self):
        """创建模型实例"""
        ablation_config = get_ablation_config(self.args)
        model = GeoFlow(
            self.args,
            self.data.image_feats,
            self.data.text_feats,
            self.data.pretrained_emb,
            ablation_config=ablation_config
        ).to(self.device)
        return model

    def warmup(self, model, loader, num_batches=10):
        """预热GPU，避免首次运行的额外开销"""
        print("  🔥 Warming up GPU...")
        model.train()
        for i, batch in enumerate(loader):
            if i >= num_batches:
                break
            seqs, mask, time_int, labels, _ = [x.to(self.device) for x in batch]
            with torch.no_grad():
                _ = model(seqs, mask, time_int, labels, mode='train', epoch_ratio=0.5)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def measure_training_time(self, model, loader, optimizer, num_epochs=3):
        """
        测量每轮训练时间
        返回: 平均每轮训练时间（分钟）
        """
        print("  ⏱️  Measuring training time...")
        model.train()
        times = []

        for epoch in range(num_epochs):
            torch.cuda.synchronize()
            start = time.time()

            for batch in loader:
                seqs, mask, time_int, labels, _ = [x.to(self.device) for x in batch]

                loss, _, _ = model(seqs, mask, time_int, labels, mode='train', epoch_ratio=0.5)

                if torch.isfinite(loss):
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.args.grad_clip)
                    optimizer.step()

            torch.cuda.synchronize()
            end = time.time()
            times.append(end - start)
            print(f"      Epoch {epoch + 1}: {times[-1]:.1f}s ({times[-1] / 60:.2f} min)")

        avg_time = sum(times) / len(times)
        return avg_time / 60  # 返回分钟

    def measure_inference_time(self, model, loader, num_batches=100):
        """
        测量每批次推理时间
        返回: 平均每批次推理时间（毫秒）
        """
        print("  ⏱️  Measuring inference time...")
        model.eval()
        times = []

        with torch.no_grad():
            for i, batch in enumerate(loader):
                if i >= num_batches:
                    break

                seqs, mask, time_int, labels, _ = [x.to(self.device) for x in batch]

                torch.cuda.synchronize()
                start = time.time()

                # 执行推理（包含ODE求解）
                logits, _, _ = model(seqs, mask, time_int, labels, mode='test')

                torch.cuda.synchronize()
                end = time.time()

                times.append((end - start) * 1000)  # 转换为毫秒

        avg_time = sum(times) / len(times)
        std_time = np.std(times)
        print(f"      Measured {len(times)} batches: {avg_time:.2f} ± {std_time:.2f} ms")
        return avg_time

    def measure_gpu_memory(self, model, loader):
        """
        测量峰值GPU显存占用
        返回: 峰值显存（GB）
        """
        print("  💾 Measuring GPU memory...")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.args.lr)

        # 执行几个batch的前向+后向
        for i, batch in enumerate(loader):
            if i >= 5:
                break
            seqs, mask, time_int, labels, _ = [x.to(self.device) for x in batch]

            loss, _, _ = model(seqs, mask, time_int, labels, mode='train', epoch_ratio=0.5)

            if torch.isfinite(loss):
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        torch.cuda.synchronize()
        peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)  # GB

        # 也获取当前显存使用
        current_memory = torch.cuda.memory_allocated() / (1024 ** 3)
        print(f"      Peak: {peak_memory:.2f} GB, Current: {current_memory:.2f} GB")

        return peak_memory

    def measure_performance(self, model, loader, ema=None):
        """
        测量模型性能 (HR@10, NDCG@10)
        """
        print("  📊 Measuring performance...")
        if ema:
            ema.apply_shadow(model)

        model.eval()
        all_logits, all_labels, all_inputs = [], [], []

        with torch.no_grad():
            for batch in tqdm(loader, desc="      Evaluating", leave=False):
                seqs, mask, time_int, labels, _ = [x.to(self.device) for x in batch]
                logits, _, _ = model(seqs, mask, time_int, labels, mode='test')
                all_logits.append(logits.cpu())
                all_labels.extend(labels.cpu().numpy())
                all_inputs.append(seqs.cpu())

        metrics = compute_metrics(
            torch.cat(all_logits, dim=0),
            all_labels,
            input_seqs=torch.cat(all_inputs, dim=0),
            topks=[5, 10, 20]
        )

        if ema:
            ema.restore(model)

        return metrics

    def run_full_analysis(self, train_epochs_for_perf=50):
        """
        运行完整的效率分析

        Args:
            train_epochs_for_perf: 为了获得真实性能，需要训练的轮数
        """
        print("\n" + "=" * 70)
        print("🔬 RieFlowRec Efficiency Analysis")
        print("=" * 70)
        print(f"Dataset: {self.args.data}")
        print(f"Device: {self.device}")
        print(f"ODE Steps: {self.args.ode_steps}")
        print(f"Batch Size: {self.args.batch}")
        print("=" * 70)

        # 创建模型
        model = self.create_model()
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n📐 Model Parameters: {n_params / 1e6:.2f}M")

        # 创建优化器
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.args.lr,
            weight_decay=self.args.weight_decay
        )

        # 预热
        self.warmup(model, self.data.train_loader)

        results = {
            'model': 'RieFlowRec',
            'dataset': self.args.data,
            'ode_steps': self.args.ode_steps,
            'params_M': n_params / 1e6,
        }

        # 1. 测量GPU显存
        results['memory_gb'] = self.measure_gpu_memory(model, self.data.train_loader)

        # 重新创建模型（显存测量后状态可能不干净）
        del model, optimizer
        torch.cuda.empty_cache()
        model = self.create_model()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.args.lr,
            weight_decay=self.args.weight_decay
        )

        # 2. 测量训练时间
        results['train_time_min'] = self.measure_training_time(
            model, self.data.train_loader, optimizer, num_epochs=3
        )

        # 3. 测量推理时间
        results['infer_time_ms'] = self.measure_inference_time(
            model, self.data.test_loader, num_batches=100
        )

        # 4. 如果需要真实性能，进行完整训练
        if train_epochs_for_perf > 0:
            print(f"\n  🏋️ Training for {train_epochs_for_perf} epochs to measure performance...")

            # 重新创建模型
            del model, optimizer
            torch.cuda.empty_cache()
            model = self.create_model()
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=self.args.lr,
                weight_decay=self.args.weight_decay
            )
            ema = EMA(model, self.args.ema_decay)

            # 简化训练
            best_score = 0
            best_state = None

            for epoch in range(1, train_epochs_for_perf + 1):
                model.train()
                epoch_loss = 0
                for batch in self.data.train_loader:
                    seqs, mask, time_int, labels, _ = [x.to(self.device) for x in batch]
                    loss, _, _ = model(seqs, mask, time_int, labels, mode='train',
                                       epoch_ratio=epoch / train_epochs_for_perf)
                    if torch.isfinite(loss):
                        optimizer.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), self.args.grad_clip)
                        optimizer.step()
                        ema.update(model)
                        epoch_loss += loss.item()

                # 每10轮验证一次
                if epoch % 10 == 0 or epoch == train_epochs_for_perf:
                    val_metrics = self.measure_performance(model, self.data.val_loader, ema)
                    score = val_metrics['HR@10'] + val_metrics['NDCG@10']
                    print(
                        f"      Epoch {epoch}: HR@10={val_metrics['HR@10']:.4f}, NDCG@10={val_metrics['NDCG@10']:.4f}")

                    if score > best_score:
                        best_score = score
                        best_state = deepcopy(model.state_dict())

            # 加载最佳模型测试
            if best_state:
                model.load_state_dict(best_state)

            test_metrics = self.measure_performance(model, self.data.test_loader)
            results['HR@5'] = test_metrics['HR@5']
            results['HR@10'] = test_metrics['HR@10']
            results['HR@20'] = test_metrics['HR@20']
            results['NDCG@5'] = test_metrics['NDCG@5']
            results['NDCG@10'] = test_metrics['NDCG@10']
            results['NDCG@20'] = test_metrics['NDCG@20']

        # 打印结果
        self.print_results(results)

        return results

    def print_results(self, results):
        """打印效率分析结果"""
        print("\n" + "=" * 70)
        print("📋 Efficiency Analysis Results")
        print("=" * 70)
        print(f"  Model:      {results['model']}")
        print(f"  Dataset:    {results['dataset']}")
        print(f"  Parameters: {results['params_M']:.2f}M")
        print("-" * 70)
        print(f"  ODE Steps:  {results['ode_steps']}")
        print(f"  Train Time: {results['train_time_min']:.1f} min/epoch")
        print(f"  Infer Time: {results['infer_time_ms']:.1f} ms/batch")
        print(f"  GPU Memory: {results['memory_gb']:.1f} GB")

        if 'HR@10' in results:
            print("-" * 70)
            print(f"  HR@5:       {results['HR@5']:.4f}")
            print(f"  HR@10:      {results['HR@10']:.4f}")
            print(f"  HR@20:      {results['HR@20']:.4f}")
            print(f"  NDCG@5:     {results['NDCG@5']:.4f}")
            print(f"  NDCG@10:    {results['NDCG@10']:.4f}")
            print(f"  NDCG@20:    {results['NDCG@20']:.4f}")

        print("=" * 70)

        # 打印LaTeX表格行
        print("\n📝 LaTeX Table Row:")
        if 'HR@10' in results:
            print(f"\\textbf{{{results['model']}}} & \\textbf{{{results['ode_steps']}}} & "
                  f"{results['train_time_min']:.1f} min & {results['infer_time_ms']:.1f} ms & "
                  f"{results['memory_gb']:.1f} GB & \\textbf{{{results['HR@10']:.4f}}} \\\\")
        else:
            print(f"{results['model']} & {results['ode_steps']} & "
                  f"{results['train_time_min']:.1f} min & {results['infer_time_ms']:.1f} ms & "
                  f"{results['memory_gb']:.1f} GB & -- \\\\")


def run_ode_steps_analysis(args, data):
    """
    分析不同ODE步数对效率和性能的影响
    """
    print("\n" + "=" * 70)
    print("🔬 ODE Steps Analysis")
    print("=" * 70)

    steps_list = [5, 10, 20, 50, 100]
    results = []

    for steps in steps_list:
        print(f"\n--- Testing ODE Steps = {steps} ---")
        args.ode_steps = steps

        analyzer = EfficiencyAnalyzer(args, data)
        model = analyzer.create_model()

        # 预热
        analyzer.warmup(model, data.train_loader, num_batches=5)

        # 只测推理时间
        infer_time = analyzer.measure_inference_time(model, data.test_loader, num_batches=50)

        results.append({
            'steps': steps,
            'infer_time_ms': infer_time
        })

        del model
        torch.cuda.empty_cache()

    # 打印汇总
    print("\n" + "=" * 70)
    print("📊 ODE Steps vs Inference Time")
    print("=" * 70)
    print(f"{'Steps':>8} | {'Infer (ms)':>12} | {'Relative':>10}")
    print("-" * 35)
    base_time = results[2]['infer_time_ms']  # steps=20 作为基准
    for r in results:
        relative = r['infer_time_ms'] / base_time
        print(f"{r['steps']:>8} | {r['infer_time_ms']:>12.2f} | {relative:>10.2f}x")

    return results


def main():
    # 解析参数
    parser = argparse.ArgumentParser(description='RieFlowRec Efficiency Analysis')
    parser.add_argument('--dataset', default='Beauty', type=str)
    parser.add_argument('--data', default='beauty', type=str)
    parser.add_argument('--path', default='./Datasets', type=str)
    parser.add_argument('--gpu', default='0', type=str)
    parser.add_argument('--seed', default=2024, type=int)
    parser.add_argument('--train_epochs', default=0, type=int,
                        help='Number of epochs to train for performance measurement (0=skip)')
    parser.add_argument('--analyze_ode_steps', action='store_true',
                        help='Run ODE steps analysis')

    # 模型参数（使用默认值）
    parser.add_argument('--latdim', default=256, type=int)
    parser.add_argument('--max_len', default=50, type=int)
    parser.add_argument('--n_layers', default=3, type=int)
    parser.add_argument('--n_heads', default=4, type=int)
    parser.add_argument('--intent_clusters', default=16, type=int)
    parser.add_argument('--hierarchy_clusters', default=64, type=int)
    parser.add_argument('--dropout', default=0.35, type=float)
    parser.add_argument('--label_smooth', default=0.15, type=float)
    parser.add_argument('--weight_decay', default=0.02, type=float)
    parser.add_argument('--epochs', default=100, type=int)
    parser.add_argument('--batch', default=256, type=int)
    parser.add_argument('--tst_batch', default=512, type=int)
    parser.add_argument('--lr', default=0.001, type=float)
    parser.add_argument('--patience', default=30, type=int)
    parser.add_argument('--grad_clip', default=1.0, type=float)
    parser.add_argument('--ode_steps', default=20, type=int)
    parser.add_argument('--flow_noise_scale', default=0.12, type=float)
    parser.add_argument('--w_flow', default=0.5, type=float)
    parser.add_argument('--w_rec', default=3.0, type=float)
    parser.add_argument('--w_cl', default=0.02, type=float)
    parser.add_argument('--w_align', default=0.2, type=float)
    parser.add_argument('--cl_temperature', default=0.07, type=float)
    parser.add_argument('--temp_infer', default=0.04, type=float)
    parser.add_argument('--aug_prob', default=0.1, type=float)
    parser.add_argument('--use_onecycle', action='store_true', default=True)
    parser.add_argument('--use_cosine', action='store_true', default=False)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--topk', default=[5, 10, 20], type=int, nargs='+')
    parser.add_argument('--ema_decay', default=0.999, type=float)
    parser.add_argument('--min_lr_ratio', default=0.01, type=float)
    parser.add_argument('--warmup_epochs', default=5, type=int)

    # 消融开关
    parser.add_argument('--no_slerp', action='store_true', default=False)
    parser.add_argument('--no_tangent_proj', action='store_true', default=False)
    parser.add_argument('--no_exp_map', action='store_true', default=False)
    parser.add_argument('--no_hierarchy', action='store_true', default=False)
    parser.add_argument('--no_semantic_sched', action='store_true', default=False)
    parser.add_argument('--no_gated_fusion', action='store_true', default=False)
    parser.add_argument('--no_hybrid_pool', action='store_true', default=False)
    parser.add_argument('--no_tangent_noise', action='store_true', default=False)
    parser.add_argument('--no_cl_loss', action='store_true', default=False)
    parser.add_argument('--no_flow', action='store_true', default=False)

    args = parser.parse_args()

    # 处理dataset参数
    if hasattr(args, 'dataset'):
        args.data = args.dataset.lower()

    # 设置设备
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    args.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # 设置随机种子
    set_seed(args.seed)

    # 加载数据
    print(f"\n📂 Loading dataset: {args.data}")
    data = DataHandler(args)
    args.item = data.n_items

    # 运行分析
    if args.analyze_ode_steps:
        run_ode_steps_analysis(args, data)
    else:
        analyzer = EfficiencyAnalyzer(args, data)
        results = analyzer.run_full_analysis(train_epochs_for_perf=args.train_epochs)

    print("\n✅ Efficiency analysis completed!")


if __name__ == '__main__':
    main()