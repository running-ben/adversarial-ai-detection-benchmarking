# -*- coding: utf-8 -*-
"""
MGT 对抗样本数据集构建 - 主入口
===============================
整合四个攻击模块，输出合并结果。

用法:
    # 小批量测试（默认10条，仅字符级）
    python build_dataset.py --batch 10

    # 完整构建（所有层级，所有强度）
    python build_dataset.py --full --all-levels

    # 指定子数据集 + 单强度
    python build_dataset.py --subset open_qa --batch 20 --level medium

    # 指定子数据集 + 低/中/高三档全部输出
    python build_dataset.py --subset open_qa --batch 20 --all-levels

    # 完整构建 + 多层级
    python build_dataset.py --full --all-levels --attack char word sentence llm
"""
import os
import sys
import json
import argparse
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Tuple

# Windows UTF-8
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# 可用攻击层级
AVAILABLE_ATTACKS = ['char', 'word', 'sentence', 'llm']

# 子数据集
SUBSETS = ['open_qa', 'baike', 'finance', 'law', 'medicine',
           'nlpcc_dbqa', 'psychology']

# 强度预设说明
LEVEL_HELP = {
    'low':    '标点10% + 零宽0.5% + 形近0.05% + 繁简0.5%',
    'medium': '标点30% + 零宽2.0% + 形近0.2% + 繁简2.0%',
    'high':   '标点60% + 零宽5.0% + 形近0.5% + 繁简5.0%',
}

# 输出目录
OUTPUT_DIR = Path(__file__).parent.parent / 'output'

# ============================================================
# 攻击模块调用
# ============================================================
def run_char_attack(subset: str, batch: int, seed: int, level: str,
                    attacks: List[str], ts: str) -> str:
    """运行字符级攻击，返回输出文件路径"""
    from character_attack import run as char_run
    subset_name = subset or 'all'
    output = f"output/char_{level}_{subset_name}_{ts}.json"
    return char_run(subset=subset, batch=batch, output=output,
                    seed=seed, level=level)


def run_word_attack(subset: str, batch: int, seed: int, level: str,
                    attacks: List[str], ts: str) -> str:
    """运行词汇级攻击，返回输出文件路径"""
    from word_attack import run as word_run
    subset_name = subset or 'all'
    output = f"output/word_{level}_{subset_name}_{ts}.json"
    return word_run(subset=subset, batch=batch, output=output,
                    seed=seed, level=level)


def run_sentence_attack(subset: str, batch: int, seed: int, level: str,
                        attacks: List[str], ts: str, use_llm: bool = False) -> str:
    """运行句子级攻击，返回输出文件路径"""
    from sentence_attack import run as sentence_run
    subset_name = subset or 'all'
    output = f"output/sentence_{level}_{subset_name}_{ts}.json"
    return sentence_run(subset=subset, batch=batch, output=output,
                        seed=seed, level=level, use_llm=use_llm)


def run_llm_attack(subset: str, batch: int, seed: int, level: str,
                   attacks: List[str], ts: str) -> str:
    """运行LLM级攻击，返回输出文件路径"""
    from llm_attack import run as llm_run
    subset_name = subset or 'all'
    output = f"output/llm_{level}_{subset_name}_{ts}.json"
    return llm_run(subset=subset, batch=batch, output=output,
                   seed=seed, level=level)


# ============================================================
# 结果合并
# ============================================================
def load_results(path: str) -> List[Dict]:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def merge_results(result_paths: List[str], output: str) -> int:
    """将多个结果文件合并为一个，返回总样本数"""
    all_results = []
    for path in result_paths:
        if path and os.path.exists(path):
            all_results.extend(load_results(path))

    if not all_results:
        print("[Merge] 没有可合并的结果")
        return 0

    os.makedirs(os.path.dirname(output) or '.', exist_ok=True)
    with open(output, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    return len(all_results)


# ============================================================
# 结果统计
# ============================================================
def print_summary(results: List[Dict], title: str = "攻击结果汇总"):
    if not results:
        print(f"[{title}] 无数据")
        return

    total = len(results)
    human = [r for r in results if r.get('label') == 0]
    ai = [r for r in results if r.get('label') == 1]
    changed = sum(1 for r in results if r.get('changed', False))

    by_type = {}
    for r in results:
        at = r.get('attack_type', 'unknown')
        by_type.setdefault(at, []).append(r)

    by_level = {}
    for r in results:
        lv = r.get('level', 'unknown')
        by_level.setdefault(lv, []).append(r)

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    print(f"总样本数:     {total}")
    print(f"人类回答:     {len(human)} 条")
    print(f"AI回答:       {len(ai)} 条")
    print(f"变化样本:     {changed} 条")

    if total > 0:
        avg_sim = sum(r.get('similarity_score', 0) for r in results) / total
        avg_str = sum(r.get('attack_strength', 0) for r in results) / total
        print(f"平均相似度:   {avg_sim:.2%}")
        print(f"平均攻击强度: {avg_str:.2%}")

    if by_level:
        print("\n按强度:")
        for lv, items in sorted(by_level.items()):
            n = len(items)
            if n > 0:
                s = sum(r.get('similarity_score', 0) for r in items) / n
                t = sum(r.get('attack_strength', 0) for r in items) / n
                print(f"  {lv.upper()}: {n} 条 (相似度 {s:.2%} / 强度 {t:.2%})")

    if by_type:
        print("\n按攻击类型:")
        for atype, items in sorted(by_type.items()):
            n = len(items)
            if n > 0:
                s = sum(r.get('similarity_score', 0) for r in items) / n
                t = sum(r.get('attack_strength', 0) for r in items) / n
                print(f"  {atype}: {n} 条 (相似度 {s:.2%} / 强度 {t:.2%})")

    print("=" * 60)


# ============================================================
# 单次攻击运行（供 --all-levels 内部调用）
# ============================================================
def run_single_attack(attacks: List[str], subset: str, batch: int,
                      seed: int, level: str, ts: str,
                      skip_llm: bool = False) -> Tuple[List[str], List[Dict]]:
    """
    运行指定强度的攻击，返回 (result_paths, all_results)
    """
    result_paths = []

    for atype in attacks:
        label = f"{atype}({level.upper()})"
        print(f"\n>>> 运行 {label}...")

        try:
            if atype == 'char':
                path = run_char_attack(subset, batch, seed, level, attacks, ts)
            elif atype == 'word':
                path = run_word_attack(subset, batch, seed, level, attacks, ts)
            elif atype == 'sentence':
                use_llm = not skip_llm and 'llm' not in attacks
                path = run_sentence_attack(subset, batch, seed, level,
                                            attacks, ts, use_llm=use_llm)
            elif atype == 'llm':
                path = run_llm_attack(subset, batch, seed, level, attacks, ts)
            else:
                path = None

            if path and os.path.exists(path):
                result_paths.append(path)
                count = len(load_results(path))
                print(f"    ✓ {label} 完成: {count} 条")
            else:
                print(f"    ✗ {label} 无输出")

        except Exception as e:
            print(f"    ✗ {label} 失败: {e}")

    all_results = []
    for p in result_paths:
        all_results.extend(load_results(p))

    return result_paths, all_results


# ============================================================
# 主入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description='MGT对抗样本数据集构建 - 主入口',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 低强度测试（默认）
  python build_dataset.py --batch 10

  # 单强度完整构建
  python build_dataset.py --full --level high --attack char word sentence

  # ★ 一次性输出低/中/高三档对抗样本
  python build_dataset.py --subset open_qa --batch 50 --all-levels

  # ★ 全量 + 三档（最终推荐用法）
  python build_dataset.py --full --all-levels --attack char word sentence llm

  # 指定子集
  python build_dataset.py --subset open_qa --level medium --batch 50 --attack char word
        """
    )

    parser.add_argument('--subset', '-s', choices=SUBSETS, default=None,
                        help='子数据集 (默认: all)')
    parser.add_argument('--batch', '-b', type=int, default=10,
                        help='最大条数 (默认: 10, --full 时忽略)')
    parser.add_argument('--full', '-f', action='store_true',
                        help='完整构建 (所有数据)')
    parser.add_argument('--attack', '-a', nargs='+',
                        choices=AVAILABLE_ATTACKS,
                        default=['char'],
                        help='启用的攻击层级 (默认: char)')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子 (默认: 42)')
    parser.add_argument('--level', '-l', choices=['low', 'medium', 'high'],
                        default='low',
                        help='攻击强度 (默认: low, 被 --all-levels 覆盖)')
    parser.add_argument('--all-levels', action='store_true',
                        help='★ 一次性输出低/中/高三档对抗样本 (生成3个文件)')
    parser.add_argument('--output', '-o', default=None,
                        help='最终输出文件路径 (单强度模式)')
    parser.add_argument('--no-llm-fallback', action='store_true',
                        help='sentence 攻击时不使用 LLM fallback')

    args = parser.parse_args()

    subset = args.subset
    batch = None if args.full else args.batch
    attacks = args.attack
    seed = args.seed
    all_levels = args.all_levels
    skip_llm = args.no_llm_fallback

    subset_name = subset or 'all'

    print("=" * 60)
    print("MGT 对抗样本数据集构建")
    print("=" * 60)
    print(f"子数据集:    {subset_name}")
    print(f"数据量:      {batch or '全部'}")
    print(f"攻击层级:    {', '.join(attacks)}")
    print(f"随机种子:    {seed}")
    if all_levels:
        print(f"攻击强度:    LOW + MEDIUM + HIGH ★")
    else:
        print(f"攻击强度:    {args.level.upper()} — {LEVEL_HELP[args.level]}")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if all_levels:
        # ================================================
        # ★★★ --all-levels 模式：依次跑低/中/高三档 ★★★
        # ================================================
        print("\n★ --all-levels 模式：低/中/高三档全部运行\n")

        for level in ['low', 'medium', 'high']:
            print(f"\n{'#' * 60}")
            print(f"# {level.upper()} 强度")
            print(f"{'#' * 60}")
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            paths, results = run_single_attack(
                attacks, subset, batch, seed, level, ts,
                skip_llm=skip_llm
            )

            if not paths:
                print(f"  [{level.upper()}] 无成功输出，跳过合并")
                continue

            # 每个强度单独合并一个文件
            merge_output = f"output/mgt_adv_{level}_{subset_name}.json"
            total = merge_results(paths, merge_output)
            print(f"\n  [{level.upper()}] 合并完成: {total} 条 → {merge_output}")
            print_summary(results, title=f"[{level.upper()}] {subset_name} 攻击结果")

            # 两次运行之间稍作停顿（避免 API 速率限制）
            if level != 'high':
                print("\n  等待 2 秒后继续下一档...")
                time.sleep(2)

        # 最终汇总
        print("\n\n" + "★" * 60)
        print("★ 全三档完成！")
        print("★" * 60)
        print(f"\n输出文件（按强度分）:")
        for lvl in ['low', 'medium', 'high']:
            out_path = f"output/mgt_adv_{lvl}_{subset_name}.json"
            if os.path.exists(out_path):
                count = len(load_results(out_path))
                # 按 label 统计
                ai_count = sum(1 for r in load_results(out_path) if r.get('label') == 1)
                human_count = count - ai_count
                print(f"  {lvl.upper()}: {out_path}")
                print(f"          AI样本 {ai_count} 条 / 人类样本 {human_count} 条")

    else:
        # ================================================
        # 单强度模式（原有行为）
        # ================================================
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_paths, all_results = run_single_attack(
            attacks, subset, batch, seed, args.level, ts,
            skip_llm=skip_llm
        )

        if not result_paths:
            print("\n[Error] 没有成功运行的攻击模块")
            return

        if args.output:
            final_output = args.output
        else:
            final_output = f"output/mgt_adv_{args.level}_{subset_name}.json"

        total = merge_results(result_paths, final_output)
        print(f"\n合并完成: {final_output}")
        print_summary(all_results)


if __name__ == "__main__":
    main()
