# 论文实验表格整理

## 主结果表

**表 1. CUB-200-2011 数据集上的 Top-1 分类准确率比较。**

| 方法 | Top-1 Acc. (%) | 相对提升 (百分点) |
|:---|---:|---:|
| CF-CBM（原论文报告） | 79.5000 | - |
| **Ours** | **80.4798** | **+0.9798** |

表注：主结果表仅保留最终版本的 Ours。Ours 采用更强的高层锚点、低层保持分支与跨检查点融合。表中结果均为已有记录，不包含新增实验；Ours 的数值对应 `ctrl_hx_p2`。

```latex
\begin{table}[t]
    \centering
    \caption{CUB-200-2011 数据集上的 Top-1 分类准确率比较。}
    \label{tab:main_results}
    \begin{tabular}{lcc}
        \toprule
        方法 & Top-1 Acc. (\%) & 相对提升（百分点） \\
        \midrule
        CF-CBM（原论文报告） & 79.5000 & -- \\
        \textbf{Ours} & \textbf{80.4798} & \textbf{+0.9798} \\
        \bottomrule
    \end{tabular}
\end{table}
```

## 消融实验表

**表 2. 跨检查点分支选择与融合策略的消融实验。**

| 设置 | 高层分支 Acc. (%) | 低层分支 Acc. (%) | 融合 Acc. (%) | 相对旧最佳 (百分点) |
|:---|---:|---:|---:|---:|
| 旧最佳配置 | 78.3914 | 68.5882 | 79.6686 | 0.0000 |
| 检查点配对搜索 | 78.3914 | 68.5882 | 79.6686 | 0.0000 |
| 动态融合 | 78.3914 | 68.5882 | 79.6514 | -0.0172 |
| 温度校准 | 78.3914 | 68.5882 | 79.6686 | 0.0000 |
| **高层锚点替换 + 跨检查点融合** | **79.7722** | 68.5882 | **80.4798** | **+0.8112** |

表注：旧最佳配置使用原高层检查点与低层保持检查点进行固定融合。检查点配对搜索、动态融合和温度校准均未超过旧最佳结果。高层锚点替换实验保持低层分支不变，仅将高层检查点替换为更强锚点，并采用配置 p2（融合权重为 0.7，低层缩放系数为 1.2），最终将融合准确率提高至 80.4798%。所有数值均来自现有实验输出，属于单次已完成检查点评估结果，不表示多随机种子均值。

```latex
\begin{table}[t]
    \centering
    \caption{跨检查点分支选择与融合策略的消融实验。}
    \label{tab:ablation}
    \resizebox{\columnwidth}{!}{
    \begin{tabular}{lcccc}
        \toprule
        设置 & 高层分支 & 低层分支 & 融合准确率 & 相对旧最佳 \\
        \midrule
        旧最佳配置
            & 78.3914 & 68.5882 & 79.6686 & 0.0000 \\
        检查点配对搜索
            & 78.3914 & 68.5882 & 79.6686 & 0.0000 \\
        动态融合
            & 78.3914 & 68.5882 & 79.6514 & -0.0172 \\
        温度校准
            & 78.3914 & 68.5882 & 79.6686 & 0.0000 \\
        \textbf{高层锚点替换 + 跨检查点融合}
            & \textbf{79.7722} & 68.5882
            & \textbf{80.4798} & \textbf{+0.8112} \\
        \bottomrule
    \end{tabular}}
\end{table}
```

## 结果分析

现有实验表明，最终性能提升主要来自更强高层锚点与低层保持分支的跨检查点组合，而非更复杂的融合规则。仅扩大检查点配对搜索空间未带来额外增益，动态融合较旧最佳下降 0.0172 个百分点，温度校准也未改善最优结果。相比之下，在保持低层分支不变的条件下，将高层分支准确率由 78.3914% 提升至 79.7722%，使最终融合准确率进一步达到 80.4798%，较旧最佳提高 0.8112 个百分点。这一结果支持本文的核心论点：高质量高层锚点决定性能上限，低层保持分支提供互补纠错信息，而跨检查点融合能够将两者的优势转化为最终分类增益。

## 数值来源

- 主结果中的 CF-CBM 报告值：`analysis_outputs/fusion_eval_report.txt`
- 最终 Ours：`analysis_outputs/high_replacement_control_summary.csv` 中的 `ctrl_hx_p2`
- 旧最佳配置：`analysis_outputs/cross_ckpt_fusion_refine_summary.csv` 中的 `ccr_a065_s10`
- 检查点配对搜索：`analysis_outputs/cross_ckpt_pair_search_summary.csv` 中的 `ps_h1l1p1`
- 动态融合：`analysis_outputs/cross_ckpt_dynamic_summary.csv` 中的 `dy_p1`
- 温度校准：`analysis_outputs/cross_ckpt_temp_summary.csv` 中的 `tc_p1_h08_l08`
- 汇总核对：`analysis_outputs/ablation_table_summary.csv`
