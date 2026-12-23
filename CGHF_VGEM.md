# mamba_opt002 的 CGHF 与 VGEM

默认运行 `python train.py` 会同时启用 CGHF 和 VGEM。训练使用 `utils.py` 中的
`MODE`、`DATASET` 和数据路径。模型沿用 `DoubleSwinMambnClean.py` 中的 ConvNeXt
预训练权重路径，运行环境需要安装 `mamba_ssm`。两个带统计的训练脚本使用相同的模型和损失。

| 实验 | 环境变量 | 新权重的文件名前缀 |
| --- | --- | --- |
| CGHF + VGEM | `USE_CGHF=1`（默认） | `mamba_opt002_cghf_vgem_4scale` |
| 仅 VGEM | `USE_CGHF=0` | `mamba_opt002_vgem_4scale` |

在 PyCharm 运行配置中设置环境变量。测试时将 `MODE` 设为 `'Test'`，并设置
`TEST_WEIGHT_PATH`。运行 `train2.py` 导出预测图和 Grad-CAM 时设置
`VIS_WEIGHT_PATH` 与 `VIS_DATASET`。训练、测试及可视化应使用相同的数据集和开关。
提交 `dd849e8` 的四尺度 VGEM 权重可在关闭 CGHF 后严格加载。启用 CGHF 需训练新增参数。

## 特征与监督

1. VGEM 用局部高差和标准差修正 1/8、1/16 的 DSM 特征。Vaihingen 的窗口为 9 和 25，
   Potsdam 为 17 和 45。修正后的 1/8 特征同时供植被辅助头和 DSM 类别头使用。
2. CGHF 沿用 `label3_CSFAFomer` 的类别校准和残差选择方法。原分支在 SE 后做选择，
   这里对共享 CBAM 加权后的两路特征做选择。1/4、1/8、1/16 尺度参与残差修正，
   1/32 尺度保留 CBAM 求和。各尺度的光学和 DSM 类别头在推理时仍参与计算。
3. 保留双向 PAN。N2 等于 P2，类别分布从 1/32 逐级传播至 1/8，
   仅调制传向 N3、N4、N5 的下采样特征。Mamba 解码器保持原结构。
4. 训练时传入 `return_aux=True`。启用 CGHF 时返回主 logits 和含
   `rgb`、`dsm`、`pan`、`vegetation` 的字典。关闭时第二个返回值为原植被 logits。
   `model.eval()` 时只返回主 logits，跳过 PAN 辅助头和植被辅助头。

联合损失为 `L_main + 0.1 × (L_rgb + L_dsm) + 0.05 × L_pan + 0.02 × L_veg`。
RGB、DSM、PAN 分别取四尺度交叉熵的均值。标签 6 忽略，植被损失仅计算标签 2 和 3。

运行 `python -m unittest discover -s tests -v` 可检查融合、梯度及兼容性。
模型测试用恒等层替代 Mamba 内核，实际训练和推理仍使用原始 Mamba 实现。
