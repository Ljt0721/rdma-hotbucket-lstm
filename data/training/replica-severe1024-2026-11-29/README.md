# 用于历史热点预测模型训练的数据

`cases.npz` 是 severe1024 实验实际使用的训练和验证输入。SHA-256 为 `143e269c0aead185a6e076b76e9e52c86a66ca133cd1996e9d07feeb75a0fbe1`，与[已保存的训练设置](../../../results/gpu-runtime-2026-11-29/severe1024-models/settings.json)一致。

| 划分 | 来自 Twitter 的窗口样本 | 合成样本 | 总数 |
|---|---:|---:|---:|
| 训练 | 6,712 | 3,954 | 10,666 |
| 验证 | 2,943 | 1,007 | 3,950 |

训练数据来自 Twitter 集群 003、004、007、017、026、045、053 和 054，以及项目生成的合成序列。Twitter 部分按桶和窗口汇总了读写次数，保留过去六窗、未来三窗和可用读数标签。数组 `train_trace` 和 `validation_trace` 逐样本标识来源，前缀 `twitter-` 可选出真实数据部分。输入数组、标签、桶号和预测起点可用 NumPy 的 `load(..., allow_pickle=False)` 读取。

原始请求由 Twitter 研究团队随 *A large scale analysis of hundreds of in-memory cache clusters at Twitter* 发布，采用 CC BY 4.0 许可。本项目对其执行了聚合、特征提取和标签构造。[原始匿名请求与说明](https://github.com/pelikan-io/cache-trace/tree/1c503676d6972d4394a360e09162149a6c00f516) · [上游许可副本](LICENSE-Twitter.txt)

12 月的新版 LSTM 使用另一批合成轨迹训练。它的训练、验证、测试样本及实际使用的权重见[新版模型目录](../../../results/cloud-improvement-2026-12-08/model/)。Meta、Wikimedia、腾讯和 Twitter 的八段真实请求用于该模型的[云端评估](../../../results/cloud-real-multi-2026-12-08/README.md)。
