# BioRiskLab benchmark（原型）

检验三件事：模拟器对不对、信念更新合不合理、分配策略好不好。判定标准写在 `CRITERIA.md`，先写后跑。

**所有项目都是合成的，不对应任何真实药物，不构成疗效预测或投资建议。**

## 运行

```bash
pip install numpy                  # 主程序只需要 numpy
python run_benchmark.py            # 约 30 秒 CPU 时间，写入 results/results.json 和 summary.txt
python verify_independent.py       # 第二套实现，只用标准库，核对主要数字
python real_data_pilot.py          # 真实数据试点，首次运行下载约 3 MB
python hypothesis_definition.py     # 约 10 秒，写入 results/hypothesis_definition.json
python make_figure.py              # 画图，需要 matplotlib 和一种中文字体
```

## 文件

| 文件 | 内容 |
|---|---|
| `core.py` | 单因子高斯模型、信念更新、8 种策略、DORADO 表 1 的动态规划、小例子精确解 |
| `run_benchmark.py` | 三层检验，固定随机种子 |
| `verify_independent.py` | 不引用 `core.py`，自己的随机数和积分方法，逐个世界模拟 |
| `hypothesis_definition.py` | 「同一个假设」按同靶点算，还是按同靶点加同适应症算，判断错了各损失多少 |
| `real_data_pilot.py` | 用公开的靶点–适应症结果检验「同靶点信息有没有用」 |

## 「同一个假设」怎么算，影响有多大

24 个合成项目：6 个靶点，每个靶点 2 个适应症，每格 2 个项目。每格做 20,000 个世界，两种算法用同一批世界。表里是动态策略平均能推进几个项目。

| 关联有多少来自靶点本身 | 按同靶点算 | 按同靶点加同适应症算 | 差（95% 区间） |
|---|---|---|---|
| 0%（换个适应症就没关系） | 2.563 | 2.710 | −0.148（−0.161 到 −0.134） |
| 25% | 2.619 | 2.712 | −0.094（−0.107 到 −0.080） |
| 50% | 2.672 | 2.706 | −0.034（−0.047 到 −0.022） |
| 75% | 2.732 | 2.703 | +0.029（0.016 到 0.042） |
| 100%（只看靶点） | 2.792 | 2.684 | +0.108（0.095 到 0.121） |

在这个设定下，分界在 50% 和 75% 之间：靶点本身能解释一大半关联时，按同靶点算更好，否则按适应症分开更好。分开算的结果比较稳，五种情况都在 2.68–2.71。真实比例是多少，这里回答不了，要靠懂生物的人判断或用真实数据估。这是事后加的探索，不在 `CRITERIA.md` 事先写定的标准里。

## 加一个新策略

在 `core.py` 的 `_run` 里给每个项目一个分数，分数高的先投。预算、轮数、每轮上限和随机世界都由框架控制，所以新旧策略可以直接做配对比较。

## 容易弄错的地方

- `rho` 是潜变量相关，不是 0/1 结果的相关。成功率 28.9% 时，`rho=0.4` 对应的结果相关约为 0.25。
- 真实数据试点没有时间顺序，不能当作预测能力的证据。

## 数据来源

`data/pp.tsv` 和 `data/indic.tsv` 来自 Minikel EV, Painter JL, Dong CC, Nelson MR. *Refining the impact of genetic evidence on clinical success.* Nature 2024（<https://github.com/ericminikel/genetic_support>，CC BY 4.0）。文件不进仓库，运行时自动下载。
