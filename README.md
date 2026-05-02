# 基于描述增强的图像识别系统

这是一个可封装、可部署、可实验验证的图像分类系统，核心思路是：

1. 使用 `DeepSeek` 大语言模型生成视觉描述文本（Visual Descriptive Text, VDT），为候选类别提供属性级语义增强；
2. 使用 `CLIP/OpenCLIP` 将图像与文本描述编码到同一语义空间；
3. 通过相似度匹配完成图像分类；
4. 在 Web 页面中对比普通 CLIP 识别与 DeepSeek 描述增强识别；
5. 提供 JSON API 和批量实验脚本，支持系统集成与论文实验验证。

当前版本使用 `DeepSeek API` 生成类别增强描述。提示策略参考 VDT 类方法，采用“两步提示”：第一步根据当前候选类别集合生成可视化、可区分的属性列表；第二步基于属性列表为每个类别生成固定数量、固定顺序的视觉描述句。如果 DeepSeek 调用失败，系统会自动使用本地模板描述兜底，保证 Web 演示和批量实验流程不中断。

## 系统架构

系统采用分层封装设计：

```text
Web 页面 / JSON API / 批量实验脚本
                │
                ▼
ImageClassificationService 统一业务服务层
                │
      ┌─────────┴─────────┐
      ▼                   ▼
CLIP 图像分类器      DeepSeek 描述增强器
      │                   │
      └─────────┬─────────┘
                ▼
        分类结果与实验结果输出
```

主要模块说明：

- `config.py`：系统配置，包括 DeepSeek、CLIP、目录和 Top-K 参数；
- `classifier.py`：CLIP/OpenCLIP 图像-文本匹配分类器；
- `prompt_enhancer.py`：DeepSeek 两步 VDT 类别描述增强模块；
- `schemas.py`：预测结果、对比结果、数据样本等数据结构；
- `services.py`：统一业务服务层，供 Web、API、实验脚本共同调用；
- `app.py`：Flask Web 应用与 API 接口；
- `evaluate.py`：批量实验评估入口；
- `cli.py`：系统命令行启动入口。

## 项目结构

```text
project/
├─ artifacts/              # 上传图片、缓存文件和实验结果
├─ src/
│  ├─ app.py               # Flask Web 应用与 API
│  ├─ classifier.py        # CLIP 分类器
│  ├─ cli.py               # Web 系统命令行入口
│  ├─ config.py            # 配置项，包含 DeepSeek 配置
│  ├─ evaluate.py          # 批量实验评估脚本
│  ├─ prompt_enhancer.py   # DeepSeek 两步 VDT 描述增强
│  ├─ schemas.py           # 数据结构定义
│  ├─ services.py          # 统一业务服务层
│  └─ __init__.py
├─ static/
│  └─ style.css            # 页面样式
├─ templates/
│  └─ index.html           # 页面模板
├─ labels.txt              # 默认候选类别，每行一个
├─ pyproject.toml          # 可安装系统配置
├─ requirements.txt
└─ run.py                  # 兼容启动入口
```

## Python 3.8 环境配置

推荐使用 `Python 3.8`，不建议使用 `Python 3.14`，因为 `torch` 和 `open-clip-torch` 兼容性不稳定。

### 1. 创建虚拟环境

```powershell
py -3.8 -m venv .venv
```

### 2. 激活虚拟环境

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. 升级基础工具

```powershell
python -m pip install --upgrade pip setuptools wheel
```

### 4. 安装依赖

先安装 PyTorch CPU 版：

```powershell
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cpu
```

再安装其余依赖：

```powershell
pip install -r requirements.txt
```

也可以用可安装系统模式：

```powershell
pip install -e .
```

### 5. 验证环境

```powershell
python -c "import torch, open_clip, flask, PIL; print('环境正常')"
```

## DeepSeek 两步 VDT 提示策略

本系统的增强描述模块参考“以视觉描述为提示”的 VDT 思路，不再只让大模型直接为单个类别生成几句泛化描述，而是采用两步提示策略：

### 第一步：生成视觉区分属性

系统会把当前候选类别列表发送给 DeepSeek，要求其生成一组适合区分这些类别的视觉属性，例如：

- 整体形状与轮廓；
- 主体颜色与颜色分布；
- 局部结构或关键部件；
- 表面纹理或材质；
- 典型背景或场景；
- 可见图案、斑纹或标识；
- 姿态、朝向或空间布局。

这些属性强调“图像中可见”和“类别间有区分度”，尽量避免纯历史、纯数值或图像中难以观察的信息。

### 第二步：基于属性生成类别描述

DeepSeek 会按照第一步得到的属性列表，为每个类别生成固定数量、固定顺序的视觉描述句。这样每个类别都拥有结构一致的 VDT 描述，便于 CLIP 进行文本编码与类别原型融合。

例如，对于某个类别，系统会生成类似下面的描述：

```text
A clear photo of the category showing its overall shape and silhouette.
A realistic image of the category with visible dominant colors and color distribution.
A visual example emphasizing distinctive local parts or structures.
```

实际运行时，DeepSeek 会根据候选类别集合生成更贴合当前任务的属性和描述。生成结果会缓存到 `artifacts/prompt_cache.json`，减少重复 API 调用。

## 配置 DeepSeek

DeepSeek 配置已写入 `src/config.py`，默认从环境变量读取：

```python
deepseek_api_key: str = os.getenv("DEEPSEEK_API_KEY", "")
deepseek_base_url: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
deepseek_model: str = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
```

使用前请在当前 PowerShell 会话中设置你的 DeepSeek API Key：

```powershell
$env:DEEPSEEK_API_KEY="你的 DeepSeek API Key"
```

也可以在系统环境变量中长期配置 `DEEPSEEK_API_KEY`。不要把真实 API Key 写入代码或提交到 GitHub。

如果你修改了 API Key、提示词策略或类别名称，建议清理旧缓存后重新运行：

```powershell
Remove-Item .\artifacts\prompt_cache.json -ErrorAction SilentlyContinue
```

## 启动 Web 系统

兼容启动方式：

```powershell
python run.py
```

模块启动方式：

```powershell
python -m src.cli --host 127.0.0.1 --port 5000 --debug
```

安装后命令行启动方式：

```powershell
image-classifier-web --host 127.0.0.1 --port 5000 --debug
```

打开浏览器访问：

```text
http://127.0.0.1:5000
```

## Web 与 API 接口

### Web 页面

```text
GET /
```

用于上传图片、输入候选类别，并并排展示：

- 普通 CLIP 识别结果；
- DeepSeek 描述增强识别结果。

### 健康检查

```text
GET /health
```

返回示例：

```json
{
  "status": "ok",
  "system": "description-enhanced-image-classifier"
}
```

### JSON 预测接口

```text
POST /api/predict
```

表单参数：

- `image`：上传图片文件；
- `labels`：候选类别，每行一个。

返回内容包括：

- `baseline_predictions`：普通 CLIP 识别结果；
- `enhanced_predictions`：DeepSeek 描述增强识别结果。

## 修改默认候选类别

默认候选类别从项目根目录下的 `labels.txt` 读取，每行一个类别，例如：

```text
tiger
sunflower
laptop
golden retriever
airplane
```

你只需要修改 `labels.txt`，保存后重新刷新网页即可。若 `labels.txt` 为空，程序会自动退回内置默认类别。

## 批量实验验证

为了满足论文中的实验验证要求，项目提供了 `src/evaluate.py`，可以批量评估原始 CLIP prompt 和 DeepSeek 增强描述 prompt 的分类效果。

### 1. 准备数据集

推荐使用如下目录结构：

```text
datasets/demo_fewshot/
├─ tiger/
│  ├─ 001.jpg
│  └─ 002.jpg
├─ sunflower/
│  ├─ 001.jpg
│  └─ 002.jpg
└─ golden_retriever/
   ├─ 001.jpg
   └─ 002.jpg
```

目录名会作为真实类别标签。下划线会自动转换为空格，例如 `golden_retriever` 会作为 `golden retriever` 参与分类。

### 2. 同时运行 Baseline 与增强描述实验

```powershell
python -m src.evaluate --dataset .\datasets\demo_fewshot --top-k 5
```

安装后也可以使用：

```powershell
image-classifier-eval --dataset .\datasets\demo_fewshot --top-k 5
```

默认会运行两种方法：

- `baseline`：传统 CLIP 零样本提示词，例如 `a photo of a tiger`；
- `enhanced`：DeepSeek 生成的多角度增强描述，DeepSeek 调用失败时使用模板兜底。

### 3. 只运行其中一种方法

只测试原始 CLIP：

```powershell
python -m src.evaluate --dataset .\datasets\demo_fewshot --methods baseline --top-k 5
```

只测试增强描述方法：

```powershell
python -m src.evaluate --dataset .\datasets\demo_fewshot --methods enhanced --top-k 5
```

### 4. 查看实验结果

每次实验会在 `artifacts/results/` 下生成一个带时间戳的结果目录，例如：

```text
artifacts/results/demo_fewshot_20260430_153000/
├─ baseline_prompts.json
├─ enhanced_prompts.json
├─ baseline_predictions.csv
├─ enhanced_predictions.csv
├─ all_predictions.csv
├─ metrics.csv
├─ metrics.json
└─ dataset_summary.json
```

其中：

- `metrics.csv` / `metrics.json`：Top-1、Top-K 准确率和耗时；
- `all_predictions.csv`：每张图片的预测结果；
- `baseline_prompts.json`：原始 CLIP 提示词；
- `enhanced_prompts.json`：DeepSeek 增强后的多角度描述。

这些文件可以直接用于论文中的实验表格和结果分析。

## 可封装能力说明

当前项目已经具备以下封装能力：

- Web 页面演示；
- JSON API 调用；
- 命令行启动；
- 命令行批量实验；
- 统一服务层复用；
- 可通过 `pip install -e .` 安装为本地系统包；
- 实验结果、上传文件、提示词缓存统一保存在 `artifacts/` 下。

如果需要进一步交付为独立程序，可以继续使用 `PyInstaller` 或 Docker 封装。但由于系统依赖 PyTorch 和 OpenCLIP，独立 exe 体积通常较大，毕业设计演示更推荐虚拟环境或可安装项目包方式。

## 常见说明

- 推荐将项目放在纯英文路径下运行，避免部分 Python 启动器或深度学习依赖对中文路径兼容不佳。
- 如果只是先跑通毕业设计原型，推荐使用 CPU 版 `torch`，更容易安装成功。
- 如果 DeepSeek 调用失败，系统会自动使用本地模板增强描述，不会中断运行。

---

# 论文材料整理：基于 DeepSeek 描述增强的 CLIP 细粒度图像识别

以下内容可直接作为毕业论文或课题报告的素材使用，包括推荐数据集下载方式、研究背景、系统方法、实验设置、Prompt 策略、实验结果与分析结论。


```

CUB-200-2011 包含 200 种鸟类，类别细粒度更强，适合验证“短标签 + 描述增强”在鸟类识别上的效果。但类别数量较多，DeepSeek 提示词生成和 CLIP 推理耗时会更长。


EuroSAT 更偏向场景识别，不如 Oxford Pets 或 CUB-200-2011 细粒度，但可用于验证描述增强对遥感场景类别的帮助。

### 4. 本课题最终建议

综合代码实现、实验结果和论文可解释性，本课题建议最终采用：

```text
主数据集：Oxford-IIIT Pet Dataset
可选扩展数据集：CUB-200-2011 或 EuroSAT
```

论文中可说明：

```text
本文选取 Oxford-IIIT Pet Dataset 作为主要实验数据集。该数据集包含 37 个宠物品种类别，涵盖猫和狗的多个细粒度品种。由于不同品种之间存在毛发、脸型、体型、耳朵、尾巴等细微视觉差异，因此适合用于验证 CLIP 在细粒度图像识别中的不足，以及大语言模型生成视觉描述后对识别性能的提升作用。
```

## 二、课题研究背景与意义

CLIP 模型通过图像编码器和文本编码器将图像与自然语言映射到统一语义空间，在零样本图像识别任务中表现出较强的迁移能力。传统 CLIP 零样本分类通常使用简单模板构造文本提示词，例如：

```text
a photo of a Persian
```

这种方式在通用类别识别中效果较好，但在细粒度图像识别任务中存在明显不足。原因是细粒度类别之间视觉差异细微，类别名称本身往往无法充分表达其外观特征。例如 `boxer`、`pug`、`beagle` 都属于犬类，仅依靠类别名难以体现脸型、体型、耳朵、尾巴、毛发等关键视觉差异。

大语言模型 DeepSeek 具备丰富的知识库能力，能够根据类别名称生成对应的外观描述，例如毛发颜色、体型结构、脸部特征、尾巴形态、耳朵形状等。这些描述可作为 CLIP 文本端的语义补充，使文本向量包含更丰富的视觉信息，从而缓解原始标签过短带来的语义不足问题。

因此，本课题提出一种基于 DeepSeek 描述增强的 CLIP 细粒度图像识别方法，通过大语言模型生成候选类别的视觉描述，再输入 CLIP 文本编码器形成增强文本原型，最终与图像特征进行相似度匹配，实现免训练的细粒度图像分类。

## 三、系统总体流程

本系统采用免训练的零样本识别框架，不对 CLIP 模型进行参数微调。整体流程如下：

```text
输入图像
   │
   ▼
CLIP Image Encoder
   │
   ▼
图像特征向量

候选类别标签
   │
   ▼
DeepSeek 生成增强描述
   │
   ▼
CLIP Text Encoder
   │
   ▼
类别文本原型

图像特征向量 + 类别文本原型
   │
   ▼
余弦相似度 / softmax 得分
   │
   ▼
Top-1 / Top-5 分类结果
```

其中，图像端使用 CLIP 的视觉编码器将输入图像转换为高维特征向量；文本端先将类别名称送入 DeepSeek 生成增强描述，再由 CLIP 文本编码器编码为文本向量。对于每个类别，系统会将原始类别提示词和多条增强描述的文本向量取平均，形成类别语义原型。最后，系统计算图像向量与各类别文本原型之间的相似度，选择得分最高的类别作为识别结果。

## 四、方法设计

### 1. Baseline 方法

Baseline 采用传统 CLIP 零样本分类方式，对每个类别构造简单提示词：

```text
a photo of a {category}
```

例如：

```text
a photo of a boxer
a photo of a pug
a photo of a Persian
```

该方法不依赖 DeepSeek，只使用类别名称进行图文匹配。

### 2. Enhanced 方法

Enhanced 方法在 Baseline 的基础上引入 DeepSeek 生成的视觉描述。最终每个类别由以下提示词组成：

```text
a photo of a {category}
a photo of a {category} with identity feature 1
a photo of a {category} with identity feature 2
a photo of a {category} with contrastive feature 1
a photo of a {category} with contrastive feature 2
```

其中：

- `identity feature` 表示类别本体特征，用于描述该类别自身稳定的视觉外观；
- `contrastive feature` 表示候选集内区分特征，用于描述该类别与相似候选项之间的差异。

这种设计既避免只使用类别名导致语义过短，也避免只使用差异特征导致类别本体锚点丢失。

### 3. 文本原型融合

对于每个类别，系统会将该类别的多条提示词输入 CLIP 文本编码器，得到多个文本向量，然后取平均作为该类别的文本原型：

```text
T_c = mean(TextEncoder(prompt_1), TextEncoder(prompt_2), ..., TextEncoder(prompt_n))
```

随后将文本原型归一化，与图像特征计算相似度。

### 4. 匹配机制

图像特征和文本特征均进行归一化处理，二者点积等价于余弦相似度。系统计算图像特征与所有类别文本原型之间的相似度，并使用 softmax 得到类别分数：

```text
score(c) = softmax(100 · I · T_c)
```

其中，`I` 表示图像特征向量，`T_c` 表示类别 `c` 的文本原型。

## 五、Prompt 策略演进

实验过程中，系统先后尝试了多种提示词策略。

### 1. 默认增强提示词策略

默认策略生成较通用的类别描述，能够在全量数据上取得提升，但由于描述较泛，容易出现共享视觉词导致的局部退化。例如 `short coat`、`slender body`、`muscular body`、`large eyes` 等词可能同时适用于多个相似类别，使文本原型之间距离变近。

### 2. 3 条区别特征策略

该策略强调候选集区分特征，例如要求 DeepSeek 生成最能区分相似类别的视觉短语。该策略能修正部分相似类别混淆，但由于过度强调差异，部分类别缺少类别本体锚点。例如 `basset hound` 如果只强调短腿和长身体，而图像中这些特征不明显，就可能被 `beagle` 吸走。

### 3. 5 条本体特征策略

该策略强调类别自身外观特征，能够增强类别语义完整性，但容易生成多个候选类别共享的描述。例如 `american bulldog`、`american pit bull terrier`、`staffordshire bull terrier` 都可能具有 `broad head`、`muscular body`、`short smooth coat` 等特征，导致相似犬种文本原型接近。

### 4. 本体 2 条 + 区分 2 条改良策略

最终采用的策略为“本体特征 2 条 + 区分特征 2 条”。该策略要求 DeepSeek 为每个类别生成两类描述：

```text
2 条类别本体特征：描述该生物自身稳定外观；
2 条候选集区分特征：描述其与相似候选项的可见差异。
```

同时，策略要求在存在明显大小、长短腿、脸部扁平程度、鼻口长短等差异时，至少包含一条体型比例描述，例如：

```text
medium large athletic dog body
deep chest and long strong legs
small compact body
very short legs and long body
```

该策略兼顾类别语义锚点与候选集区分能力，是当前实验中表现最稳定、最适合作为最终方案的 Prompt 策略。

## 六、实验设置

实验主要采用两组对比方法：

| 方法 | 文本输入 | 是否使用 DeepSeek |
|---|---|---|
| Baseline | 原始类别标签构成的简单提示词 | 否 |
| Enhanced | 原始类别标签 + DeepSeek 增强描述 | 是 |

评价指标包括：

- `Top-1 Accuracy`：预测得分最高的类别是否为真实类别；
- `Top-5 Accuracy`：真实类别是否出现在前 5 个预测结果中；
- 修正错误数量：Enhanced 修正 Baseline 错误的样本数；
- 引入错误数量：Enhanced 将 Baseline 正确样本改错的样本数；
- 每类准确率变化；
- 混淆对分析；
- 真实标签分数变化。

## 七、最终实验结果

### 1. Oxford Pets 37 类抽样实验

最终策略在 37 类 Oxford Pets 抽样数据集上测试 1665 张图片，结果如下：

| 指标 | Baseline | Enhanced | 提升 |
|---|---:|---:|---:|
| Top-1 Accuracy | 81.32% | 84.32% | +3.00% |
| Top-5 Accuracy | 96.64% | 98.68% | +2.04% |
| 正确预测数 | 1354 | 1404 | +50 |

Enhanced 修正了 90 张 Baseline 错误，仅引入 40 张新错误，净提升 50 张。该结果表明，DeepSeek 生成的视觉描述能够有效增强 CLIP 文本端语义表达，在细粒度宠物品种识别任务中取得明显提升。

提升较明显的类别包括：

| 类别 | Baseline | Enhanced | 提升 |
|---|---:|---:|---:|
| Persian | 16/45 | 38/45 | +48.89% |
| boxer | 17/45 | 31/45 | +31.11% |
| Ragdoll | 15/45 | 26/45 | +24.44% |
| beagle | 32/45 | 43/45 | +24.44% |
| Siamese | 38/45 | 42/45 | +8.89% |

### 2. Oxford Pets 5 类小数据集实验

在 `Persian`、`Siamese`、`beagle`、`boxer`、`pug` 五类测试集上，共测试 1000 张图片。结果如下：

| 指标 | Baseline | Enhanced | 提升 |
|---|---:|---:|---:|
| Top-1 Accuracy | 99.00% | 98.90% | -0.10% |
| Top-5 Accuracy | 100.00% | 100.00% | +0.00% |
| 正确预测数 | 990 | 989 | -1 |

该实验中 Baseline 已达到 99.00%，提升空间极小。Enhanced 修正了 3 张错误，同时引入 4 张新错误，最终仅下降 1 张。该结果说明，当候选类别数量较少且原始 CLIP 已经接近性能上限时，描述增强未必能进一步提升 Top-1，但仍能提升多数样本的真实标签匹配分数，并提供更好的可解释性。

## 八、实验结果分析

### 1. 整体提升原因

CLIP 原始零样本分类仅依赖类别名称，文本语义较短。在细粒度任务中，类别名称无法充分表达关键视觉差异。DeepSeek 生成的增强描述补充了毛发、颜色、体型、脸型、耳朵、尾巴等信息，使文本特征更加接近图像中的可见属性，因此在多数类别上提高了匹配分数。

例如，`Persian` 类别通过 `long flowing coat`、`flat face`、`round head`、`short muzzle` 等描述显著区别于 `Birman` 和 `Ragdoll`；`beagle` 通过 `compact body`、`white-tipped tail`、`floppy ears` 等描述区别于 `basset hound`；`boxer` 通过 `muscular athletic body`、`long legs`、`black mask`、`deep chest` 等描述区别于 `american bulldog`、`pug` 等短脸犬。

### 2. 局部退化原因

虽然整体提升明显，但 Enhanced 仍会引入少量错误。主要原因包括：

1. 相似类别共享特征过多。例如 `Birman` 与 `Ragdoll` 都具有 `blue eyes`、`colorpoint pattern`、`semi-long coat`、`white mitts` 等特征，导致文本原型接近。
2. 某些图像中关键差异不可见。例如 `basset hound` 的短腿和长身体如果在图像中被遮挡，可能仍被识别为 `beagle`。
3. 当 Baseline 已经很高时，增强提示词移动文本原型可能导致少量边界样本排序变化。
4. CLIP 对某些提示词高度敏感，例如 `flat muzzle`、`large eyes`、`compact body` 等词可能对短脸犬产生较强吸引力。

### 3. 小数据集负提升解释

在 5 类小数据集中，Baseline 已达到 99.00%，说明原始 CLIP 已经能很好地区分这些类别。Enhanced 仅下降 0.10%，本质上是 1000 张中少 1 张正确预测。该结果不代表描述增强无效，而说明当任务过于简单或类别较少时，增强描述的收益空间有限。此时，DeepSeek 增强更主要的价值体现在可解释性和真实标签分数提升，而不是显著提高 Top-1。

## 九、系统实现与界面功能

系统已实现 Web 单图识别和批量实验分析两类功能。

Web 界面支持：

- 上传本地图片；
- 输入候选类别；
- 同时展示普通 CLIP 和 DeepSeek 增强 CLIP 的预测结果；
- 展示每个预测类别对应的提示词；
- 显示 DeepSeek 调用状态，包括是否调用成功、是否使用缓存、是否使用兜底提示词。

批量实验脚本支持：

- 对整个数据集进行 Baseline 与 Enhanced 对比；
- 计算 Top-1、Top-5 准确率；
- 输出每张图片预测结果；
- 输出每类准确率变化；
- 统计修正错误和引入错误；
- 生成 `analysis_report.txt` 分析报告；
- 支持 `--max-per-class` 每类抽样测试。

## 十、论文结论参考

本文提出了一种基于 DeepSeek 描述增强的 CLIP 细粒度图像识别方法。该方法利用大语言模型的知识库能力，为原始类别标签生成包含类别本体特征和候选集区分特征的视觉描述，再将这些描述输入 CLIP 文本编码器，构造增强类别文本原型。实验结果表明，在 Oxford-IIIT Pet 细粒度宠物品种识别任务中，该方法能够有效缓解原始标签文本过短导致的语义不足问题。在 37 类抽样实验中，本文方法将 Top-1 准确率由 81.32% 提升至 84.32%，提升 3.00%；Top-5 准确率由 96.64% 提升至 98.68%，提升 2.04%。

同时，实验也表明，描述增强并非在所有场景下都必然提升。当候选类别较少且 Baseline 已接近性能上限时，增强描述可能仅带来较小变化，甚至因边界样本排序改变而出现轻微负提升。因此，Prompt 设计需要在类别本体描述与候选集区分描述之间取得平衡。最终采用的“本体特征 2 条 + 区分特征 2 条”策略能够在整体性能、稳定性和可解释性之间取得较好折中。

## 十一、后续可改进方向

后续工作可以从以下几个方面继续改进：

1. 引入更多公开细粒度数据集，例如 CUB-200-2011，以验证方法在鸟类识别任务上的泛化能力；
2. 对 DeepSeek 生成的提示词进行自动质量评分，过滤共享特征过多或图像中不可见的描述；
3. 针对不同类别动态调整提示词数量，避免弱提示词稀释类别文本原型；
4. 在 CLIP 文本原型融合时引入加权平均，使原始类别名和高质量描述具有更合理的权重；
5. 增强 Web 界面的可解释性展示，例如将描述拆分为体型、颜色、脸型、毛发、尾巴等结构化字段。

