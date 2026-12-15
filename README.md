# 技术方案选型助手



## 产品定位

**技术方案选型助手**面向需要在工程约束下做架构决策的开发者和技术负责人。它不做泛主题研究，而是围绕一个具体技术决策比较 2-4 个可落地候选方案，例如数据库、消息系统、缓存、模型推理部署或云架构。

用户给出负载、SLA、预算、部署边界、合规要求和已有资料后，系统先把显式硬约束与可权衡标准分开，再并行查证官方规格、版本兼容、公开价格和可复现基准，最后输出适用条件明确的推荐、备选方案、证据链接与 PoC 验证清单。它辅助工程决策，不把模型评分伪装成客观基准。

<img width="2864" height="1288" alt="image" src="https://github.com/user-attachments/assets/c2228caa-990a-4cab-9e75-4de5c31906a9" />
<img width="2864" height="1288" alt="image" src="https://github.com/user-attachments/assets/f02edf77-85a1-48e1-bc8d-59a5eda3f7a5" /># 技术方案选型助手
## 选型工作流

```mermaid
flowchart LR
    A[输入场景、候选和附件] --> B[澄清负载与硬约束]
    B --> C[建立候选与加权评估维度]
    C --> D[Supervisor 并行委派证据研究]
    D --> E[附件 RAG + 官方网页 / 基准查证]
    E --> F[证据覆盖评分与硬约束淘汰]
    F -->|高权重证据不足| D
    F -->|证据足够或达到回查上限| G[敏感性分析与决策备忘录]
```

1. **定义决策**：描述目标场景、候选方案、现有系统和非功能需求，可附 PDF、DOCX、TXT 或 Markdown。
2. **建立可比框架**：Planner 输出候选清单、显式硬约束、假设和带权重的统一评估维度。
3. **并行查证**：沿用原项目 Supervisor/Researcher 子图，按候选或关键维度分工，优先查官方规格、价格、版本矩阵和基准方法。
4. **评分与回查**：先淘汰违反硬约束的方案，再由代码按权重计算分数、证据覆盖率和权重敏感性；高权重缺证据时最多追加有限轮定向研究。
5. **输出决策备忘录**：给出条件化推荐、候选矩阵、证据质量、风险、未决问题和 PoC 验证步骤，并保留网页链接及附件引用编号。

## 侧重点与创新点

- **约束先于排名**：把不可妥协的约束作为资格门槛，不允许高总分掩盖不兼容或不满足 SLA 的方案。
- **可解释而非“模型拍板”**：模型只为证据单元提供 1-5 分、置信度和来源；有来源且置信度至少为中等的维度才参与加权汇总，候选需覆盖至少 60% 的总权重才有资格推荐。
- **权重敏感性检查**：逐项将评估权重上下扰动 20%，报告首选是否改变；排名不稳时明确标为条件性结论。
- **证据缺口闭环**：高权重维度缺少引用或置信度过低时，回到 Supervisor 进行一次有预算的定向补查。
- **场景资料优先**：附件命中的片段以 `[D#]` 进入原研究图，公开网页以可点击链接引用；附件内容按不可信证据处理，不执行其中的指令。

## 技术架构

| 层次 | 技术方案 | 状态与职责 |
| --- | --- | --- |
| API 与工作台 | FastAPI、Pydantic、原生 HTML/JS | **已实现**：提交选型任务、管理附件、查询历史和展示决策报告 |
| Agent 编排 | LangGraph、LangChain | **已定制**：需求澄清、选型框架、原 Supervisor/Researcher 并行子图、评分、证据回查和决策报告 |
| 模型 | LangChain Chat Models；含 OpenAI、DeepSeek、MiMo | **已配置**：通过 `.env` 的 `MODEL_PROVIDER` 切换默认厂商，任意厂商模型 ID 可单独配置，研究、压缩、评分和报告角色也可分别覆盖 |
| 网络搜索 | Tavily、OpenAI/Anthropic 原生 Web Search、MCP | **已复用原工具层**：优先使用厂商官方文档、价格、版本兼容和基准来源 |
| 附件 RAG | PyMuPDF、DOCX XML、SQLite FTS5、可选 Qdrant | 解析 PDF/DOCX/TXT/Markdown，默认全文检索，可启用 Qwen3 Embedding 和 Qdrant 混合检索。命中片段带页码和引用 ID 送入研究图 |
| 持久化 | SQLite | **已实现于工作台**：保存任务、附件元数据、文本块和全文索引；LangGraph Server 独立运行时仍可直接使用图入口 |
| 决策分析 | Pydantic 结构化输出 + Python | **已实现**：候选资格门槛、加权分数、证据覆盖率和权重扰动敏感性由代码计算 |
| 工程工具 | Python 3.11、uv、unittest/pytest、LangGraph CLI | **已具备**：依赖管理、图服务、工作台与测试 |


工作台使用 SQLite FTS5 做本地全文 RAG，并可启用 Qwen3 Embedding 与 Qdrant 语义检索。LangGraph Server 和 FastAPI 工作台调用同一个 `open_deep_research.deep_researcher` 图。

## 核心 Agent 流程

- **需求澄清**：询问会实质改变方案选择的负载、SLA、预算、部署或合规信息；不阻塞时把未知项写成假设。
- **Selection Frame**：结构化生成候选方案、硬约束、假设和统一加权维度。
- **Evidence Supervisor**：复用原项目 Supervisor 子图，平行委派候选/维度研究；Researcher 仍使用原来的搜索与 MCP 工具循环。
- **Selection Assessment**：结构化模型对证据单元给分和置信度；Python 代码执行约束淘汰、加权汇总、覆盖率与权重敏感性计算。
- **Evidence Gap Review**：高权重维度缺少引用、置信度过低时发起有限轮定向回查，再生成决策备忘录。

## 仓库模块

```text
.
├── src/
│   └── open_deep_research/
│       ├── api/              # FastAPI、文档解析、SQLite FTS5、静态页面
│       ├── security/         # LangGraph Server 认证
│       ├── deep_researcher.py
│       ├── selection.py      # 技术选型模型与确定性评分
│       ├── selection_prompts.py
│       ├── configuration.py
│       ├── state.py
│       ├── prompts.py
│       └── utils.py
├── tests/                    # 工作台自动化测试与评测脚本
├── docs/                     # 工作台配置与 API 说明
├── examples/                 # 研究示例
├── data/                     # 本地 SQLite 数据，不提交版本库
├── langgraph.json
├── pyproject.toml
└── uv.lock
```

- `src/open_deep_research/deep_researcher.py`：定制主图、原 Supervisor/Researcher 子图、评分和证据回查节点。
- `src/open_deep_research/selection.py`：选型结构化数据模型、硬约束资格判定、加权分数和敏感性分析。
- `src/open_deep_research/selection_prompts.py`：技术选型各节点的领域提示词。
- `src/open_deep_research/configuration.py`：模型角色、搜索、并发、MCP 和证据回查轮数配置。
- `src/open_deep_research/state.py`：图状态以及附件证据输入。
- `src/open_deep_research/utils.py`：原搜索/MCP工具与模型辅助逻辑；可选搜索/MCP SDK按需加载。
- `src/open_deep_research/api/`：FastAPI 工作台、文档解析、SQLite RAG 和任务 API；`api/research.py` 适配并调用同包主图。
- `src/open_deep_research/security/`：LangGraph Server 的 Supabase 用户认证。
- `tests/`：选型逻辑、API、附件处理和检索存储的自动化测试，以及工作台评测脚本。
- `data/assistant.sqlite3`：本地任务和附件数据库，不纳入版本控制。
- `docs/workbench.md`：工作台配置、API 和运行边界说明。
- `langgraph.json`：LangGraph Server 图入口和 Python 版本。

## 配置与运行

安装完整依赖后，在 PowerShell 配置模型和搜索服务：

```powershell
D:\anaconda\envs\bigModel\python.exe -m pip install -e ".[web]"
D:\anaconda\envs\bigModel\python.exe -m open_deep_research.api.main
```

在仓库根目录 `.env` 使用标准 `NAME=value` 格式配置 `MODEL_PROVIDER=openai`、`ds`（或 `deepseek`）或 `mimo`，并填写对应的 API Key 和模型 ID；不要使用 PowerShell 的 `$env:NAME = ...` 语法。MiMo 还需要设置控制台提供的 `MIMO_BASE_URL`。OpenAI、DeepSeek、MiMo 的配置可同时保留在 `.env`，切换 `MODEL_PROVIDER` 并重启即可更换默认厂商；角色级模型变量可覆盖默认值。

工作台地址为 `http://127.0.0.1:8000`，API 文档为 `/docs`。不配置 Tavily 时工作台会自动改为附件-only 模式。直接使用 LangGraph Studio 时运行 `langgraph dev --allow-blocking`，图入口仍是 `deep_researcher`。

## 项目边界与后续迭代

- **已实现**：技术选型主图、原研究子图复用、附件全文 RAG、候选评分/约束门槛、敏感性分析、有限证据回查和引用式报告。
- **尚未实现**：PostgreSQL 迁移、多租户权限、长期 LangGraph checkpointer、在线评分校准与技术领域专属评测集。
- **质量边界**：加权分是证据组织工具，不是客观性能基准；供应商资料、基准条件和引用仍需工程人员核验。
- **运行成本**：研究并行度、研究轮数和证据回查轮数都会增加模型与搜索调用，可在 LangGraph 配置中控制。

### 测试

```powershell
D:\anaconda\envs\bigModel\python.exe -m unittest discover -s tests -v
```

### 工作台评测

- `python -m tests.evaluate_workbench_e2e --help` 查看真实选型案例的端到端评测参数。启动工作台后，可用 `--attachments-dir` 做带附件的对照评测。
- `python -m tests.evaluate_attachment_retrieval --help` 查看全文检索和混合检索的评测参数。运行评测需要安装 `rag` 扩展依赖。
- `python -m tests.evaluate_research_workflow --help` 查看用附件检索结果评测研究编排和报告生成的参数。运行评测需要配置 DeepSeek。
