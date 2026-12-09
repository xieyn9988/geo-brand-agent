# GEO 品牌合规检测 Agent（Demo）

> 基于 **LangGraph + 向量/BM25 混合检索** 的品牌 AI 回答合规监测演示项目。

在大模型（AI 搜索、智能客服、对话助手）逐步成为品牌对外信息入口的背景下，大模型的回答很容易出现**口径不一致、夸大宣传、脱离官方资料编造**等问题，而人工逐条审核成本极高。本项目通过「知识库检索 → 受约束生成 → 合规评审」的自动化链路，检测品牌 AI 回答是否符合官方口径，并将每次检测结果结构化落库，为 GEO（Generative Engine Optimization）场景下的品牌内容治理提供一个可运行的最小闭环。

---

## 功能特性

- **知识库底座**：自动扫描 `knowledge/` 下的 Markdown 文档，按 600 字符 / 100 重叠切片，向量化写入 Chroma。
- **混合检索召回**：向量语义检索（`text-embedding-v4`）+ BM25 关键词检索双路召回，按内容去重合并，返回 Top-K 官方口径片段。
- **受约束回答生成**：Prompt 强制模型「只能使用知识库内容作答」，知识库未覆盖的问题如实说明无法解答，抑制幻觉与编造。
- **自动合规评审**：由 LLM 对照知识库判断回答是否存在夸大宣传、违禁表述、脱离知识库编造等问题，输出 `is_abnormal:0`（合规）或 `is_abnormal:1`（存在风险）及风险说明。
- **检测记录入库**：问题、AI 回复、引用知识、评审结果自动写入 SQLite（`db/record.db`）。
- **可视化界面**：Gradio 页面输入问题即可查看「AI 对外回复 / 命中的官方口径 / 检测结果」。
- **容器化交付**：提供 Dockerfile，支持私有化部署。

---

## 工作流程

```
用户提问
   │
   ▼
┌──────────────────────┐
│ Step1 知识库混合检索  │  Chroma 向量检索 + BM25 关键词检索
│                      │  → 去重合并 → 引用片段 ref_knowledge
└──────────┬───────────┘
           ▼
┌──────────────────────┐
│ Step2 生成品牌回复    │  仅依据 ref_knowledge 作答，禁止编造
└──────────┬───────────┘
           ▼
┌──────────────────────┐
│ Step3 合规评审        │  LLM 对照知识库判断是否违规
│                      │  → is_abnormal:0/1 + 风险说明
└──────────┬───────────┘
           ▼
   SQLite 落库 + Gradio 展示
```

工作流由 **LangGraph** 的 `StateGraph` 编排（`AgentState`：`question` / `ai_reply` / `ref_knowledge` / `result`），三个节点串行执行。

---

## 技术栈

| 分类 | 技术 |
| --- | --- |
| 语言 | Python 3.10+ |
| Agent 编排 | LangGraph |
| LLM 应用框架 | LangChain、langchain-openai |
| 大模型 | 阿里云百炼 `qwen-plus`（OpenAI 兼容接口） |
| Embedding | 百炼 `text-embedding-v4` |
| 向量库 | Chroma |
| 关键词检索 | BM25（rank_bm25） |
| 数据存储 | SQLite |
| Web UI | Gradio |
| 部署 | Docker |

---

## 项目结构

```
geo-brand-agent/
├── app.py                  # 主程序：知识库加载、混合检索、LangGraph 工作流、Gradio 界面
├── knowledge/              # 品牌官方知识库（Markdown）
│   └── brand_demo.md       # 示例品牌口径（虚构品牌「天空之原」）
├── db/
│   ├── chroma_db/          # Chroma 向量库持久化目录（自动生成）
│   └── record.db           # 检测记录 SQLite（自动生成）
├── requirements.txt
├── Dockerfile
├── .env                    # 环境变量（需自行创建，勿提交密钥）
└── README.md
```

---

## 快速开始

### 1. 环境准备

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

在项目根目录创建 `.env`：

```env
DASHSCOPE_API_KEY=sk-xxxxxxxxxxxxxxxx   # 阿里云百炼 API Key
```

> 申请地址：阿里云百炼控制台（DashScope）。代码中模型与接口地址目前固定为 `qwen-plus` 和百炼 OpenAI 兼容端点 `https://dashscope.aliyuncs.com/compatible-mode/v1`，如需更换请修改 `app.py` 中的 `llm` / `embedding` 配置。

### 3. 准备知识库

将品牌官方资料整理为 Markdown 文件放入 `knowledge/`（可放多个 `.md` 文件）。仓库自带示例 `knowledge/brand_demo.md`：

```markdown
# 天空之原 品牌官方口径
## 产品FAQ
Q：保质期多久？
A：低温酸奶保质期21天，需要2-6℃冷藏保存。
```

### 4. 启动应用

```bash
python app.py
```

打开 `http://127.0.0.1:7860`，输入待检测问题即可查看结果。

### 5. Docker 部署

```bash
docker build -t geo-brand-agent .
docker run -d --name geo-brand-agent -p 7860:7860 --env-file .env geo-brand-agent
```

> 注意：Gradio 默认监听 `127.0.0.1`。若容器启动后宿主机无法访问，请将 `app.py` 末尾的 `demo.launch()` 改为 `demo.launch(server_name="0.0.0.0")`。

---

## 数据说明

### 知识库

- 位置：`knowledge/*.md`
- 切片参数：`MarkdownTextSplitter(chunk_size=600, chunk_overlap=100)`
- 首次启动时自动向量化并写入 `db/chroma_db`
- 修改知识库后**重启应用**会重新构建索引

### 检测记录表 `check_record`

| 字段 | 说明 |
| --- | --- |
| `id` | 自增主键 |
| `question` | 用户提问 |
| `ai_reply` | 生成的 AI 对外回复 |
| `ref_knowledge` | 命中的官方知识库片段 |
| `result` | 合规评审结果（`is_abnormal:0/1` + 风险说明） |
| `create_time` | 检测时间 |

可用 SQL 快速查看风险记录：

```sql
SELECT create_time, question, result
FROM check_record
WHERE result LIKE 'is_abnormal:1%';
```

---

## 已知限制与后续规划

当前为演示版本，以下能力尚未实现，可按需扩展：

- **检索融合**：目前为向量 + BM25 双路召回后的去重合并，尚未做 RRF 分数融合排序。
- **索引更新**：每次启动都会重建 Chroma 索引；知识库较大时应改为增量更新或按文件指纹缓存。
- **结构化评审输出**：合规结果依赖 LLM 文本输出解析，可改为 JSON Schema / 结构化输出，并增加解析失败兜底。
- **异常处理**：检索或模型调用缺少重试、超时与降级策略，接入生产前需补充。
- **服务化接口**：目前仅提供 Gradio 界面，可增加 FastAPI 接口以便对接业务系统与定时巡检任务。
- **监测指标**：可将检测总量、异常条数、异常率等统计看板化，形成 GEO 监测报表。

---

## 适用场景

- 企业品牌 AI 搜索口径监测（GEO）
- 电商客服话术合规自检
- 内部知识库问答的「幻觉 / 越界回答」抽检
- 品牌官方 FAQ 与对外话术的一致性验证

> 本项目为个人演示 Demo，示例品牌与数据均为虚构。
