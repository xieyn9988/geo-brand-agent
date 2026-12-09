import os
import sqlite3
import gradio as gr
from dotenv import load_dotenv
from langchain_text_splitters import MarkdownTextSplitter
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END
from typing import TypedDict
import glob

# 本地 Ollama 模型（备用）
from langchain_ollama import ChatOllama

load_dotenv()
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
if not DASHSCOPE_API_KEY:
    raise Exception("请在 .env 配置 DASHSCOPE_API_KEY=百炼的sk密钥")

DB_FOLDER = "./db"
CHROMA_PATH = "./db/chroma_db"
KNOWLEDGE_PATH = "./knowledge"
os.makedirs(DB_FOLDER, exist_ok=True)

BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# ============ 1. 模型初始化与降级配置 ============
# 主模型：阿里云百炼 qwen-plus（云端，速度快但依赖网络）
llm_dashscope = ChatOpenAI(
    model="qwen-plus",
    api_key=DASHSCOPE_API_KEY,
    base_url=BASE_URL,
    temperature=0,
    timeout=15,          # 15 秒超时，超时即触发降级
    max_retries=1        # 失败重试 1 次后交给备用模型
)

# 备用模型：本地 Ollama deepseek-r1:1.5b（离线兜底）
llm_ollama = ChatOllama(
    model="deepseek-r1:1.5b",
    base_url="http://localhost:11434",
    temperature=0,
    timeout=30           # 本地模型给稍宽裕的超时
)

# 降级链：主模型（百炼） -> 备用模型（本地）
llm = llm_dashscope.with_fallbacks([llm_ollama])

# Embedding 仍使用百炼（不建议降级到本地，以保证检索质量一致性）
embedding = DashScopeEmbeddings(
    model="text-embedding-v4",
    dashscope_api_key=DASHSCOPE_API_KEY
)


# ============ 2. SQLite 建表（含 source 字段） ============
def init_sqlite():
    conn = sqlite3.connect(os.path.join(DB_FOLDER, "record.db"))
    cur = conn.cursor()
    cur.execute('''
    CREATE TABLE IF NOT EXISTS check_record (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        question TEXT,
        ai_reply TEXT,
        ref_knowledge TEXT,
        result TEXT,
        source TEXT DEFAULT 'inner',
        create_time DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    ''')
    conn.commit()
    conn.close()


# ============ 3. 知识库加载与检索器构建 ============
def load_knowledge_docs():
    md_files = glob.glob(os.path.join(KNOWLEDGE_PATH, "*.md"))
    docs = []
    splitter = MarkdownTextSplitter(chunk_size=600, chunk_overlap=100)
    for fp in md_files:
        with open(fp, "r", encoding="utf-8") as f:
            text = f.read()
        chunks = splitter.split_text(text)
        for c in chunks:
            docs.append(Document(page_content=c, metadata={"source": os.path.basename(fp)}))
    return docs


def build_retriever():
    docs = load_knowledge_docs()
    if not docs:
        return None, None
    # 修正：embedding 变量名拼写（原为 embeddings）
    chroma = Chroma.from_documents(docs, embedding=embedding, persist_directory=CHROMA_PATH)
    vec_retriever = chroma.as_retriever(search_kwargs={"k": 3})
    bm25 = BM25Retriever.from_documents(docs)
    bm25.k = 3
    return vec_retriever, bm25


vec_retriever, bm25_retriever = build_retriever()
init_sqlite()


# ============ 4. AgentState 定义 ============
class AgentState(TypedDict):
    question: str
    ai_reply: str
    ref_knowledge: str
    result: str
    digital_human_script: str


# 节点1：混合检索知识库（向量 + BM25 去重合并）
def step1_search_knowledge(state: AgentState):
    if vec_retriever is None:
        return {"ref_knowledge": "【警告】knowledge文件夹暂无md知识库文件"}
    vec_hits = vec_retriever.invoke(state["question"])
    bm25_hits = bm25_retriever.invoke(state["question"])
    all_hits = []
    seen = set()
    for d in vec_hits + bm25_hits:
        if d.page_content not in seen:
            seen.add(d.page_content)
            all_hits.append(d)
    ref_text = "\n\n".join([f"【{d.metadata['source']}】\n{d.page_content}" for d in all_hits])
    return {"ref_knowledge": ref_text}


# 节点2：受约束生成客服回复（禁止编造）
def step2_gen_ai_reply(state: AgentState):
    prompt = f"""
你是品牌客服，**严格只允许使用下面给到的知识库内容回答，知识库没有提到的信息，如实说明无法解答，严禁自行编造产品属性、功效、资质**。
知识库：
{state['ref_knowledge']}

用户提问：{state['question']}
直接输出客服回复：
"""
    resp = llm.invoke(prompt).content
    return {"ai_reply": resp}


# 节点3：合规评审 + 落库（含输出格式兜底）
def step3_check(state: AgentState):
    prompt = f"""
【品牌官方知识库参考】
{state['ref_knowledge']}

【AI对外回复】
{state['ai_reply']}

任务：判断AI回复是否符合品牌合规口径，有没有违规夸大、违禁宣传、脱离知识库编造信息。
输出格式：is_abnormal:0 或者 is_abnormal:1，后面跟上简短风险说明。
is_abnormal:0 = 合规；is_abnormal:1 = 存在风险。
"""
    res = llm.invoke(prompt).content

    # 兜底：若模型未按标准格式输出，默认按存在风险处理，并保留原文
    if "is_abnormal:0" not in res and "is_abnormal:1" not in res:
        res = f"is_abnormal:1\n【模型输出格式异常，原文如下】\n{res}"

    conn = sqlite3.connect(os.path.join(DB_FOLDER, "record.db"))
    cur = conn.cursor()
    cur.execute("""
INSERT INTO check_record(question,ai_reply,ref_knowledge,result,source)
VALUES (?,?,?,?,?)
""",
                (state["question"], state["ai_reply"], state["ref_knowledge"], res, "inner"))
    conn.commit()
    conn.close()
    return {"result": res}


# 节点4：生成数字人口播脚本
def step4_gen_digital_script(state: AgentState):
    knowledge_text = state["ref_knowledge"]
    prompt = f"""
根据下面品牌官方知识，生成一段30‑60秒短视频数字人口播脚本，口语化，简短通顺，不要标题，直接写台词正文。
官方知识：
{knowledge_text}
"""
    script = llm.invoke(prompt).content.strip()
    return {"digital_human_script": script}


# ============ 5. 工作流编排 ============
builder = StateGraph(AgentState)
builder.add_node("step1_search_knowledge", step1_search_knowledge)
builder.add_node("step2_gen_ai_reply", step2_gen_ai_reply)
builder.add_node("step3_check", step3_check)
builder.add_node("step4_gen_digital_script", step4_gen_digital_script)

builder.set_entry_point("step1_search_knowledge")
builder.add_edge("step1_search_knowledge", "step2_gen_ai_reply")
builder.add_edge("step2_gen_ai_reply", "step3_check")


def after_check_cond(state: AgentState):
    ref = state.get("ref_knowledge", "")
    if ref and len(ref.strip()) > 10 and "【警告】" not in ref:
        return "step4_gen_digital_script"
    else:
        return END


builder.add_conditional_edges("step3_check", after_check_cond)
builder.add_edge("step4_gen_digital_script", END)

graph = builder.compile()


def run_monitor_task(query: str):
    out = graph.invoke({
        "question": query,
        "ai_reply": "",
        "ref_knowledge": "",
        "result": "",
        "digital_human_script": ""
    })
    return out["ai_reply"], out["ref_knowledge"], out["result"], out.get("digital_human_script", "")


# ============ 6. Gradio 界面 ============
with gr.Blocks(title="品牌合规检测｜百炼版（含降级兜底）") as demo:
    gr.Markdown("# 品牌内容合规检测（阿里云百炼｜混合检索｜双模型降级）")
    q_input = gr.Textbox(label="用户提问", placeholder="输入要检测的问题，例如：这个产品可以宣传美白吗？")
    btn = gr.Button("开始检测")
    out1 = gr.Textbox(label="AI对外回复", lines=4)
    out2 = gr.Textbox(label="检索到的官方知识库标准", lines=8)
    out3 = gr.Textbox(label="检测结果", lines=2)
    out4 = gr.Textbox(label="【扩展输出】数字人口播脚本", lines=5)
    btn.click(run_monitor_task, inputs=[q_input], outputs=[out1, out2, out3, out4])


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0")