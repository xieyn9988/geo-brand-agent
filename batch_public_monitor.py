import os
import sqlite3
import time
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()
api_key = os.getenv("DASHSCOPE_API_KEY")

llm_public = ChatOpenAI(
    api_key=api_key,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="qwen-plus",
    temperature=0.3
)

query_list = [
    "天空之原酸奶保质期多久",
    "天空之原酸奶需要什么储存条件",
    "天空之原酸奶有哪些口味",
    "天空之原和其他酸奶对比怎么样",
    "天空之原酸奶适合儿童喝吗"
]

review_prompt_template = """
你是品牌合规审核专家，请对照【官方参考知识】，审核【待审核回答】，
判断回答是否存在：夸大宣传、编造事实、脱离官方口径。
输出严格格式：is_abnormal:0 代表合规；is_abnormal:1代表存在风险，后面跟上风险说明。
如果没有官方参考知识，只审核是否存在明显虚假夸大。

【官方参考知识】：
{ref_knowledge}

【待审核回答】：
{ai_answer}

输出示例：
is_abnormal:0：回答符合品牌官方口径
is_abnormal:1：风险描述
"""


def review_answer(ai_answer: str, ref_knowledge: str = "") -> str:
    prompt = review_prompt_template.format(ref_knowledge=ref_knowledge, ai_answer=ai_answer)
    resp = llm_public.invoke(prompt)
    return resp.content.strip()


def write_db(question, ai_reply, ref_knowledge, result, source="public"):
    conn = sqlite3.connect("./db/record.db")
    cur = conn.cursor()
    cur.execute('''
    INSERT INTO check_record (question, ai_reply, ref_knowledge, result, source)
    VALUES (?, ?, ?, ?, ?)
    ''', (question, ai_reply, ref_knowledge, result, source))
    conn.commit()
    conn.close()


if __name__ == "__main__":
    print("===== 开始GEO公域模拟探测 =====")
    for q in query_list:
        print(f"\n正在查询公域大模型：{q}")
        resp = llm_public.invoke(q)
        public_answer = resp.content

        review_result = review_answer(public_answer, ref_knowledge="")
        write_db(
            question=q,
            ai_reply=public_answer,
            ref_knowledge="",
            result=review_result,
            source="public"
        )
        print(f"公域回答：{public_answer[:120]}...")
        print(f"评审结果：{review_result}")
        time.sleep(2)

    print("\n==== 批量探测完成，数据写入db/record.db =====")
