import sqlite3
import pandas as pd


def calc_report(source_filter=None):
    conn = sqlite3.connect("./db/record.db")
    sql = """
    SELECT id,question,ai_reply,result,source,create_time FROM check_record
    """
    if source_filter:
        sql += f" WHERE source='{source_filter}'"

    df = pd.read_sql(sql, conn)
    conn.close()
    if df.empty:
        return None, df

    total = len(df)
    risk_cnt = df['result'].str.contains("is_abnormal:1", na=False).sum()
    risk_rate = risk_cnt / total if total > 0 else 0
    report = {
        "数据源": source_filter if source_filter else "全部",
        "总检测条数": total,
        "风险异常条数": risk_cnt,
        "异常率": f"{risk_rate:.2%}"
    }
    return report, df


if __name__ == "__main__":
    print("==== GEO监测统计报表 ====\n")
    rep_all, _ = calc_report()
    print("【全部记录】", rep_all)

    rep_inner, _ = calc_report("inner")
    print("【内部校验 inner】", rep_inner)

    rep_public, _ = calc_report("public")
    print("【公域GEO监测 public】", rep_public)

    _, df_all = calc_report()
    df_all.to_csv("./geo_report.csv", encoding="utf‑8‑sig", index=False)
    print("\n完整报告导出至 geo_report.csv")
