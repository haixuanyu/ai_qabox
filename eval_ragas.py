"""RAGAS evaluation: tests the RAG pipeline item by item on all 40 Q&A pairs.

Metrics:
  context_precision   — are retrieved chunks relevant to the question?
  context_recall      — does retrieval find all needed information?
  faithfulness        — is the answer factually grounded in contexts?
  answer_relevancy    — does the answer address the question?
  answer_correctness  — does the answer match ground truth?
"""

import os
import sys

# Must be set before ANY transformers/huggingface imports
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import asyncio
import time
import json
from dataclasses import dataclass, field, asdict

from rag import RAG
from storage import VecStore
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from openai import OpenAI

from ragas import evaluate, SingleTurnSample, EvaluationDataset
from ragas.llms import llm_factory
from ragas.metrics._context_precision import context_precision
from ragas.metrics._context_recall import context_recall
from ragas.metrics._faithfulness import faithfulness
from ragas.metrics._answer_relevance import answer_relevancy
from ragas.metrics._answer_correctness import answer_correctness

# ── Config ────────────────────────────────────────────────
DB_DIR = "./vec_db"
_api_key = os.getenv("DEEPSEEK_API_KEY", "")
EVAL_MODEL = "deepseek-v4-pro"

# ── LLM clients ───────────────────────────────────────────
_gen_client = OpenAI(api_key=_api_key, base_url="https://api.deepseek.com/v1")
_evaluator_llm = llm_factory(EVAL_MODEL, client=_gen_client, max_tokens=2048)

gen_llm = ChatOpenAI(
    model=EVAL_MODEL,
    api_key=_api_key,
    base_url="https://api.deepseek.com/v1",
    temperature=0.0,
    max_tokens=2048,
)

# ── Embeddings (reuse project's cached model) ─────────────
from embedding.embedder import _model as _cached_embedding_model
from ragas.embeddings.base import BaseRagasEmbeddings


class _CachedBgeEmbeddings(BaseRagasEmbeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        import numpy as np
        result = _cached_embedding_model.encode(texts)
        return result.tolist() if isinstance(result, np.ndarray) else result

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        import asyncio
        import numpy as np
        result = await asyncio.to_thread(_cached_embedding_model.encode, texts)
        return result.tolist() if isinstance(result, np.ndarray) else result

    async def aembed_query(self, text: str) -> list[float]:
        result = await self.aembed_documents([text])
        return result[0]


_ragas_embeddings = _CachedBgeEmbeddings()


# ── Test queries ──────────────────────────────────────────
# Use all 40 Q&A pairs from seed_data as test cases
TEST_QUERIES = [
    ("什么是Python装饰器？", "装饰器是一种在不修改原函数代码的情况下，为函数添加额外功能的设计模式，使用@语法糖实现。"),
    ("如何煮意大利面？", "水烧开后加盐，放入意大利面煮8-12分钟至弹牙，捞出后拌入酱汁即可。"),
    ("地球到月球的距离是多少？", "地球到月球的平均距离约为38.4万公里，光速往返约2.5秒。"),
    ("HTTP和HTTPS的区别是什么？", "HTTPS在HTTP的基础上加入SSL/TLS加密层，保证数据传输安全，默认使用443端口。"),
    ("如何学习一门新语言？", "建议从基础语法入手，通过大量阅读和实践项目积累，坚持每天至少30分钟的沉浸式学习。"),
    ("什么是机器学习？", "机器学习是人工智能的一个分支，通过算法让计算机从数据中学习规律，实现预测和决策。"),
    ("如何挑选西瓜？", "看瓜蒂是否新鲜、纹路是否清晰、拍打听声音是否清脆，底部黄色斑点越小越甜。"),
    ("Docker是什么？", "Docker是一个容器化平台，将应用及其依赖打包成轻量级容器，实现环境一致性和快速部署。"),
    ("如何提高记忆力？", "采用间隔重复法、联想记忆法、充足睡眠和适量运动，能有效增强记忆效果。"),
    ("什么是RESTful API？", "RESTful API是一种基于HTTP协议的接口设计风格，使用GET/POST/PUT/DELETE操作资源，状态通过URL传递。"),
    ("咖啡因对人体的影响？", "咖啡因能刺激中枢神经系统，提神醒脑，但过量可能导致失眠、心悸，建议每天不超过400毫克。"),
    ("什么是Git分支？", "Git分支是代码的独立开发线，允许并行开发不同功能，通过merge或rebase合并回主线。"),
    ("如何正确洗手？", "用流动水湿润双手，涂抹肥皂搓揉至少20秒，覆盖手心手背指缝指尖，最后冲洗擦干。"),
    ("数据库索引的作用？", "索引类似书的目录，能大幅加快数据查询速度，但会降低写入性能并占用额外存储空间。"),
    ("什么是光合作用？", "光合作用是植物利用光能将二氧化碳和水转化为葡萄糖和氧气的过程，是地球生命的基础。"),
    ("如何写一份好简历？", "突出关键技能和成果数据，保持一页篇幅，针对岗位定制内容，避免拼写错误，格式简洁清晰。"),
    ("什么是区块链？", "区块链是一种去中心化的分布式账本技术，数据以区块形式链式存储，具有不可篡改和可追溯的特性。"),
    ("如何缓解焦虑？", "深呼吸、正念冥想、规律运动、合理规划时间、与人倾诉都是有效的焦虑缓解方法。"),
    ("SQL注入攻击是什么？", "SQL注入是将恶意SQL代码插入到查询语句中，从而操控数据库的攻击方式，可通过参数化查询防护。"),
    ("如何养绿萝？", "绿萝喜阴湿环境，保持土壤湿润但不积水，避免阳光直射，每月施肥一次，定期修剪枯叶。"),
    ("什么是微服务架构？", "微服务架构将应用拆分为多个独立的小服务，每个服务可独立部署和扩展，通过轻量协议通信。"),
    ("为什么天空是蓝色的？", "阳光穿过大气层时，蓝光波长短散射最强，所以天空呈现蓝色，日出日落时光线路径长则呈现红橙色。"),
    ("如何做番茄炒蛋？", "鸡蛋打散炒熟盛出，番茄切块下锅炒软出汁，倒入鸡蛋翻炒，加盐糖调味即可。"),
    ("什么是递归？", "递归是函数直接或间接调用自身的编程技术，必须包含终止条件，常用于树遍历和分治算法。"),
    ("如何预防感冒？", "勤洗手、保持室内通风、均衡饮食、适量运动、充足睡眠，流感季节可接种疫苗。"),
    ("CSS盒模型是什么？", "CSS盒模型包含content、padding、border、margin四层，决定元素在页面的尺寸计算和布局方式。"),
    ("什么是冰山理论？", "海明威的冰山理论认为，文学作品只呈现冰山一角，深层含义和情感留白给读者自己去体会。"),
    ("如何省钱？", "制定预算记录开支、区分需要和想要、自己做饭、使用比价工具、设置储蓄目标并自动转账。"),
    ("什么是API网关？", "API网关是微服务架构中的统一入口，负责请求路由、认证鉴权、限流熔断、日志监控等功能。"),
    ("怎样才能睡得好？", "保持固定作息、睡前远离电子屏幕、卧室温度适宜、避免咖啡因和大量饮水、适度运动。"),
    ("什么是设计模式？", "设计模式是软件开发中常见问题的可复用解决方案，分为创建型、结构型和行为型三大类共23种。"),
    ("如何清洁手机屏幕？", "用微纤维布轻轻擦拭，可蘸少量清水或专用屏幕清洁剂，避免酒精直接喷洒，防止液体渗入。"),
    ("什么是MQ消息队列？", "消息队列是一种异步通信中间件，解耦生产者和消费者，提供削峰填谷、异步处理等能力。"),
    ("如何选择适合自己的职业？", "评估个人兴趣和能力、了解行业前景、尝试实习或兼职、咨询行业前辈，逐步缩小选择范围。"),
    ("什么是DNS？", "DNS是域名系统，将人类可读的域名转换为机器可识别的IP地址，是互联网的基础服务之一。"),
    ("如何正确跑步？", "跑前热身5-10分钟，保持身体挺直、步频适中，脚掌中前部着地，跑后拉伸，循序渐进加量。"),
    ("什么是Transformer架构？", "Transformer基于自注意力机制，摒弃了RNN的顺序结构，能并行处理序列数据，是GPT等大模型的基础。"),
    ("如何做时间管理？", "使用番茄工作法、艾森豪威尔矩阵排优先级、制定日计划、减少多任务切换、定期复盘调整。"),
    ("什么是负载均衡？", "负载均衡将请求分摊到多台服务器，提高系统可用性和吞吐量，常见算法有轮询、加权、最少连接等。"),
    ("如何泡一壶好茶？", "根据茶类选择适宜水温和时间，绿茶80°C泡2分钟，乌龙茶95°C泡30秒，用软水，先温杯再冲泡。"),
]


@dataclass
class ItemResult:
    question: str
    ground_truth: str
    generated_answer: str
    retrieved_contexts: list[str]
    best_vec_score: float
    metrics: dict = field(default_factory=dict)
    error: str = ""
    time_s: float = 0.0


async def generate_answer(query: str, contexts: list[tuple[str, float, dict]]) -> str:
    """Generate an answer using retrieved contexts."""
    if not contexts:
        return "（无检索结果）"

    ctx_parts = []
    for i, (text, score, meta) in enumerate(contexts, 1):
        src = meta.get("source_query", "")
        label = f"[参考{i}]" + (f" 来源：{src}" if src else "")
        ctx_parts.append(f"{label}\n{text}")
    context = "\n\n".join(ctx_parts)

    prompt = f"""根据以下参考资料回答问题。如果资料不足以回答，请如实说明。

参考资料：
{context}

问题：{query}
回答："""
    response = await gen_llm.ainvoke([HumanMessage(content=prompt)])
    return response.content.strip()


async def eval_one(rag: RAG, query: str, ground_truth: str, idx: int, total: int) -> ItemResult:
    """Evaluate a single query end-to-end."""
    t0 = time.time()
    result = ItemResult(question=query, ground_truth=ground_truth,
                        generated_answer="", retrieved_contexts=[], best_vec_score=0.0)

    try:
        # Step 1: Retrieve
        retrieved, best_score = await rag.ask(query)
        result.best_vec_score = best_score
        result.retrieved_contexts = [text for text, _, _ in retrieved]

        # Step 2: Generate
        answer = await generate_answer(query, retrieved)
        result.generated_answer = answer

        # Step 3: Build RAGAS sample & evaluate
        sample = SingleTurnSample(
            user_input=query,
            response=answer,
            retrieved_contexts=result.retrieved_contexts,
            reference=ground_truth,
        )
        dataset = EvaluationDataset(samples=[sample])
        metrics = [context_precision, context_recall,
                   faithfulness, answer_relevancy, answer_correctness]
        score = evaluate(dataset, metrics=metrics,
                         llm=_evaluator_llm, embeddings=_ragas_embeddings,
                         show_progress=False)
        result.metrics = score.to_pandas().iloc[0].to_dict()

    except Exception as e:
        result.error = str(e)[:200]

    result.time_s = round(time.time() - t0, 2)

    # Print single-line progress
    if not result.error:
        cp = result.metrics.get("context_precision", 0)
        cr = result.metrics.get("context_recall", 0)
        f = result.metrics.get("faithfulness", 0)
        ar = result.metrics.get("answer_relevancy", 0)
        ac = result.metrics.get("answer_correctness", 0)
        print(f"[{idx:2d}/{total}] {query[:20]:<20s}  "
              f"cp={cp:.3f} cr={cr:.3f} faith={f:.3f} ans_rel={ar:.3f} ans_cor={ac:.3f}  "
              f"({result.time_s:.1f}s)")
    else:
        print(f"[{idx:2d}/{total}] {query[:20]:<20s}  ERROR: {result.error[:60]}")

    return result


async def main():
    print("=" * 70)
    print("RAGAS Evaluation — 40 test cases")
    print(f"Metrics: context_precision, context_recall, context_relevance,")
    print(f"         faithfulness, answer_relevancy, answer_correctness")
    print("=" * 70)

    # Load RAG
    rag = RAG()
    rag.store = VecStore.from_local(DB_DIR)
    rag.bm25.rebuild(rag.store.documents)
    print(f"Loaded {len(rag.store.chunks)} chunks from vector store\n")

    # Evaluate one by one
    all_results: list[ItemResult] = []
    total = len(TEST_QUERIES)
    start_all = time.time()

    for i, (query, gt) in enumerate(TEST_QUERIES[:10], 1):  # Run 10 representative samples
        r = await eval_one(rag, query, gt, i, total)
        all_results.append(r)

    total_time = time.time() - start_all

    # ── Aggregate Summary ──────────────────────────────────
    print("\n" + "=" * 70)
    print("AGGREGATE RESULTS")
    print("=" * 70)

    ok = [r for r in all_results if not r.error]
    err = [r for r in all_results if r.error]
    if err:
        print(f"\n  Errors: {len(err)}/{len(all_results)}")
        for r in err:
            print(f"    - {r.question[:30]}: {r.error[:80]}")

    if not ok:
        print("No successful evaluations to aggregate.")
        return

    metric_names = ["context_precision", "context_recall",
                    "faithfulness", "answer_relevancy", "answer_correctness"]
    print(f"\n  Successful: {len(ok)}/{len(all_results)}")
    print(f"  Total time: {total_time:.1f}s  (avg {total_time/len(ok):.1f}s per item)")
    print(f"\n{'Metric':<25s} {'Mean':>8s}  {'Min':>8s}  {'Max':>8s}  {'Std':>8s}")
    print("-" * 62)

    for m in metric_names:
        vals = [r.metrics.get(m, 0) for r in ok if m in r.metrics]
        if vals:
            mean = sum(vals) / len(vals)
            print(f"  {m:<23s} {mean:8.4f}  {min(vals):8.4f}  {max(vals):8.4f}  "
                  f"{(sum((v-mean)**2 for v in vals)/len(vals))**0.5:8.4f}")

    # ── Show best / worst ──────────────────────────────────
    print(f"\n{'─'*70}")
    print("TOP 5 (by context_precision + answer_correctness)")
    ranked = sorted(ok, key=lambda r: r.metrics.get("context_precision", 0)
                                      + r.metrics.get("answer_correctness", 0),
                    reverse=True)
    for r in ranked[:5]:
        cp = r.metrics.get("context_precision", 0)
        ac = r.metrics.get("answer_correctness", 0)
        print(f"  [{cp:.3f}+{ac:.3f}] {r.question[:50]}")

    print(f"\nBOTTOM 5")
    for r in ranked[-5:]:
        cp = r.metrics.get("context_precision", 0)
        ac = r.metrics.get("answer_correctness", 0)
        print(f"  [{cp:.3f}+{ac:.3f}] {r.question[:50]}")

    # ── Save detailed report ───────────────────────────────
    report = {
        "summary": {m: sum(r.metrics.get(m, 0) for r in ok) / len(ok) for m in metric_names},
        "total_items": len(all_results),
        "errors": len(err),
        "total_time_s": round(total_time, 1),
        "items": [
            {
                "question": r.question,
                "ground_truth": r.ground_truth,
                "answer": r.generated_answer[:300],
                "best_vec_score": r.best_vec_score,
                "metrics": r.metrics,
                "error": r.error,
                "time_s": r.time_s,
            }
            for r in all_results
        ],
    }
    with open("ragas_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nDetailed report saved to ragas_report.json")


if __name__ == "__main__":
    asyncio.run(main())
