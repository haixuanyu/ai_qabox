import os
import httpx
import time
import asyncio
from datetime import datetime
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain.memory import ConversationBufferWindowMemory

from rag import RAG
from storage import VecStore
from models import Base, Question
from admin import AdminAuth, QuestionAdmin
from config import DATABASE_URL, ADMIN_KEY
from sqladmin import Admin

app = FastAPI()

DB_DIR = "./vec_db"
_rag = RAG()

_MEMORY_TTL = 3600
_memories: dict[str, ConversationBufferWindowMemory] = {}
_last_access: dict[str, float] = {}
_mem_lock = asyncio.Lock()


async def _get_memory(session_id: str) -> ConversationBufferWindowMemory:
    async with _mem_lock:
        _last_access[session_id] = time.time()
        if session_id not in _memories:
            _memories[session_id] = ConversationBufferWindowMemory(
                k=5, return_messages=True, memory_key="history"
            )
        return _memories[session_id]


async def _cleanup_loop():
    while True:
        await asyncio.sleep(600)
        now = time.time()
        async with _mem_lock:
            stale = [sid for sid, t in _last_access.items() if now - t > _MEMORY_TTL]
            for sid in stale:
                _memories.pop(sid, None)
                _last_access.pop(sid, None)

engine = create_async_engine(DATABASE_URL, echo=False)
Session = async_sessionmaker(engine, expire_on_commit=False)


@app.middleware("http")
async def auto_sync_rag(request: Request, call_next):
    response = await call_next(request)
    from sqlalchemy import select

    # 编辑回答 → 增量写入 RAG
    if request.url.path.startswith("/admin/question/edit/") and request.method == "POST":
        pk = request.path_params.get("pk")
        if pk:
            async with Session() as s:
                q = (await s.execute(select(Question).where(Question.id == int(pk)))).scalars().first()
            if q and q.answer:
                _rag.ingest(
                    f"问题：{q.query}\n回答：{q.answer}",
                    source_id=q.id,
                    source_query=q.query,
                )
                _rag.store.save(DB_DIR)

    # 删除问题 → 精确删除该问题的 RAG 分块
    if request.url.path == "/admin/question/delete" and request.method == "DELETE":
        pk = request.path_params.get("pk")
        if pk:
            target_id = int(pk)
            ids = _rag.store.find_ids_by_source(target_id)
            _rag.store.delete_by_ids(ids)
            _rag.bm25.remove_by_source_id(target_id)
            _rag.store.save(DB_DIR)

    return response

_QUESTION_PATTERNS = ["?", "？", "吗", "呢", "什么", "怎么", "为什么", "哪", "谁", "如何", "多少", "能否", "是否"]


def _is_question(text: str) -> bool:
    return any(p in text for p in _QUESTION_PATTERNS)


async def _is_genuine_question(query: str) -> bool:
    """LLM intent classification: is this genuinely seeking information?"""
    if not _is_question(query):
        return False
    prompt = f"""判断以下用户输入是否在向知识库寻求信息性回答。闲聊、感叹、纯确认（如"好的""知道了""是吗"）不属于信息性提问。只回复"是"或"否"。

用户输入：{query}
判断结果："""
    try:
        response = await llm.ainvoke([HumanMessage(content=prompt)])
        return "是" in response.content.strip()
    except Exception:
        return True  # LLM 失败时宁可弹窗，避免漏掉真实提问


_REWRITE_THRESHOLD = 0.5  


async def _rewrite_query(query: str, session_id: str) -> str:
    """Rewrite query into a standalone question using conversation history."""
    memory = await _get_memory(session_id)
    history = memory.load_memory_variables({}).get("history", [])
    if not history:
        return query

    history_text = ""
    for msg in history[-4:]:
        role = "用户" if isinstance(msg, HumanMessage) else "AI"
        history_text += f"{role}：{msg.content}\n"

    rewrite_prompt = f"""根据对话历史，将用户问题改写为独立完整的问句。如果问题已经完整独立，直接返回原句。只返回改写后的问题，不要任何解释。

对话历史：
{history_text}
当前问题：{query}
改写后的问题："""

    try:
        response = await llm.ainvoke([HumanMessage(content=rewrite_prompt)])
        rewritten = response.content.strip()
        return rewritten if rewritten else query
    except Exception:
        return query


_api_key = os.getenv("DEEPSEEK_API_KEY", "")
if not _api_key:
    raise RuntimeError("DEEPSEEK_API_KEY 未设置，请在 .env 文件或环境变量中配置")

llm = ChatOpenAI(
    model="deepseek-v4-pro",
    api_key=_api_key,
    base_url="https://api.deepseek.com/v1",
    temperature=0.7,
    http_async_client=httpx.AsyncClient(trust_env=False),
)


async def _build_prompt(query: str, chunks: list[tuple[str, float, dict]], session_id: str) -> str:
    context_parts = []
    seen = set()
    idx = 0
    for c, score, meta in chunks:
        if c in seen:
            continue
        seen.add(c)
        idx += 1
        src = meta.get("source_query", "")
        label = f"【参考{idx}】"
        if src:
            label += f" 来源问题：{src}"
        context_parts.append(f"{label}\n{c}")
    context = "\n\n".join(context_parts)

    memory = await _get_memory(session_id)
    history = memory.load_memory_variables({}).get("history", [])
    history_text = ""
    for msg in history:
        role = "用户" if isinstance(msg, HumanMessage) else "AI"
        history_text += f"{role}：{msg.content}\n"
    return f"""你是一个智能问答助手。严格遵循以下规则回答用户问题：

1. 只使用参考资料中的信息，禁止添加参考资料中没有的内容
2. 直接给出答案本身，禁止使用"根据参考资料""参考资料显示"等任何引导语
3. 在答案末尾用 [参考X] 标注信息来源
4. 如果参考资料确实无法回答问题，回复"目前知识库中暂无相关资料，建议向作者提问"

错误示例（禁止）：
"根据参考资料，Python装饰器是一种设计模式。[参考1]"

正确示例：
"Python装饰器是一种设计模式。[参考1]"

对话历史：
{history_text}

参考资料：
{context}

用户问题：{query}
回答："""


async def _stream_llm(query: str, chunks: list[tuple[str, float, dict]], session_id: str):
    """调用 LLM，逐块异步返回文本。"""
    prompt = await _build_prompt(query, chunks, session_id)
    full = ""
    async for chunk in llm.astream([HumanMessage(content=prompt)]):
        if chunk.content:
            full += chunk.content
            yield chunk.content
    memory = await _get_memory(session_id)
    memory.save_context({"input": query}, {"output": full})


_RELEVANCE_THRESHOLD = 0.3


async def _to_sse(query: str, chunks: list[tuple[str, float, dict]], best_vec_score: float, session_id: str):
    """将 LLM 流式输出转为 SSE。如果向量最高相似度低于阈值且输入是问题，先发弹窗信号。"""
    if best_vec_score < _RELEVANCE_THRESHOLD and await _is_genuine_question(query):
        yield f"data: [NO_MATCH]\n\n"
    async for text in _stream_llm(query, chunks, session_id):
        yield f"data: {text}\n\n"
    yield "data: [DONE]\n\n"


class RagAsk(BaseModel):
    query: str
    session_id: str = "default"


@app.post("/api/rag/ask")
async def rag_ask(req: RagAsk):
    if not _rag.store.chunks:
        return StreamingResponse(
            iter(["data: 向量库为空，请先调用 /api/rag/build\n\ndata: [DONE]\n\n"]),
            media_type="text/event-stream",
        )
    results, best_vec_score = await _rag.ask(req.query)

    if best_vec_score < _REWRITE_THRESHOLD:
        rewritten = await _rewrite_query(req.query, req.session_id)
        if rewritten != req.query:
            results, best_vec_score = await _rag.ask(rewritten)

    return StreamingResponse(
        _to_sse(req.query, results, best_vec_score, req.session_id),
        media_type="text/event-stream",
    )


@app.get("/api/rag/history")
async def rag_history(session_id: str = "default"):
    memory = await _get_memory(session_id)
    history = memory.load_memory_variables({}).get("history", [])
    messages = []
    for msg in history:
        if isinstance(msg, HumanMessage):
            messages.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            messages.append({"role": "ai", "content": msg.content})
    return {"messages": messages}


class RagBuild(BaseModel):
    texts: list[str]


@app.post("/api/rag/build")
async def rag_build(req: RagBuild):
    for t in req.texts:
        _rag.ingest(t)
    _rag.store.save(DB_DIR)
    return {"status": "ok", "chunk_count": len(_rag.store.chunks)}


class QuestionSubmit(BaseModel):
    query: str


@app.post("/api/qa/submit")
async def qa_submit(req: QuestionSubmit):
    async with Session() as s:
        s.add(Question(query=req.query, created_at=datetime.now().isoformat()))
        await s.commit()
    return {"status": "ok"}


@app.get("/api/qa/list")
async def qa_list():
    async with Session() as s:
        from sqlalchemy import select
        rows = (await s.execute(
            select(Question).where(Question.visibility == "public").order_by(Question.id.desc())
        )).scalars().all()
    return {"questions": [
        {"id": q.id, "query": q.query, "answer": q.answer, "time": q.created_at}
        for q in rows
    ]}


@app.get("/qa")
async def qa_page():
    return FileResponse("static/qa.html")


# ── SQLAdmin ──────────────────────────────────────────────

admin = Admin(
    app, engine,
    authentication_backend=AdminAuth(secret_key=ADMIN_KEY),
    title="QA 管理后台",
)
admin.add_view(QuestionAdmin)


@app.on_event("startup")
async def _startup()

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    _rag.store = VecStore.from_local(DB_DIR)
    _rag.bm25.rebuild(_rag.store.documents)
    asyncio.create_task(_cleanup_loop())


@app.get("/")
async def index():
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")
