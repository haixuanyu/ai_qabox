"""Generate 40 seed Q&A pairs and ingest into RAG."""
import asyncio
from datetime import datetime
from sqlalchemy import select
from models import Base, Question
from config import DATABASE_URL
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker

QA_PAIRS = [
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


async def main():
    engine = create_async_engine(DATABASE_URL, echo=False)
    Session = async_sessionmaker(engine, expire_on_commit=False)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with Session() as s:
        for query, answer in QA_PAIRS:
            q = Question(query=query, answer=answer, visibility="public", created_at=datetime.now().isoformat())
            s.add(q)
        await s.commit()

    async with Session() as s:
        count = (await s.execute(select(Question))).scalars().all()
        print(f"Inserted {len(count)} questions with answers.")

    # Ingest into RAG
    from rag import RAG
    rag = RAG()
    for i, (query, answer) in enumerate(QA_PAIRS, 1):
        rag.ingest(f"问题：{query}\n回答：{answer}", source_id=i, source_query=query)
    rag.store.save("./vec_db")
    print(f"RAG ingested {len(QA_PAIRS)} pairs, total chunks: {len(rag.store.chunks)}")

    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
