# Agentic RAG

基于 LangGraph 的智能 RAG 系统，支持对话记忆、查询澄清和多 Agent 并行检索。

## 特性

- **分层索引** - 小 chunk 精准检索，大 parent chunk 提供上下文
- **对话记忆** - 跨问题保持上下文连贯
- **查询澄清** - 模糊查询自动重写或向用户确认
- **多 Agent 并行** - 复杂查询分解为子查询并行处理
- **上下文压缩** - 长检索循环中保持工作内存精简
- **可观测性** - 支持 Langfuse 追踪

## 快速开始

### 安装

```bash
git clone <your-repo-url>
cd agentic-rag-for-dummies
pip install -r requirements.txt
```

### 配置

复制 `project/.env.example` 为 `project/.env`，设置 API 密钥：

```env
KIMI_API_KEY=your_api_key_here
```

或使用其他 LLM 提供商（OpenAI、Anthropic、Ollama 等），修改 `project/config.py` 中的配置。

### 运行

```bash
cd project
python app.py
```

在浏览器中打开 `http://127.0.0.1:7860` 开始使用。

## 使用说明

1. 将 PDF 文件放入 `docs/` 目录
2. 在 Gradio 界面点击"处理文档"建立索引
3. 开始提问

## 项目结构

```
project/
├── app.py              # 主入口
├── config.py           # 配置中心
├── core/               # RAG 核心逻辑
├── db/                 # 向量数据库
├── rag_agent/          # LangGraph 工作流
└── ui/                 # 界面
```

## 技术栈

- LangGraph - Agent 工作流编排
- Qdrant - 向量数据库
- FastEmbed - 稀疏/稠密混合检索
- Gradio - 交互界面

## License

MIT
