# Tullius: chatbot de atendimento acadêmico da UNEMAT

Assistente virtual que responde, pelo WhatsApp, dúvidas sobre editais, auxílios estudantis, ingresso, avaliação docente e o projeto pedagógico do curso, com base em documentos oficiais da UNEMAT (Campus de Barra do Bugres).

O projeto é o artefato do Trabalho de Conclusão de Curso II de Ciência da Computação.

- **Autor:** Kauan Marcos da Silva
- **Orientador:** Luciano Zamperetti Wolski

## Como funciona

O assistente usa RAG (Retrieval-Augmented Generation): ele recupera os trechos dos documentos mais parecidos com a pergunta e entrega esses trechos ao modelo de linguagem como contexto.

```
Indexação:  PDFs → Docling → HybridChunker → embeddings (Ollama) → Milvus Lite
Consulta:   WhatsApp → Evolution API → FastAPI → LangChain → Milvus + Gemma 4 E2B → resposta
```

Na consulta, a pergunta é reformulada em 3 variações. As 4 consultas (original e variações) buscam 5 trechos cada no Milvus, os candidatos são reunidos sem repetição, mantendo a maior similaridade, e os 5 melhores formam o contexto. O histórico da conversa, separado por contato, é usado somente na geração da resposta.

## Tecnologias

| Função                                 | Ferramenta                                                        |
| -------------------------------------- | ----------------------------------------------------------------- |
| Extração dos PDFs e divisão em trechos | Docling e HybridChunker                                           |
| Modelos locais                         | Ollama (`qwen3-embedding:0.6b`, `nomic-embed-text`, `gemma4:e2b`) |
| Banco vetorial                         | Milvus Lite (arquivo `faculdade.db`)                              |
| Orquestração e histórico               | LangChain                                                         |
| API HTTP                               | FastAPI e Uvicorn                                                 |
| Canal WhatsApp                         | Evolution API v2.3.7, com Postgres 15 e Redis 7, em Docker        |

