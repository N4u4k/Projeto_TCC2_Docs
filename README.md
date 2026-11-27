# Tullius: chatbot RAG de atendimento acadêmico (UNEMAT)

Assistente que responde, pelo WhatsApp, dúvidas sobre editais, auxílios estudantis, ingresso, avaliação docente e o projeto pedagógico do curso, com base em documentos oficiais da UNEMAT. Este repositório também contém o experimento que compara dois modelos de embeddings: `nomic-embed-text` (v1.5) e `qwen3-embedding:0.6b`.

## Como funciona

```
Indexação:  PDF/MD → Docling → HybridChunker → embeddings (Ollama) → Milvus Lite
Consulta:   WhatsApp → Evolution API → FastAPI → LangChain → Milvus + Gemma 4 E2B → resposta
```

Cada pergunta gera 3 variações. As 4 consultas buscam 5 trechos cada, os candidatos são reunidos sem repetição e os 5 melhores formam o contexto enviado ao modelo.

## Requisitos

- Python 3.12
- [Ollama](https://ollama.com) com os modelos:
  ```
  ollama pull nomic-embed-text
  ollama pull qwen3-embedding:0.6b
  ollama pull gemma4:e2b
  ```
- Docker (somente para a Evolution API, usada no canal WhatsApp)

```
pip install -r requirements.txt
```

## Arquivos

| Arquivo | Descrição |
|---|---|
| `processamento_dados_nomic_corrigido.py` | Processa os documentos e indexa no Milvus com o Nomic |
| `processamento_dados_qwen_corrigido.py` | Mesmo processo com o Qwen3-Embedding |
| `assistente_nomic_teste.py` | Roda o experimento com o pipeline Nomic |
| `assistente_qwen_teste.py` | Roda o experimento com o pipeline Qwen3 |
| `api.py` | Endpoint `POST /perguntar`, que recebe as mensagens da Evolution API |
| `docker-compose.yml` | Evolution API, Postgres e Redis |
| `perguntas.csv`, `gabarito.csv` | 50 perguntas e o trecho de referência de cada uma |
| `perguntas_gabarito.xlsx` | Mesmas perguntas e gabarito em planilha |
| `avaliacao_cega_respostas_v2.xlsx` | Planilha para avaliar as respostas sem ver o modelo |
| `notas_respostas_v2.csv` | Notas de 0 a 2 por pergunta e pipeline |
| `figura1_fluxo_geral.png`, `figura2_funcionamento_assistente.png` | Diagramas |

## Como reproduzir o experimento

1. Coloque os 11 documentos (PDF ou Markdown) na pasta de documentos indicada no topo de cada script de processamento.
2. Indexe com cada modelo:
   ```
   python processamento_dados_nomic_corrigido.py
   python processamento_dados_qwen_corrigido.py
   ```
3. Rode as 50 perguntas em cada pipeline:
   ```
   python assistente_nomic_teste.py --experimento perguntas.csv --respostas
   python assistente_qwen_teste.py  --experimento perguntas.csv --respostas
   ```
   Sem `--respostas`, o script só recupera e grava os trechos. As saídas são `resultados_experimento_v2.jsonl` (trechos recuperados) e `respostas_experimento_v2.jsonl` (respostas). As três variações de cada pergunta são geradas uma vez e reutilizadas nos dois pipelines.
4. Dê as notas (0, 1 ou 2) comparando cada resposta com o gabarito. A planilha `avaliacao_cega_respostas_v2.xlsx` embaralha a ordem e oculta o modelo.

## Configuração do WhatsApp

Crie o `evolution.env` com a chave da API, a partir de um modelo sem valores reais, e suba os serviços:

```
docker compose up -d
uvicorn api:app --host 0.0.0.0 --port 8000
```

Não publique o `evolution.env` com chaves reais nem conversas de usuários.

## Observações

- A geração usa temperatura 1,0, então as respostas podem variar entre execuções.
- Os dois pipelines usam chunkings diferentes, porque cada um usa o tokenizador do seu modelo (737 trechos no Nomic e 681 no Qwen3).
- Os documentos-fonte pertencem à UNEMAT e seguem a condição de uso original.
