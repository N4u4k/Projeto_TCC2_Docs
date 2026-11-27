import os
os.environ["GRPC_VERBOSITY"] = "ERROR"

import csv
import json
import re
import sys

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
import ollama
from pymilvus import MilvusClient

# ==========================================================================
# Configuração do pipeline (ÚNICO bloco que difere entre Nomic e Qwen3)
# ==========================================================================
NOME_MODELO = "qwen3"               # rótulo gravado no campo "model" dos resultados
EMBED_MODEL = "qwen3-embedding:0.6b"
ARQUIVO_DB = "faculdade_qwen3.db"
COLECAO = "documentos_faculdade"
# Prefixo aplicado SOMENTE às consultas (os documentos foram indexados com o prefixo
# próprio de cada modelo pelo script de processamento).
PREFIXO_CONSULTA = "Instruct: Given a question, retrieve relevant passages that answer it\nQuery: "

TOP_K = 5

# Arquivos do experimento (nomes novos: não misturam com a rodada antiga, que foi
# feita com Nomic sem prefixos). O arquivo de variações é COMPARTILHADO entre os
# dois pipelines, para que ambos recebam exatamente as mesmas consultas.
ARQUIVO_RESULTADOS = "resultados_experimento_v2.jsonl"
ARQUIVO_RESPOSTAS = "respostas_experimento_v2.jsonl"
ARQUIVO_VARIACOES = "variacoes_experimento.json"

# --- Conexão com o banco vetorial ---
if not os.path.exists(ARQUIVO_DB):
    sys.exit(f"Banco não encontrado: {os.path.abspath(ARQUIVO_DB)}\n"
             "Gere-o com carregar_milvus.py a partir do .jsonl deste modelo.")
client = MilvusClient(ARQUIVO_DB)
if not client.has_collection(COLECAO):
    sys.exit(f"A coleção '{COLECAO}' não existe em {ARQUIVO_DB}.")
client.load_collection(COLECAO)


def _detectar_metrica():
    """Lê a métrica do índice. COSINE e IP: maior = melhor; L2: menor = melhor."""
    try:
        for nome in client.list_indexes(COLECAO):
            metrica = str(client.describe_index(COLECAO, nome).get("metric_type", "")).upper()
            if metrica:
                return metrica
    except Exception:
        pass
    return "COSINE"   # padrão do carregar_milvus.py e do quick setup


METRICA = _detectar_metrica()
MAIOR_SCORE_E_MELHOR = METRICA != "L2"

# --- Modelos de linguagem ---
model = ChatOllama(model="gemma4:e2b", temperature=1)
model_reformulador = ChatOllama(model="gemma4:e2b", temperature=0.7)

# --- Prompt com histórico de conversa ---
template = """Seu nome é Tullius.
Você é um assistente de atendimento acadêmico.

Responda às perguntas dos alunos utilizando
as informações disponíveis no contexto.

Se o contexto não contiver informações suficientes
para responder, informe que não possui dados
suficientes para responder com segurança.
Não invente informações.
Não responda nenhum tipo de pergunta que não se remeta à faculdade.

Contexto:
{context}

Pergunta: {pergunta}

Resposta:"""

prompt = ChatPromptTemplate.from_messages([
    ("system", template),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{pergunta}"),
])

chain = prompt | model

# --- Histórico de conversa por sessão ---
store = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]


chain_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="pergunta",
    history_messages_key="history",
)


def verificar_ambiente():
    """Falha cedo, com mensagem clara, se o banco e o modelo de embeddings não combinam."""
    linhas = client.get_collection_stats(COLECAO).get("row_count", 0)
    if not linhas:
        sys.exit(f"A coleção '{COLECAO}' está vazia em {ARQUIVO_DB}.")
    dim_modelo = len(ollama.embed(model=EMBED_MODEL, input=["teste"])["embeddings"][0])
    dim_banco = None
    for campo in client.describe_collection(COLECAO).get("fields", []):
        if "dim" in (campo.get("params") or {}):
            dim_banco = int(campo["params"]["dim"])
    if dim_banco is not None and dim_banco != dim_modelo:
        sys.exit(f"Dimensão incompatível: {EMBED_MODEL} gera {dim_modelo}, "
                 f"mas {ARQUIVO_DB} guarda vetores de {dim_banco}. "
                 "Use o banco gerado com o mesmo modelo.")
    print(f"Banco: {ARQUIVO_DB} | {linhas} trechos | métrica {METRICA} | dim {dim_modelo}")


# --- Reformulação da pergunta (multi-query) ---
def gerar_variacoes_pergunta(pergunta, n=3):
    prompt_reformulacao = f"""Gere {n} formas diferentes de perguntar a mesma coisa abaixo,
reescrevendo com palavras e estruturas diferentes, mas mantendo o mesmo significado.
Responda APENAS com as {n} variações, uma por linha, sem numeração, sem explicações.

Pergunta original: {pergunta}
"""
    resposta = model_reformulador.invoke(prompt_reformulacao)
    variacoes = [linha.strip() for linha in resposta.content.split("\n") if linha.strip()]
    return [pergunta] + variacoes


# --- Busca de contexto no Milvus (multi-query + dedup) ---
def _melhor(novo, antigo):
    return novo > antigo if MAIOR_SCORE_E_MELHOR else novo < antigo


def _como_lista(valor):
    # "paginas" pode estar gravado como texto JSON ou como lista
    if isinstance(valor, str):
        try:
            return json.loads(valor)
        except ValueError:
            return valor
    return valor or []


def buscar_contexto(pergunta, k=TOP_K, perguntas=None):
    """Devolve (contexto, resultados).

    contexto   -> texto enviado ao Gemma para gerar a resposta.
    resultados -> lista dos k trechos recuperados, com metadados e posição (rank).
    perguntas  -> pergunta original + variações já prontas (senão, são geradas aqui).
    """
    if perguntas is None:
        perguntas = gerar_variacoes_pergunta(pergunta)

    consultas = [PREFIXO_CONSULTA + p for p in perguntas]
    vetores = ollama.embed(model=EMBED_MODEL, input=consultas)["embeddings"]

    vistos = {}
    for vetor in vetores:
        busca = client.search(
            COLECAO,
            data=[vetor],
            limit=k,
            output_fields=["texto", "documento_origem", "chunk_id", "paginas", "headings"],
        )
        for r in busca[0]:
            entidade = r["entity"]
            chave = entidade.get("chunk_id") or r["id"]
            score = r["distance"]
            if chave not in vistos or _melhor(score, vistos[chave]["score"]):
                vistos[chave] = {
                    "chunk_id": chave,
                    "documento_origem": entidade.get("documento_origem", ""),
                    "paginas": _como_lista(entidade.get("paginas")),
                    "headings": entidade.get("headings", ""),
                    "score": score,
                    "texto": entidade.get("texto", ""),
                }

    ordenados = sorted(vistos.values(), key=lambda x: x["score"],
                       reverse=MAIOR_SCORE_E_MELHOR)[:k]
    resultados = []
    for rank, item in enumerate(ordenados, start=1):
        item["rank"] = rank
        resultados.append(item)

    contexto = "\n\n".join(
        f"[Fonte: {r['documento_origem']}]\n{r['texto']}" for r in resultados
    )
    return contexto, resultados


# ==========================================================================
# Registro dos resultados
# ==========================================================================
def _gravar_jsonl(caminho, registro):
    with open(caminho, "a", encoding="utf-8") as arquivo:
        arquivo.write(json.dumps(registro, ensure_ascii=False) + "\n")


def salvar_resultados(question_id, pergunta, modelo, resultados):
    _gravar_jsonl(ARQUIVO_RESULTADOS, {
        "question_id": question_id,
        "question": pergunta,
        "model": modelo,
        "top_k": len(resultados),
        "results": resultados,
    })


def _ja_gravado(caminho, question_id, modelo):
    if not os.path.exists(caminho):
        return False
    with open(caminho, encoding="utf-8") as arquivo:
        for linha in arquivo:
            linha = linha.strip()
            if linha:
                r = json.loads(linha)
                if str(r["question_id"]) == str(question_id) and r["model"] == modelo:
                    return True
    return False


def ja_registrado(question_id, modelo):
    return _ja_gravado(ARQUIVO_RESULTADOS, question_id, modelo)


def obter_variacoes(question_id, pergunta):
    """Gera as variações UMA vez por question_id e as reaproveita (compartilhadas)."""
    question_id = str(question_id)
    cache = {}
    if os.path.exists(ARQUIVO_VARIACOES):
        with open(ARQUIVO_VARIACOES, encoding="utf-8") as arquivo:
            cache = json.load(arquivo)

    existente = cache.get(question_id)
    if existente and existente["pergunta"] == pergunta:
        return existente["consultas"]

    consultas = gerar_variacoes_pergunta(pergunta)
    cache[question_id] = {"pergunta": pergunta, "consultas": consultas}
    temporario = ARQUIVO_VARIACOES + ".tmp"
    with open(temporario, "w", encoding="utf-8") as arquivo:
        json.dump(cache, arquivo, ensure_ascii=False, indent=2)
    os.replace(temporario, ARQUIVO_VARIACOES)   # gravação atômica
    return consultas


def registrar_recuperacao(question_id, pergunta, com_resposta=False):
    """Recupera os trechos (e, se pedido, gera a resposta) e grava os resultados.

    Cada etapa só roda se ainda não estiver gravada, então repetir a execução
    continua de onde parou. Devolve True se gravou algo novo.
    """
    precisa_trechos = not ja_registrado(question_id, NOME_MODELO)
    precisa_resposta = com_resposta and not _ja_gravado(ARQUIVO_RESPOSTAS, question_id, NOME_MODELO)
    if not precisa_trechos and not precisa_resposta:
        return False

    consultas = obter_variacoes(question_id, pergunta)
    contexto, resultados = buscar_contexto(pergunta, k=TOP_K, perguntas=consultas)

    if precisa_trechos:
        salvar_resultados(question_id, pergunta, NOME_MODELO, resultados)

    if precisa_resposta:
        # Sessão própria por pergunta: o histórico de uma não contamina a outra
        resposta = chain_with_history.invoke(
            {"context": contexto, "pergunta": pergunta},
            config={"configurable": {"session_id": f"exp-{NOME_MODELO}-{question_id}"}},
        )
        _gravar_jsonl(ARQUIVO_RESPOSTAS, {
            "question_id": question_id,
            "question": pergunta,
            "model": NOME_MODELO,
            "answer": resposta.content,
            "chunk_ids": [r["chunk_id"] for r in resultados],
        })
    return True


def _detectar_delimitador(cabecalho):
    for d in (";", ",", "\t", "|"):
        colunas = [c.strip().lower() for c in cabecalho.split(d)]
        if "question_id" in colunas and "pergunta" in colunas:
            return d
    return None


def ler_perguntas(caminho_csv):
    """Lê o CSV (colunas question_id e pergunta; separador detectado automaticamente)."""
    if not os.path.exists(caminho_csv):
        sys.exit(f"Arquivo não encontrado: {os.path.abspath(caminho_csv)}")

    with open(caminho_csv, encoding="utf-8-sig", newline="") as arquivo:
        linhas = [l.rstrip("\r\n") for l in arquivo if l.strip()]
    if not linhas:
        sys.exit(f"O arquivo está vazio: {os.path.abspath(caminho_csv)}")

    cabecalho, corpo = linhas[0], linhas[1:]
    delimitador = _detectar_delimitador(cabecalho)
    perguntas = []

    if delimitador:
        for row in csv.reader(corpo, delimiter=delimitador):
            texto = delimitador.join(row[1:]).strip() if len(row) >= 2 else ""
            if row and row[0].strip() and texto:
                perguntas.append((row[0].strip(), texto))
    elif re.sub(r"\s+", "", cabecalho).lower() == "question_idpergunta":
        padrao = re.compile(r"^\s*(Q?\d+)\s*[;,\t|]?\s*(\S.*)$", re.IGNORECASE)
        for linha in corpo:
            m = padrao.match(linha)
            if m:
                perguntas.append((m.group(1), m.group(2).strip()))

    if not perguntas:
        sys.exit(f"Nenhuma pergunta foi lida de {os.path.abspath(caminho_csv)}.\n"
                 f"Cabeçalho encontrado: {cabecalho!r}\n"
                 "O arquivo precisa ter as colunas question_id e pergunta.")

    ids = [qid for qid, _ in perguntas]
    repetidos = sorted({i for i in ids if ids.count(i) > 1})
    if repetidos:
        sys.exit(f"question_id repetido em {caminho_csv}: {repetidos}")
    return perguntas


def executar_experimento(caminho_csv, com_resposta=False):
    perguntas = ler_perguntas(caminho_csv)
    verificar_ambiente()
    print(f"{len(perguntas)} pergunta(s) lida(s) de {os.path.abspath(caminho_csv)}")
    print(f"Pipeline: {NOME_MODELO} | prefixo de consulta: {PREFIXO_CONSULTA!r}")
    print(f"Trechos em : {os.path.abspath(ARQUIVO_RESULTADOS)}")
    if com_resposta:
        print(f"Respostas em: {os.path.abspath(ARQUIVO_RESPOSTAS)}")
    print(f"Variações em: {os.path.abspath(ARQUIVO_VARIACOES)}\n")

    novos = pulados = erros = 0
    for question_id, pergunta in perguntas:
        try:
            gravou = registrar_recuperacao(question_id, pergunta, com_resposta)
        except Exception as erro:
            erros += 1
            print(f"{question_id} [{NOME_MODELO}] ERRO: {type(erro).__name__}: {erro}")
            continue
        if gravou:
            novos += 1
            print(f"{question_id} [{NOME_MODELO}] ok")
        else:
            pulados += 1
            print(f"{question_id} [{NOME_MODELO}] já registrado, pulando")

    print(f"\n{novos} novo(s), {pulados} já existente(s), {erros} com erro.")
    if erros:
        sys.exit(1)


# --- Resposta a uma pergunta (usada pelo modo --experimento) ---
def perguntar(pergunta, session_id="padrao", question_id=None):
    """Responde a pergunta. Com question_id, grava também os trechos recuperados
    (usa as variações compartilhadas). Sem question_id, nada é gravado (API em produção)."""
    perguntas = obter_variacoes(question_id, pergunta) if question_id else None
    contexto, resultados = buscar_contexto(pergunta, k=TOP_K, perguntas=perguntas)

    if question_id and not ja_registrado(question_id, NOME_MODELO):
        salvar_resultados(question_id, pergunta, NOME_MODELO, resultados)

    resposta = chain_with_history.invoke(
        {"context": contexto, "pergunta": pergunta},
        config={"configurable": {"session_id": session_id}},
    )
    return resposta.content


if __name__ == "__main__":
    # python <script>.py --experimento perguntas.csv             -> só recupera e grava os trechos
    # python <script>.py --experimento perguntas.csv --respostas -> também gera e grava as respostas
    if len(sys.argv) >= 3 and sys.argv[1] == "--experimento":
        executar_experimento(sys.argv[2], com_resposta="--respostas" in sys.argv[3:])
    else:
        print("Uso:\n  python %s --experimento perguntas.csv\n  python %s --experimento perguntas.csv --respostas" % (sys.argv[0], sys.argv[0]))
        sys.exit(2)
