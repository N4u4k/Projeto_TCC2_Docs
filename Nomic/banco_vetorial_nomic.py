import json
import jsonlines
from pymilvus import MilvusClient

# --- 1) Carregar os dados já processados (com vetores prontos) ---
registros = []
with jsonlines.open("faculdade_processado_nomic.jsonl") as reader:
    for item in reader:
        registros.append(item)

if not registros:
    raise ValueError("Nenhum registro encontrado em faculdade_processado.jsonl")

dimensao = len(registros[0]["vetor"])

# --- 2) Criar/recriar a collection ---
client = MilvusClient("faculdade_nomic.db")
if client.has_collection("documentos_faculdade"):
    client.drop_collection("documentos_faculdade")

client.create_collection(collection_name="documentos_faculdade", dimension=dimensao, metric_type="COSINE")

# --- 3) Inserir no Milvus ---
dados_para_inserir = [
    {
        "id": i,
        "vector": r["vetor"],
        "texto": r["texto"],
        "headings": " > ".join(r["headings"]),
        "paginas": json.dumps(r["paginas"]),
        "chunk_id": r["chunk_id"],
        "documento_origem": r["documento_origem"],
    }
    for i, r in enumerate(registros)
]

client.insert("documentos_faculdade", dados_para_inserir)

documentos_unicos = len(set(r["documento_origem"] for r in registros))
print(f"{len(dados_para_inserir)} chunks de {documentos_unicos} documento(s) indexados no Milvus.")