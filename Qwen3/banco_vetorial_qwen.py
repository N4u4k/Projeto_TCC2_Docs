import json
import jsonlines
from pymilvus import MilvusClient

registros = []
with jsonlines.open("faculdade_processado_qwen.jsonl") as reader:
    for item in reader:
        registros.append(item)

if not registros:
    raise ValueError("Nenhum registro encontrado em faculdade_processado.jsonl")

dimensao = len(registros[0]["vetor"])  # 1024 com o qwen3-embedding:0.6b

client = MilvusClient("faculdade_qwen3.db")

if not client.has_collection("documentos_faculdade"):
    client.create_collection(collection_name="documentos_faculdade", dimension=dimensao, metric_type="COSINE")

client.load_collection("documentos_faculdade")

documentos_a_inserir = set(r["documento_origem"] for r in registros)
for nome_doc in documentos_a_inserir:
    client.delete("documentos_faculdade", filter=f'documento_origem == "{nome_doc}"')

dados_para_inserir = [
    {
        "id": hash(r["chunk_id"]) & 0x7FFFFFFFFFFFFFFF,
        "vector": r["vetor"],
        "texto": r["texto"],
        "headings": " > ".join(r["headings"]),
        "paginas": json.dumps(r["paginas"]),
        "chunk_id": r["chunk_id"],
        "documento_origem": r["documento_origem"],
    }
    for r in registros
]

client.insert("documentos_faculdade", dados_para_inserir)
print(f"{len(dados_para_inserir)} chunks indexados (incremental), dimensão {dimensao}.")