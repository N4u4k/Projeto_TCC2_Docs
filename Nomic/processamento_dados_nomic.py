import json
from pathlib import Path

import ollama
from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter

# ----------------------------------------------------------------------
# Indexação para o modelo de embeddings nomic-embed-text
# Cada modelo usa seu próprio tokenizador, saída (.jsonl) e manifesto.
# ----------------------------------------------------------------------
PASTA_DOCUMENTOS = Path("../Documentos")
ARQUIVO_SAIDA = Path("faculdade_processado_nomic.jsonl")
ARQUIVO_MANIFESTO = Path("manifesto_nomic.json")
EMBED_MODEL = "nomic-embed-text"
TOKENIZADOR = "nomic-ai/nomic-embed-text-v1.5"
MAX_TOKENS = 512
TAMANHO_LOTE = 32  # textos por chamada ao ollama.embed
PREFIXO_DOCUMENTO = "search_document: "  # exigido pelo nomic nos documentos (consultas usam "search_query: ")
EXTENSOES = {".pdf", ".md"}

manifesto = (
    json.loads(ARQUIVO_MANIFESTO.read_text(encoding="utf-8"))
    if ARQUIVO_MANIFESTO.exists()
    else {}
)

converter = DocumentConverter()
chunker = HybridChunker(tokenizer=TOKENIZADOR, max_tokens=MAX_TOKENS)

# glob("*.pdf" or "*.md") avaliava só "*.pdf"; aqui os dois tipos são lidos
arquivos = sorted(p for p in PASTA_DOCUMENTOS.iterdir() if p.suffix.lower() in EXTENSOES)
novos_arquivos = []
for caminho in arquivos:
    assinatura = str(caminho.stat().st_mtime)
    if manifesto.get(caminho.name) != assinatura:
        novos_arquivos.append((caminho, assinatura))

if not novos_arquivos:
    print("Nenhum documento novo ou modificado para processar.")
    raise SystemExit

# Documentos reprocessados têm os registros antigos removidos (evita duplicatas)
if ARQUIVO_SAIDA.exists():
    reprocessar = {c.name for c, _ in novos_arquivos}
    mantidos = []
    with open(ARQUIVO_SAIDA, encoding="utf-8") as f:
        for linha in f:
            if linha.strip() and json.loads(linha)["documento_origem"] not in reprocessar:
                mantidos.append(linha if linha.endswith("\n") else linha + "\n")
    ARQUIVO_SAIDA.write_text("".join(mantidos), encoding="utf-8")


def gerar_vetores(textos):
    vetores = []
    for i in range(0, len(textos), TAMANHO_LOTE):
        lote = [PREFIXO_DOCUMENTO + t for t in textos[i:i + TAMANHO_LOTE]]
        vetores.extend(ollama.embed(model=EMBED_MODEL, input=lote)["embeddings"])
    return vetores


with open(ARQUIVO_SAIDA, "a", encoding="utf-8") as f:
    for caminho, assinatura in novos_arquivos:
        print(f"Processando: {caminho.name}")
        doc = converter.convert(str(caminho)).document
        chunks = list(chunker.chunk(doc))
        if not chunks:
            print("  (nenhum chunk gerado, pulando)")
            continue

        # O texto gravado e usado no prompt é o contextualizado, sem prefixo;
        # o prefixo (quando existe) entra apenas no cálculo do embedding.
        textos = [chunker.contextualize(c) for c in chunks]
        vetores = gerar_vetores(textos)

        for i, chunk in enumerate(chunks):
            paginas = {
                prov.page_no
                for item in chunk.meta.doc_items
                for prov in item.prov
                if hasattr(prov, "page_no")
            }
            registro = {
                "chunk_id": f"{caminho.stem}_{i}",
                "documento_origem": caminho.name,
                "texto": textos[i],
                "vetor": vetores[i],
                "headings": chunk.meta.headings or [],
                "paginas": sorted(paginas),
            }
            f.write(json.dumps(registro, ensure_ascii=False) + "\n")

        print(f"  {len(chunks)} chunks gerados.")
        manifesto[caminho.name] = assinatura
        # manifesto salvo a cada documento: uma falha não perde o progresso
        ARQUIVO_MANIFESTO.write_text(json.dumps(manifesto, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"\n{len(novos_arquivos)} documento(s) processado(s).")
