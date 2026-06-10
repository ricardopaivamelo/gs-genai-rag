# Assistente RAG — Nova Economia Espacial

Entrega da disciplina **Inteligência Artificial Generativa** — GS 2026.1.
Integrantes: Ricardo de Paiva Melo (RM 565522), Pedro Leal Murad (RM 565460),
Jonas Alaf (RM 566479).

## Problema escolhido

Responder perguntas técnicas sobre a nova economia espacial (clima, satélites,
agricultura inteligente, monitoramento ambiental, desastres naturais e
exploração espacial) consultando documentos enviados pelo usuário, em vez de
depender apenas do conhecimento do modelo.

## Arquitetura da solução

Aplicação única em Streamlit com fluxo RAG:

```
upload (PDF/TXT) -> extração de texto (pypdf) -> chunking (900 chars,
overlap 150) -> embeddings (fastembed, BAAI/bge-small-en-v1.5, 384 dim)
-> vector store (Qdrant em memória, distância cosseno) -> recuperação
top-4 -> modelo generativo (OpenAI gpt-4o-mini) -> resposta com fontes
```

## Ferramentas utilizadas

| Componente | Ferramenta |
|---|---|
| Interface | Streamlit |
| Leitura de documentos | pypdf (PDF) e decodificação UTF-8 (TXT) |
| Embeddings | fastembed — modelo `BAAI/bge-small-en-v1.5` |
| Vector store | Qdrant (modo em memória) |
| Modelo generativo | OpenAI `gpt-4o-mini` |

## Fluxo RAG implementado

1. O usuário envia documentos na barra lateral; cada documento é dividido em
   trechos com sobreposição e indexado com seu embedding.
2. A pergunta do usuário é convertida em embedding e os 4 trechos mais
   similares (cosseno) são recuperados do Qdrant.
3. Os trechos recuperados entram no prompt do modelo generativo, que é
   instruído a responder somente com base neles e a declarar quando a
   informação não está no contexto.
4. A interface exibe a resposta e os trechos usados como contexto, com fonte
   e similaridade.

## Como rodar

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...   # ou cole a chave no campo da barra lateral
streamlit run app.py
```

## Limitações da solução

- O índice vetorial vive em memória: documentos precisam ser reenviados a
  cada sessão.
- O modelo de embeddings é otimizado para inglês; funciona para português,
  mas com qualidade de recuperação menor.
- Sem chave de API, a aplicação opera em modo de recuperação (exibe os
  trechos, sem geração).
- Não há avaliação quantitativa da qualidade das respostas.

## Melhorias futuras

- Persistência do índice (Qdrant em disco ou serviço gerenciado).
- Embeddings multilíngues e reranking dos trechos recuperados.
- Integração com o painel Space Connect Governance, que já expõe os pontos
  de acoplamento para a camada generativa.
