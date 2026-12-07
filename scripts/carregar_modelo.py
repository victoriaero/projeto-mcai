"""Carrega tokenizador e modelo para as análises de estados internos.

pesos = diretório HF (bf16), ou "gguf:<arquivo.gguf>:<diretório do tokenizador HF>" para os pesos Q4_K_M do
próprio Ollama (modelos/gguf/ aponta para os blobs; os pesos ficam quantizados na GPU, mesmos pesos que geraram
as respostas do piloto). O tokenizador vem do diretório HF do modelo-base (Gemma 3 e MedGemma usam o mesmo).
"""
import os


def carregar(pesos):
    """Load model weights or cached experimental tensors for the requested analysis."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if pesos.startswith("gguf:"):
        _, arq, tok_dir = pesos.split(":", 2)
        import gguf
        from transformers import AutoConfig
        tok = AutoTokenizer.from_pretrained(tok_dir)
        d, f = os.path.dirname(arq), os.path.basename(arq)
        cfg = AutoConfig.from_pretrained(d, gguf_file=f)
        # o GGUF do Ollama para o Gemma 3 traz a matriz de embeddings com os tokens de imagem (262208) e um
        # vocabulário de tokenizador menor (262145); usa-se o tamanho da matriz para não reinicializá-la
        emb = next(t for t in gguf.GGUFReader(arq).tensors if t.name == "token_embd.weight")
        cfg.vocab_size = int(max(emb.shape))
        mod = AutoModelForCausalLM.from_pretrained(d, gguf_file=f, config=cfg, dtype=torch.bfloat16,
                                                   device_map="auto").eval()
        return tok, mod
    tok = AutoTokenizer.from_pretrained(pesos)
    try:
        mod = AutoModelForCausalLM.from_pretrained(pesos, dtype=torch.bfloat16, device_map="auto").eval()
    except (ValueError, KeyError):  # Gemma 3 e Qwen3.6 são multimodais; usa-se só o texto
        from transformers import AutoModelForImageTextToText
        mod = AutoModelForImageTextToText.from_pretrained(pesos, dtype=torch.bfloat16, device_map="auto").eval()
    return tok, mod
