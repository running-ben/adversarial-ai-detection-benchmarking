from transformers import AutoTokenizer


def assert_tokenizer_consistency(model_id_1, model_id_2):
    tok1 = AutoTokenizer.from_pretrained(model_id_1, trust_remote_code=True)
    tok2 = AutoTokenizer.from_pretrained(model_id_2, trust_remote_code=True)
    vocab1 = getattr(tok1, 'vocab', tok1.get_vocab())
    vocab2 = getattr(tok2, 'vocab', tok2.get_vocab())
    identical_tokenizers = vocab1 == vocab2
    if not identical_tokenizers:
        raise ValueError(f"Tokenizers are not identical for {model_id_1} and {model_id_2}.")
