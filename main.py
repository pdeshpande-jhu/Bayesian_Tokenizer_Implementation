import os
import config
from bayesian_tokenizer import BayesianTokenizer


def read_corpus(path: str) -> bytes:
    with open(path, 'rb') as f:
        return f.read()


def main():
    base_dir = os.path.dirname(__file__)
    corpus_path = os.path.join(base_dir, config.DATA_PATH)
    vocab_out = os.path.join(base_dir, config.VOCAB_OUTPUT_PATH)

    t = BayesianTokenizer(alpha=config.ALPHA)
    if config.LOAD_VOCAB_IF_PRESENT and os.path.exists(vocab_out):
        print(f"Loading vocabulary from {vocab_out}")
        t.load_vocabulary(vocab_out)
        print(f"Loaded vocabulary size: {len(t.token_bytes)}")
    else:
        if not os.path.exists(corpus_path):
            print(f"Corpus file not found: {corpus_path}")
            return
        corpus_bytes = read_corpus(corpus_path)

        print("Building tokenizer and initial BPE vocabulary (this may take a little while)...")
        t.build_initial_vocab_bpe(corpus_bytes, config.TARGET_VOCAB_SIZE, config.CHUNK_SIZE, config.BPE_PROGRESS_INTERVAL)
        print(f"Initial vocabulary size: {len(t.token_bytes)}")

        print("Running EM whittling (pruning) loop...")
        t.em_whittle(corpus_bytes, config.MIN_VOCAB_SIZE, config.DISCARD_PCT, config.MAX_EM_ITERS)
        print(f"Final vocabulary size: {len(t.token_bytes)}")

        t.save_vocabulary(vocab_out, config.TOP_K_VOCAB)
        print(f"Saved vocabulary to {vocab_out}")

    print("Top 20 tokens:")
    for i in sorted(range(len(t.token_bytes)), key=lambda k: t.theta[k], reverse=True)[:20]:
        try:
            s = t.token_bytes[i].decode('utf-8')
        except Exception:
            s = t.token_bytes[i].decode('latin-1')
        print(f"{s!r}\t{t.theta[i]:.6f}")

    examples = [
        "Harry Potter and the Sorcerer's Stone",
        "Do you think this mirror shows the future?",
        "I think I can tell who the wrong sort are for myself, thanks",
    ]
    for ex in examples:
        toks = t.tokenize(ex, sample=config.SAMPLE_TOKENIZATION, seed=config.TOKENIZATION_SEED)
        print(f"\nInput: {ex}")
        print("Tokenization:")
        print(t.format_token_list(toks))


if __name__ == '__main__':
    main()
