import collections
import math
import random
from typing import Dict, Tuple, List, Optional

class TrieNode:
    def __init__(self):
        self.children: Dict[int, 'TrieNode'] = {}
        self.token_id: Optional[int] = None

class BayesianTokenizer:
    def __init__(self, alpha: float):
        self.alpha = alpha
        self.token_bytes: List[bytes] = []
        self.theta: List[float] = []
        self.token_to_id: Dict[bytes, int] = {}
        self.trie_root = TrieNode()

    def add_token(self, token: bytes, prob: float) -> int:
        if token in self.token_to_id:
            return self.token_to_id[token]
        tid = len(self.token_bytes)
        self.token_bytes.append(token)
        self.theta.append(prob)
        self.token_to_id[token] = tid

        node = self.trie_root
        for b in token:
            if b not in node.children:
                node.children[b] = TrieNode()
            node = node.children[b]
        node.token_id = tid
        return tid

    def build_trie(self):
        self.trie_root = TrieNode()
        for tid, token in enumerate(self.token_bytes):
            node = self.trie_root
            for b in token:
                if b not in node.children:
                    node.children[b] = TrieNode()
                node = node.children[b]
            node.token_id = tid


    def build_initial_vocab_bpe(self, corpus_bytes: bytes, target_vocab_size: int, chunk_size: int, progress_interval: int):
        word_seqs: List[List[int]] = []
        if len(corpus_bytes) == 0:
            return
        for i in range(0, len(corpus_bytes), chunk_size):
            chunk = corpus_bytes[i:i + chunk_size]
            if len(chunk) > 0:
                word_seqs.append(list(chunk))

        freq_bytes = collections.Counter(corpus_bytes)
        for b in range(256):
            if freq_bytes.get(b, 0) > 0:
                self.add_token(bytes([b]), prob=0.0)

        byte_to_tid = {bytes([b]): self.token_to_id[bytes([b])] for b in range(256) if bytes([b]) in self.token_to_id}
        seqs = [[byte_to_tid[bytes([b])] for b in s] for s in word_seqs]

        merges_done = 0
        while len(self.token_bytes) < target_vocab_size:
            pair_counts = collections.Counter()
            for seq in seqs:
                for i in range(len(seq) - 1):
                    pair = (seq[i], seq[i + 1])
                    pair_counts[pair] += 1
            if not pair_counts:
                break
            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count <= 1:
                break
            a, b = best_pair
            token_a = self.token_bytes[a]
            token_b = self.token_bytes[b]
            new_token = token_a + token_b

            new_id = self.add_token(new_token, prob=0.0)
            merges_done += 1

            new_seqs = []
            for seq in seqs:
                i = 0
                new_seq = []
                while i < len(seq):
                    if i < len(seq) - 1 and seq[i] == a and seq[i + 1] == b:
                        new_seq.append(new_id)
                        i += 2
                    else:
                        new_seq.append(seq[i])
                        i += 1
                new_seqs.append(new_seq)
            seqs = new_seqs


            if merges_done % progress_interval == 0 or len(self.token_bytes) >= target_vocab_size:
                print(f"BPE merges: {merges_done} | vocab size: {len(self.token_bytes)} / {target_vocab_size}", end='\r', flush=True)


        print()


        total = len(self.token_bytes)
        self.theta = [1.0 / total for _ in self.token_bytes]
        self.build_trie()


    def _forward_backward(self, corpus: bytes):
        def _logsumexp(a: float, b: float) -> float:
            if a == float('-inf'):
                return b
            if b == float('-inf'):
                return a
            if a > b:
                return a + math.log1p(math.exp(b - a))
            else:
                return b + math.log1p(math.exp(a - b))

        L = len(corpus)
        F_log = [float('-inf')] * (L + 1)
        B_log = [float('-inf')] * (L + 1)
        F_log[0] = 0.0 

        for i in range(0, L):
            if F_log[i] == float('-inf'):
                continue
            node = self.trie_root
            j = i
            while j < L and corpus[j] in node.children:
                node = node.children[corpus[j]]
                j += 1
                if node.token_id is not None:
                    tid = node.token_id
                    theta_t = self.theta[tid]
                    if theta_t <= 0.0:
                        continue
                    val = F_log[i] + math.log(theta_t)
                    F_log[j] = _logsumexp(F_log[j], val)

        B_log[L] = 0.0
        for i in range(L - 1, -1, -1):
            node = self.trie_root
            j = i
            total_log = float('-inf')
            while j < L and corpus[j] in node.children:
                node = node.children[corpus[j]]
                j += 1
                if node.token_id is not None:
                    tid = node.token_id
                    theta_t = self.theta[tid]
                    if theta_t <= 0.0:
                        continue
                    total_log = _logsumexp(total_log, math.log(theta_t) + B_log[j])
            B_log[i] = total_log

        return F_log, B_log

    def _expected_counts(self, corpus: bytes, F: List[float], B: List[float]) -> List[float]:
        L = len(corpus)
        hat_n = [0.0] * len(self.token_bytes)
        if not F or not B:
            return hat_n
        total_log = B[0]
        if total_log == float('-inf'):
            return hat_n
        for i in range(0, L):
            node = self.trie_root
            j = i
            while j < L and corpus[j] in node.children:
                node = node.children[corpus[j]]
                j += 1
                if node.token_id is not None:
                    tid = node.token_id
                    theta_t = self.theta[tid]
                    if theta_t <= 0.0:
                        continue
                    log_contrib = F[i] + math.log(theta_t) + B[j] - total_log
                    contrib = math.exp(log_contrib) if log_contrib > -745 else 0.0
                    hat_n[tid] += contrib
        return hat_n

    def em_whittle(self, corpus_bytes: bytes, min_vocab_size: int, discard_pct: float, max_iters: int):
        alpha = self.alpha
        for it in range(max_iters):
            print(f"EM iter {it+1}, vocab size {len(self.token_bytes)}", end='\r', flush=True)
            F, B = self._forward_backward(corpus_bytes)
            Z = B[0]
            print(f"EM debug: iteration={it+1} Z={Z:.6e} sumF_end={F[-1]:.6e}")
            hat_n = self._expected_counts(corpus_bytes, F, B)
            total_hat = sum(hat_n) if hat_n else 0.0
            if total_hat > 0:
                top_idx = sorted(range(len(hat_n)), key=lambda i: hat_n[i], reverse=True)[:5]
                top_vals = [(i, hat_n[i]) for i in top_idx]
            else:
                top_vals = []
            print(f"EM debug: sum_hat_n={total_hat:.6e} top_hat_n={top_vals}")
            thetas = []
            for tid, n in enumerate(hat_n):
                thetas.append(max(0.0, n + alpha - 1.0))
            s = sum(thetas)
            if s <= 0:
                s = len(thetas)
                thetas = [1.0 / s for _ in thetas]
            else:
                thetas = [t / s for t in thetas]
            self.theta = thetas

            V = len(self.token_bytes)
            if V <= min_vocab_size:
                print("Reached minimum vocabulary size")
                break
            ids_sorted = sorted(range(V), key=lambda i: self.theta[i])
            discard_count = max(1, int(math.floor(discard_pct * V)))
            discard_ids = set(ids_sorted[:discard_count])
            keep_ids = [i for i in ids_sorted[discard_count:]]

            top_discard_theta = max(self.theta[i] for i in discard_ids) if discard_ids else 0.0
            bottom_kept_theta = min(self.theta[i] for i in keep_ids) if keep_ids else 0.0
            if top_discard_theta >= 0.5 * bottom_kept_theta:
                print("Stopping: top discard theta within 50% of bottom kept token")
                break

            new_token_bytes = []
            new_theta = []
            id_map = {}
            for new_id, old_id in enumerate(keep_ids):
                id_map[old_id] = new_id
                new_token_bytes.append(self.token_bytes[old_id])
                new_theta.append(self.theta[old_id])
            self.token_bytes = new_token_bytes
            self.theta = new_theta
            self.token_to_id = {t: i for i, t in enumerate(self.token_bytes)}
            self.build_trie()

            if len(self.token_bytes) <= min_vocab_size:
                print("Reached minimum vocabulary size after pruning")
                break

        print()

        s = sum(self.theta)
        if s > 0:
            self.theta = [t / s for t in self.theta]

    def save_vocabulary(self, path: str, top_k: Optional[int]):
        items = list(range(len(self.token_bytes)))
        items.sort(key=lambda i: self.theta[i], reverse=True)
        if top_k is not None:
            items = items[:top_k]
        with open(path, 'w', encoding='utf-8') as f:
            for i in items:
                token_bytes = self.token_bytes[i]
                try:
                    token_str = token_bytes.decode('utf-8')
                except Exception:
                    token_str = token_bytes.decode('latin-1')
                f.write(f"{token_str}\t{self.theta[i]:.12f}\n")

    def load_vocabulary(self, path: str):
        token_bytes: List[bytes] = []
        freqs: List[float] = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                stripped = line.rstrip('\n')
                if not stripped:
                    continue
                parts = stripped.split('\t')
                if len(parts) < 2:
                    continue
                token_field = parts[0]
                freq_field = parts[1]
                try:
                    freq_val = float(freq_field.strip())
                except Exception:
                    continue
                try:
                    token_b = token_field.encode('utf-8')
                except Exception:
                    token_b = token_field.encode('latin-1', errors='ignore')
                token_bytes.append(token_b)
                freqs.append(freq_val)

        total = sum(freqs)
        if total > 0:
            thetas = [f / total for f in freqs]
        else:
            thetas = [1.0 / len(freqs) for _ in freqs] if freqs else []

        self.token_bytes = token_bytes
        self.theta = thetas
        self.token_to_id = {t: i for i, t in enumerate(self.token_bytes)}
        self.build_trie()

    def tokenize(self, text: str, sample: bool, seed: Optional[int]) -> List[List[str]]:
        if seed is not None:
            random.seed(seed)
        corpus = text.encode('utf-8')
        L = len(corpus)

        _, B = self._forward_backward(corpus)
        i = 0
        output_tokens: List[List[str]] = []
        while i < L:

            node = self.trie_root
            j = i
            candidates: List[Tuple[int, int, float]] = []
            while j < L and corpus[j] in node.children:
                node = node.children[corpus[j]]
                j += 1
                if node.token_id is not None:
                    tid = node.token_id
                    score = self.theta[tid] * (B[j] if j <= L else 1.0)
                    candidates.append((tid, j, score))
            if not candidates:
                single = bytes([corpus[i:i+1][0]])
                tid = self.token_to_id.get(single)
                if tid is None:
                    tid = self.add_token(single, prob=1e-12)
                    self.build_trie()
                token_bytes = self.token_bytes[tid]
                try:
                    token_str = token_bytes.decode('utf-8')
                except Exception:
                    token_str = token_bytes.decode('latin-1')
                output_tokens.append(list(token_str))
                i += 1
                continue

            if sample:
                weights = [c[2] for c in candidates]
                total = sum(weights)
                if total <= 0:
                    probs = [1.0 / len(weights) for _ in weights]
                else:
                    probs = [w / total for w in weights]
                r = random.random()
                cum = 0.0
                chosen_idx = 0
                for idx, p in enumerate(probs):
                    cum += p
                    if r <= cum:
                        chosen_idx = idx
                        break
            else:
                chosen_idx = max(range(len(candidates)), key=lambda k: candidates[k][2])

            tid, end_j, _ = candidates[chosen_idx]
            token_bytes = self.token_bytes[tid]
            try:
                token_str = token_bytes.decode('utf-8')
            except Exception:
                token_str = token_bytes.decode('latin-1')
            output_tokens.append(list(token_str))
            i = end_j

        return output_tokens

    def format_token_list(self, tokens: List[List[str]]) -> str:
        token_strs = ["".join(tok) for tok in tokens]
        return "(" + ", ".join(token_strs) + ")"

if __name__ == "__main__":
    print("bayesian_tokenizer.py loaded. Use the class in your scripts.")
