"""Central configuration for the Bayesian Tokenizer.
All parameters are defined here so code can import and control behavior from one place.
"""

# Bayesian / Dirichlet prior
ALPHA = 1.0

# Data
DATA_PATH = 'sorcerers_stone.txt'

# BPE initial vocabulary settings
TARGET_VOCAB_SIZE = 2500
CHUNK_SIZE = 4096
BPE_PROGRESS_INTERVAL = 50

# EM / whittling settings
MIN_VOCAB_SIZE = 1000
DISCARD_PCT = 0.05
MAX_EM_ITERS = 100
EM_PROGRESS = True

# Tokenization settings
SAMPLE_TOKENIZATION = True
TOKENIZATION_SEED = 42

# Output settings
VOCAB_OUTPUT_PATH = 'vocabulary.txt'
LOAD_VOCAB_IF_PRESENT = True
TOP_K_VOCAB = None
