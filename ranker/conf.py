"""Гиперпараметры моделей и имена файлов кэша."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "artifacts" / "cache"
ARTIFACT_DIR = ROOT / "artifacts"

SPLITS = ("train", "test")

RAW = "{split}.parquet"
KEYS = "{split}_pairs.parquet"
IMPRESSIONS = "{split}_imp.parquet"
LEXICAL = "{split}_lex.parquet"
COHORT = "{split}_ctx.parquet"
SESSION = "{split}_sess.parquet"
CATALOG = "{split}_cat.parquet"
DRIFT = "{split}_drift.parquet"

BOOSTER = dict(
    learning_rate=0.05,
    num_leaves=31,
    min_data_in_leaf=220,
    lambda_l2=5,
    feature_fraction=0.85,
    bagging_fraction=0.9,
    bagging_freq=1,
    verbosity=-1,
    num_threads=5,
    seed=7,
)
LAMBDA_ROUNDS = 200
REG_ROUNDS = 170
REG_SEED = 11

MLP_SEED = 17
MLP_EPOCHS = 8
MLP_THREADS = 4
MLP_LR = 0.003
MLP_BATCH_GROUPS = 192
MLP_HIDDEN = 80
MLP_MID = 40
MLP_DROP_1 = 0.25
MLP_DROP_2 = 0.1
MLP_CLIP = 8
MLP_EVAL_CHUNK = 8192
MLP_TAIL_AVERAGE = 3
MLP_FILL = -1.0
MLP_CLIP_X = 6

GRP = "grp"
LIST_N = "list_n"
QUERY_N = "query_n"
LOG_PRICE = "log_price"
LOG_AGE = "log_age"
CAT_PRICE_ABS = "cat_price_abs"
TITLE_CHARS = "title_chars"
ITEM_PAST_CTR = "item_past_ctr"
ITEM_PAST_N = "item_past_n"
ITEM_SAME_DAY_N = "item_same_day_n"
TITLE_PAST_CTR = "title_past_ctr"
TITLE_PAST_N = "title_past_n"
TITLE_SAME_DAY_N = "title_same_day_n"

STAT_RNK = "_rnk"
STAT_DEV = "_dev"
STAT_SD = "_sd"
STAT_Z = "_z"
DELTA_SFX = "_delta"
QRANK_SFX = "_qrank"

SKIP_FOR_TREES = {GRP, "target", "day", QUERY_N}

CAUSAL_CORE = [
    ITEM_PAST_CTR,
    ITEM_PAST_N,
    ITEM_SAME_DAY_N,
    TITLE_PAST_CTR,
    TITLE_PAST_N,
    TITLE_SAME_DAY_N,
]
CAUSAL_COUNT_FIELDS = [ITEM_PAST_N, TITLE_PAST_N]
CAUSAL_FIELDS = CAUSAL_CORE + [
    ITEM_PAST_N + STAT_RNK,
    ITEM_PAST_N + STAT_DEV,
    ITEM_PAST_N + STAT_SD,
    ITEM_PAST_N + STAT_Z,
    TITLE_PAST_N + STAT_RNK,
    TITLE_PAST_N + STAT_DEV,
    TITLE_PAST_N + STAT_SD,
    TITLE_PAST_N + STAT_Z,
]

LEXICAL_SCHEMA = [
    "q_n",
    "t_n",
    "stem_jac",
    "stem_hit",
    "tok_jac",
    "num_hit",
    "num_miss",
    "same",
    "pref",
    "contains",
    "set_ratio",
    "wratio",
    "lcp",
    "first_pos",
    "char3_jac",
]
WITHIN_QUERY_DIFF = [
    "stem_jac",
    "stem_hit",
    "set_ratio",
    "wratio",
    "char3_jac",
    "first_pos",
]
COHORT_SCHEMA = [
    "bm25",
    "idf_peak",
    "title_df",
    "rare_hit",
    "bag_cos",
    "pctr_sim",
    "n_price_near",
    "n_age_near",
    "n_pctr_near",
    "sim_pctr",
    "age_nn",
    "vs_top3_price",
]

RANK_FIELDS = [
    "pctr",
    LOG_PRICE,
    LOG_AGE,
    CAT_PRICE_ABS,
    TITLE_CHARS,
    "user_logcat_views_7d",
    "user_item_views_7d",
    ITEM_PAST_N,
    TITLE_PAST_N,
]
