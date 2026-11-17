"""ပရောဂျက်တစ်ခုလုံး သုံးသော မူရင်းတန်ဖိုးများ (JS `config.js` နှင့် ဆင်တူ)။"""

from pathlib import Path

# __file__ = ဤဖိုင်၏ လမ်းကြောင်း
# parents[1] = src/ မှ တစ်ဆင့်အပေါ်တက် → project root
ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"  # classification.csv ထားသော ဖိုလ်ဒါ
OUTPUT_DIR = ROOT / "output"  # ပုံများ + result.json ထားသော ဖိုလ်ဒါ

# --- Synthetic classification ဒေတာ မူရင်းများ (dataset.py သုံး) ---
N_SAMPLES = 300  # စုစုပေါင်း နမူနာအရေအတွက်
N_FEATURES = 2  # 2D → decision boundary ဆွဲရလွယ်
N_CLASSES = 3  # အတန်းအရေအတွက် (0, 1, 2)
CLUSTER_STD = 1.1  # Gaussian blob အကျယ် (ကြီးလေ → အတန်းများ ပိုရော)
FEATURE_SCALE = 4.0  # class center များ၏ အကွာအဝေး စကေး
SEED = 42  # ကျပန်းထုတ်ခြင်း ထပ်တူရအောင်
TEST_RATIO = 0.25  # hold-out test အချိုး

# --- Decision tree မူရင်းများ (decision_tree.py / main.py သုံး) ---
MAX_DEPTH = 5  # သစ်ပင် အနက်အများဆုံး (ကြီးလေ → overfitting လွယ်)
MIN_SAMPLES_SPLIT = 4  # ဤအောက် နမူနာရှိ node ကို မခွဲ
MIN_SAMPLES_LEAF = 2  # leaf တစ်ခုတွင် အနည်းဆုံး နမူနာ
CRITERION = "gini"  # "gini" | "entropy"
