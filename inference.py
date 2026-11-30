import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error

from model import Cfg, STPFformer

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# =========== 数据配置 ===========
FEATURE_COLS = ['mda_content', 'amylose_content', 'fatty_acid_value']
GROUP_COLS = ['storage_method', 'temperature', 'moisture_content']
BS = 32
SEEDS = [3, 17, 53, 83, 90]

# =========== 读取数据（唯一的数据文件） ===========
df = pd.read_csv('millet.csv')

df['gid'] = df[GROUP_COLS].astype(str).agg('_'.join, axis=1)
method_map = {'conventional': 0, 'nitrogen': 1, 'vacuum': 2}
df['sm_id'] = df['storage_method'].map(method_map)
df['temp_norm'] = df['temperature'] / 30.0
df['moist_norm'] = df['moisture_content'] / 15.0

# =========== 划分（与训练一致：按条件 60/20/20） ===========
g = df['gid'].unique()
np.random.seed(42)
np.random.shuffle(g)
n = len(g)
nt = int(n * 0.6)
nv = int(n * 0.2)
tg = set(g[:nt])
vg = set(g[nt:nt + nv])
eg = set(g[nt + nv:])
dt_mask = df['gid'].isin(tg).values
dv_mask = df['gid'].isin(vg).values
de_mask = df['gid'].isin(eg).values

cond_full = df[['sm_id', 'temp_norm', 'moist_norm']].values.astype(np.float32)
Cte = cond_full[de_mask]


def seq(fn, fc, conds):
    X, y, C = [], [], []
    L, P = Cfg.SEQ_LEN, Cfg.PRED_LEN
    for i in range(len(fn) - L - P + 1):
        X.append(fn[i:i + L])
        y.append(fc[i + L:i + L + P])
        C.append(conds[i])
    return np.array(X), np.array(y), np.array(C)


data_all = df[FEATURE_COLS].values.astype(np.float32)
# 输入序列和目标序列都取自 millet.csv 的同一组指标列
Xte, yte, Cte = seq(data_all[de_mask], data_all[de_mask], Cte)
print(f"Test set: {Xte.shape[0]} sequences")

# =========== 对每个种子加载权重并推理 ===========
def run_seed(seed):
    model = STPFformer(Cfg).to(device)
    state = torch.load(f'stpf_weights_seed{seed}.pth', map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for i in range(0, len(Xte), BS):
            x = torch.FloatTensor(Xte[i:i + BS]).to(device)
            c = torch.FloatTensor(Cte[i:i + BS]).to(device)
            p = model(x, c)
            preds.append(p.cpu().numpy())
            trues.append(yte[i:i + BS])
    pr = np.concatenate(preds)
    tr = np.concatenate(trues)
    mse = mean_squared_error(tr.flatten(), pr.flatten())
    mae = mean_absolute_error(tr.flatten(), pr.flatten())
    rmse = np.sqrt(mse)
    print(f"  seed {seed}: MSE={mse:.6f}  MAE={mae:.6f}  RMSE={rmse:.6f}")
    return mse, mae, rmse


print("\n" + "=" * 60)
print("Inference over 5 seeds")
print("=" * 60)
results = [run_seed(s) for s in SEEDS]
mse_list = [r[0] for r in results]
mae_list = [r[1] for r in results]
rmse_list = [r[2] for r in results]

print("\n" + "=" * 60)
print("Summary (mean±std over 5 seeds)")
print("=" * 60)
print(f"MSE  = {np.mean(mse_list):.6f} ± {np.std(mse_list):.6f}")
print(f"MAE  = {np.mean(mae_list):.6f} ± {np.std(mae_list):.6f}")
print(f"RMSE = {np.mean(rmse_list):.6f} ± {np.std(rmse_list):.6f}")
