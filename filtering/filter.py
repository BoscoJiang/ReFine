import numpy as np
import pandas as pd
import torch
from xgboost import XGBClassifier
from sklearn.datasets import make_classification
from collections import Counter
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
from sklearn.metrics import accuracy_score, f1_score
import os, sys
# 把上上层目录（OverSampling/）加到 sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# from .entropy_utils import get_optimal_r
# ===================== Curator 类定义 =====================


class Curator:
    def __init__(self, X, y, sparse_labels: bool = False, catboost: bool = False):
        """
        X: 待评估数据（样本数 x 特征数）
        y: 样本真实标签（要求为数字标签，例如0/1）
        """
        self.X = X
        self.y = np.asarray(y)
        self._sparse_labels = sparse_labels
        self._gold_labels_probabilities = None  # 记录每个样本真实标签的预测概率（每次迭代）
        self._true_probabilities = None         # 每次迭代模型预测的最大概率
        self.catboost = catboost

    def on_epoch_end(self, clf, device="cpu", iteration=1, **kwargs):
        """
        在每次迭代（或模型中每棵树）结束时，利用当前模型对所有样本做预测，
        并记录每个样本真实标签对应的预测概率和预测最高概率。
        """
        x = self.X
        y = torch.tensor(self.y, device=device)
        probabilities = torch.tensor(clf.predict_proba(x), device=device)
        # 提取真实标签对应的预测概率
        gold_label_probabilities = probabilities[torch.arange(probabilities.shape[0]), y.to(torch.int64)]
        # 获取每个样本预测的最大概率
        true_probabilities = torch.max(probabilities, dim=1)[0]

        # 转换为 numpy 数组，并扩展最后一维便于后续堆叠
        gold_label_probabilities = np.expand_dims(gold_label_probabilities.cpu().numpy(), axis=-1)
        true_probabilities = np.expand_dims(true_probabilities.cpu().numpy(), axis=-1)

        if self._gold_labels_probabilities is None:
            self._gold_labels_probabilities = gold_label_probabilities
        else:
            self._gold_labels_probabilities = np.hstack([self._gold_labels_probabilities, gold_label_probabilities])

        if self._true_probabilities is None:
            self._true_probabilities = true_probabilities
        else:
            self._true_probabilities = np.hstack([self._true_probabilities, true_probabilities])

    @property
    def gold_labels_probabilities(self):
        """返回形状为 (n_samples, n_iterations) 的真实标签预测概率矩阵"""
        return self._gold_labels_probabilities

    @property
    def true_probabilities(self):
        """返回形状为 (n_samples, n_iterations) 的预测最大概率矩阵"""
        return self._true_probabilities

    @property
    def confidence(self):
        """计算每个样本的平均预测概率（置信度）"""
        return np.mean(self._gold_labels_probabilities, axis=-1)

    @property
    def variability(self):
        """计算每个样本预测概率的标准差（波动）"""
        return np.std(self._gold_labels_probabilities, axis=-1)

    @property
    def correctness(self):
        """计算每个样本在多次迭代中预测正确（预测概率 > 0.5）的比例"""
        return np.mean(self._gold_labels_probabilities > 0.5, axis=-1)
        # return np.mean(self._gold_labels_probabilities == self._true_probabilities, axis=-1)

    @property
    def aleatoric(self):
        """计算每个样本的 aleatoric 不确定性（不可降低的噪声）"""
        preds = self._gold_labels_probabilities
        return np.mean(preds * (1 - preds), axis=-1)
    


import numpy as np
from sklearn.metrics import balanced_accuracy_score

class BlockCuratorLite:
    """
    仅计算两个块级指标：
      - bal_acc：balanced accuracy（缓解类别不平衡）
      - conf   ：平均置信度（默认 = 真实标签的平均预测概率）
    """
    def __init__(self, Xi, yi):
        self.Xi = Xi
        self.yi = np.asarray(yi)
        self._yhat_hist = []   # 每次迭代：预测标签 (n_i,)
        self._gold_hist = []   # 每次迭代：真实标签的预测概率 (n_i,)

    def on_epoch_end(self, clf):
        proba = clf.predict_proba(self.Xi)            # (n_i, n_classes)
        yhat = np.argmax(proba, axis=1)               # 预测标签
        gold = proba[np.arange(len(self.yi)), self.yi.astype(int)]  # 真实标签的预测概率
        self._yhat_hist.append(yhat)
        self._gold_hist.append(gold)

    def _majority_vote(self):
        """对历史预测做多数投票（若只有一次，就等于那次）"""
        preds = np.stack(self._yhat_hist, axis=1)     # (n_i, n_iters)
        def mode1d(row):
            vals, cnts = np.unique(row, return_counts=True)
            return vals[np.argmax(cnts)]
        return np.apply_along_axis(mode1d, 1, preds)

    def metrics(self):
        assert len(self._yhat_hist) > 0, "请先调用 on_epoch_end(clf)"
        y_pred_mv = self._majority_vote()

        # balanced accuracy；若遇到单类块导致异常，则回退到普通准确率
        try:
            unique_true = np.unique(self.yi)
            unique_pred = np.unique(y_pred_mv)

            if not np.isin(unique_pred, unique_true).all():
                # 若预测标签中有真实标签中未出现的类，fallback
                bal_acc = float(np.mean(y_pred_mv == self.yi))
            else:
                bal_acc = float(balanced_accuracy_score(self.yi, y_pred_mv))
                if np.isnan(bal_acc):
                    bal_acc = float(np.mean(y_pred_mv == self.yi))
        except Exception:
            bal_acc = float(np.mean(y_pred_mv == self.yi))

        # 块级置信度：真实标签的平均预测概率（跨样本、跨迭代求均值）
        conf = float(np.mean(np.stack(self._gold_hist, axis=1)))  # (n_i, n_iters) 的全局均值

        return {"bal_acc": bal_acc, "conf": conf}



from collections import Counter



# ===================== 主流程 =====================

def is_better(current: dict, best: dict, metrics: list) -> bool:
    """
    按 metrics 顺序比较 current 和 best。
    metrics 是一个 (key, mode) 的列表，mode ∈ {'max','min'}：
      - 'max' 表示 key 值越大越好
      - 'min' 表示 key 值越小越好

    如果 current 在第一项上优于 best，就返回 True；
    若相等则看下一项，直到有优劣或所有项都相等（此时返回 False）。
    """
    for key, mode in metrics:
        curr_v = current[key]
        best_v = best.get(key)
        # 如果 best 中还没有这个 key，认为 current 更好
        if best_v is None:
            return True
        # 先比较是否相等
        if curr_v == best_v:
            continue
        # 否则，按 mode 做大小比较
        if mode == 'max' and curr_v > best_v:
            return True
        if mode == 'min' and curr_v < best_v:
            return True
        # 如果不满足上面任何“更好”的情况，则 current 一定更差
        return False
    # 所有指标都相等
    return False

def categorical_distance(generated_data, train_data, categorical_features):
    diff_matrix = np.zeros((generated_data.shape[0], train_data.shape[0]))
    for feature in categorical_features:
        gen_col = generated_data[feature].values[:, np.newaxis]
        train_col = train_data[feature].values[np.newaxis, :]
        diff_matrix += (gen_col != train_col).astype(int)
    return diff_matrix


def compute_dcr_and_entropy(train_data, generated_data, numerical_features, categorical_features):
    # 1. 标准化数值特征
    scaler = StandardScaler()
    train_num = scaler.fit_transform(train_data[numerical_features])
    gen_num = scaler.transform(generated_data[numerical_features])
    # 2. 计算距离矩阵
    num_dist = cdist(gen_num, train_num, metric='cityblock')
    if categorical_features:
        cat_dist = categorical_distance(generated_data, train_data, categorical_features)
    else:
        cat_dist = 0
    total_dist = num_dist + cat_dist
    # 3. 最近邻索引
    nearest_idx = np.argmin(total_dist, axis=1)
    # 4. 聚类频数与经验熵
    x = train_data.shape[0]
    counts = np.bincount(nearest_idx, minlength=x)
    probs = counts / counts.sum()
    probs_nonzero = probs[probs > 0]
    entropy = -np.sum(probs_nonzero * np.log(probs_nonzero))
    return nearest_idx, counts, entropy

# def compute_dcr_and_entropy(train_data, generated_data, numerical_features=None, categorical_features=None):
#     numerical_features = numerical_features or []
#     categorical_features = categorical_features or []

#     # 数值特征
#     if numerical_features:
#         train_num = train_data[numerical_features].to_numpy(dtype=float)
#         gen_num   = generated_data[numerical_features].to_numpy(dtype=float)
#         ranges = train_num.max(axis=0) - train_num.min(axis=0)
#         ranges[ranges == 0] = 1.0
#         num_diff = np.abs(gen_num[:, None, :] - train_num[None, :, :]) / ranges
#         num_contrib = num_diff.mean(axis=2)   # 各列等权平均
#     else:
#         num_contrib = 0.0

#     # 类别特征
#     if categorical_features:
#         train_cat = train_data[categorical_features].to_numpy()
#         gen_cat   = generated_data[categorical_features].to_numpy()
#         cat_diff = (gen_cat[:, None, :] != train_cat[None, :, :]).astype(float)
#         cat_contrib = cat_diff.mean(axis=2)   # 各列等权平均
#     else:
#         cat_contrib = 0.0

#     # Gower 距离矩阵：数值 + 类别等权平均
#     if len(numerical_features) + len(categorical_features) == 0:
#         gower_dist = np.zeros((generated_data.shape[0], train_data.shape[0]), dtype=float)
#     elif len(numerical_features) > 0 and len(categorical_features) > 0:
#         gower_dist = (num_contrib * len(numerical_features) + cat_contrib * len(categorical_features)) / \
#                      (len(numerical_features) + len(categorical_features))
#     else:
#         gower_dist = num_contrib if numerical_features else cat_contrib

#     # 最近邻索引
#     nearest_idx = np.argmin(gower_dist, axis=1)

#     # 频数和熵
#     x = train_data.shape[0]
#     counts = np.bincount(nearest_idx, minlength=x)
#     probs = counts / counts.sum()
#     probs_nonzero = probs[probs > 0]
#     entropy = -np.sum(probs_nonzero * np.log(probs_nonzero))

#     return nearest_idx, counts, entropy


def entropy_ratio_with_cap(freqs, tau=0.75, r_max=0.6):
    freqs = np.array(freqs, dtype=float)
    p = freqs / freqs.sum() if freqs.sum()>0 else np.zeros_like(freqs)
    # 计算归一化熵
    nz = p>0
    H = -np.sum(p[nz] * np.log(p[nz]))
    H_norm = H / np.log(len(freqs))
    return 1.0 - H_norm

def find_elbow_with_global(p, metric='difference'):
    """
    全局视角的跳跃法：仅在概率大于平均值的簇中寻找最大跳跃拐点。

    参数:
        p: 非负分布数组，无需归一化；
        metric: 'difference' 或 'ratio'，分别使用差值或比值度量跳跃。

    返回值:
        k: 前 k 个元素视为核心簇。
    """
    p = np.asarray(p, dtype=float)
    total = p.sum()
    n = len(p)
    if total == 0 or n < 2:
        return n

    # 归一化并降序
    p = p / total
    sorted_p = np.sort(p)[::-1]

    # 全局平均概率
    mean_prob = 1.0 / n

    # 计算跳跃值
    if metric == 'difference':
        jumps = sorted_p[:-1] - sorted_p[1:]
    elif metric == 'ratio':
        jumps = sorted_p[:-1] / (sorted_p[1:] + 1e-20)
    else:
        raise ValueError("metric must be 'difference' or 'ratio'")

    # 仅在大于平均值的簇处考虑跳跃
    valid = sorted_p[:-1] > mean_prob
    if not np.any(valid):
        idx = int(np.argmax(jumps))
    else:
        # 在 valid 区域内找最大跳跃
        masked = np.where(valid, jumps, -np.inf)
        idx = int(np.argmax(masked))

    # 返回核心簇数
    return idx + 1

def find_core_by_hhi(p):
    """
    使用 Herfindahl–Hirschman 指数 (HHI) 计算等效类别数 k。
    p: 非负分布数组，无需归一化。
    返回值 k 表示核心特征数量（向下取整）。
    """
    p = np.asarray(p, dtype=float)
    total = p.sum()
    if total == 0:
        return 0
    # 归一化为概率分布
    p = p / total

    # 计算 HHI 和有效类别数 Neff
    hhi = np.sum(p ** 2)
    neff = 1.0 / hhi

    # 核心特征数 k
    k = int(np.floor(neff))
    return k

def gini_ratio_with_cap(p):
    """
    计算概率向量 p 的 Gini 系数。
    p: 未必归一化的频度数组
    """
    p = np.asarray(p, dtype=float)
    if p.sum() == 0:
        return 0.0
    p = p / p.sum()
    # 降序排序
    
    sorted_p = np.sort(p)
    n = len(sorted_p)
    # 计算 Gini = (1/(n-1)) * sum_{i=1}^n (2i - n - 1) * p_(i)
    indices = np.arange(1, n+1)
    return (1.0 / (n - 1)) * np.sum((2 * indices - n - 1) * sorted_p)

def find_elbow_with_bias(p, metric='difference', bias=0.1):
    """
    全局视角的跳跃法，加入提前截断激励：
    在概率大于平均值的簇中计算相邻跳跃，然后用“激励函数”鼓励选择更靠前的位置。

    参数:
        p: 非负分布数组，无需归一化；
        metric: 'difference' 或 'ratio'；
        bias: 截断激励系数，范围 [0,1)，值越大越偏向前端截断。

    返回值:
        k: 前 k 个元素视为核心簇。
    """
    p = np.asarray(p, dtype=float)
    total = p.sum()
    n = len(p)
    if total == 0 or n < 2:
        return n

    # 归一化并降序排列
    p = p / total
    sorted_p = np.sort(p)[::-1]

    # 全局平均概率
    mean_prob = 1.0 / n

    # 计算跳跃值
    if metric == 'difference':
        jumps = sorted_p[:-1] - sorted_p[1:]
    elif metric == 'ratio':
        jumps = sorted_p[:-1] / (sorted_p[1:] + 1e-20)
    else:
        raise ValueError("metric must be 'difference' or 'ratio'")

    # 有效区域：仅考虑大于平均概率簇
    valid = sorted_p[:-1] > mean_prob
    # 对 valid 区域内的得分进行计算
    # 位置归一化为 [0,1): idx/n
    positions = np.arange(n-1) / (n-1)
    # 激励函数：score = jumps * (1 - bias * position)
    scores = np.where(valid, jumps * (1 - bias * positions), -np.inf)

    idx = int(np.argmax(scores))
    return idx + 1



def _fixed_quota_per_block(weights, block_size):
    """
    按给定权重（比如 5:3:2）计算“每块固定名额”：
    先按比例乘 block_size，再四舍五入；若总数>block_size，最后统一截断到 block_size。
    """
    w = np.asarray(weights, dtype=float)
    if w.sum() <= 0 or block_size <= 0:
        return [0] * len(w)
    raw = block_size * w / w.sum()
    quota = np.rint(raw).astype(int)              # 四舍五入得到每块名额
    # 若四舍五入后总数 > block_size，就统一截断到 block_size（简单粗暴，符合“多的丢弃”）
    extra = int(quota.sum() - block_size)
    if extra > 0:
        # 从权重大的开始减，直到总和==block_size（同样保持简单）
        order = np.argsort(-w)
        for i in order:
            if extra == 0: break
            take = min(extra, quota[i])
            quota[i] -= take
            extra -= take
    # 若总数 < block_size，不补，允许尾块偏小（按你“简单就行”的原则）
    return quota.tolist()

def build_fixed_ratio_blocks_simple(sel_indices, nearest_idx, selected_classes,
                                    weights, samples_per_block, random_state=42):
    """
    按【固定配比】构造尽可能多的整块。
    - 每块从各簇按固定名额无放回抽取；
    - 若某簇耗尽，就停止构整块（尾部不足一个整块的直接丢弃）。
    返回：blocks（相对于 X_sel 的局部索引列表列表）、配比 quota、最大整块数 B_max。
    """
    rng = np.random.default_rng(random_state)

    # 冗余子集在 X_sel 中的“局部”锚点序列
    sel_nearest = nearest_idx[sel_indices]

    # 各簇的局部索引池
    cluster_local = {c: np.flatnonzero(sel_nearest == c).tolist() for c in selected_classes}
    for c in cluster_local:
        rng.shuffle(cluster_local[c])   # 打乱后 pop() 无放回

    # 1) 固定每块名额（四舍五入，超出就截断）
    quota = _fixed_quota_per_block(weights, samples_per_block)  # 例如 [k*5/10, k*3/10, k*2/10] 四舍五入
    # 允许某些 quota 为 0（当 k 很小时）

    # 2) 能构的最大整块数（某簇先耗尽则停止）
    feasible = []
    for q, c in zip(quota, selected_classes):
        if q > 0:
            feasible.append(len(cluster_local[c]) // q)
    B_max = min(feasible) if feasible else 0

    # 3) 构造 B_max 个整块；尾部零头直接丢弃
    blocks = []
    for _ in range(B_max):
        block = []
        for q, c in zip(quota, selected_classes):
            if q > 0:
                block.extend([cluster_local[c].pop() for _ in range(q)])
        # 如果四舍五入误差导致这一块超过 samples_per_block，就截断到 k（多的丢弃）
        if len(block) > samples_per_block:
            block = block[:samples_per_block]
        blocks.append(block)

    return blocks, quota, B_max



def filter_by_group_quality(
    X_small, y_small, X_large, y_large,
    numerical_features, categorical_features,
    samples_per_block=20,
    n_iterations=10,
    ratio2=0.75,
    curate = True   
):
    """
    基于 Curator 的信息熵-块筛选流程 (移除 lambda_threshold):
    1. 聚类并计算频度 counts -> freqs
    2. 计算各簇按 freq 排序后的熵增 Δ(t)，取 t* = argmax Δ
    3. 选取前 t* 类 (高冗余簇)
    4. 对这些类的数据切块
    5. 多轮 Curator 评估每块 avg_correctness 和 avg_confidence
    6. 调用 get_optimal_r 计算保留比例 r_opt -> N_keep
    7. 计算需要保留的块数 blocks_needed
    8. 按 (corr, conf) 排序选取 top 块
    9. 合并 top 块与其他类数据，返回最终索引
    """
    # 训练基础模型
    clf = XGBClassifier(n_estimators=100)
    clf.fit(X_small, y_small)

    # 组织 DataFrame
    train_df = X_small.copy()
    # train_df['label'] = y_small
    gen_df = X_large.copy()
    # gen_df['label'] = y_large

    # categorical_features.append('label')

    # 1. 聚类和频度计算
    nearest_idx, counts, entropy = compute_dcr_and_entropy(
        train_data=train_df,
        generated_data=gen_df,
        numerical_features=numerical_features,
        categorical_features=categorical_features
    )
    freqs = counts / counts.sum()
    # print(len(freqs))
    # 2. 熵增率最大化选 t*
    # 排序频度
    order = np.argsort(-freqs)
    p_sorted = freqs[order]
    ratio = gini_ratio_with_cap(p_sorted)
    # ratio = entropy_ratio_with_cap(p_sorted)
    # ratio = entropy
    # ratio = 0.42
    # t_star = 6
    print(p_sorted)
    # print("ratio = ", ratio)

    cum_freqs = np.cumsum(freqs[order])
    t_star = np.searchsorted(cum_freqs, ratio) + 1

    # D = np.exp(H)
    # t_star = int(np.floor(D))
    # ratio = np.sum(p_sorted[:t_star])
    print("ratio = ", ratio)
    t_star = 0
    print("t_star = ", t_star)
    selected_classes = order[:t_star]
    # 3. 筛选需要处理的数据子集
    sel_mask = np.isin(nearest_idx, selected_classes)

        # 标记冗余簇
    if t_star > 0:
        selected_classes = order[:t_star]
        sel_mask = np.isin(nearest_idx, selected_classes)
    else:
        # 无冗余簇：所有样本为非冗余
        sel_mask = np.zeros_like(nearest_idx, dtype=bool)
        print("t_star=0，所有样本视作非冗余簇进入 curate 流程")
    # print(p_sorted)
    print("冗余簇大小:", t_star, "/", len(y_small), "冗余数据大小:", np.sum(sel_mask), "+",len(y_large) - np.sum(sel_mask), "/", len(y_large))
    print("------------------------------------------------------")

    # 建立非冗余与冗余子集
    sel_indices = np.flatnonzero(sel_mask)
    other_indices = np.flatnonzero(~sel_mask)
    n_sel = len(sel_indices)

    from filtering import data_centric_curation
    final_nonred_idxs = np.array([], dtype=int)
    if curate and len(other_indices) > 0:
        X_other = X_large.iloc[other_indices]
        y_other = np.array(y_large)[other_indices]
        easy, ambig, _ = data_centric_curation(
            X_small, y_small,
            X_other, y_other,
            curation_metric='aleatoric',
            retrain=False,
            nest=100,
            ratio=0
        )
        final_nonred_idxs = other_indices[np.array(easy, dtype=int)]

    beta = len(final_nonred_idxs)/(len(y_large) - np.sum(sel_mask))
    print(f"beta = {beta:.4f}")

    # 对冗余簇进行块内 Curator 评估和筛选
    selected_redundant_idxs = np.array([], dtype=int)
    if n_sel > 0:
        X_sel = X_large.iloc[sel_indices].reset_index(drop=True)
        y_sel = np.array(y_large)[sel_indices]

        # 切块评估
        block_count = max(1, n_sel // samples_per_block)
        # blocks = [list(range(i * samples_per_block,
        #                      min((i+1) * samples_per_block, n_sel)))
        #           for i in range(block_count)]


        # ---- 提前决定保留强度与块数（含数值保护） ----
        weights = [np.sum(nearest_idx[sel_indices] == c) for c in selected_classes]

        blocks, quota, B_max = build_fixed_ratio_blocks_simple(
            sel_indices=sel_indices,
            nearest_idx=nearest_idx,
            selected_classes=selected_classes,     # 已按频度降序
            weights=weights,                       # 比例 5:3:2 由此而来
            samples_per_block=samples_per_block,
            random_state=42
        )
        print(f"[Blocks] per-block quota={quota}, B_max={B_max}, built={len(blocks)}")

        block_metrics = []
        # for blk in blocks:
        #     Xi, yi = X_sel.iloc[blk], y_sel[blk]
        #     curator_blk = Curator(Xi, yi)
        #     for _ in range(n_iterations):
        #         curator_blk.on_epoch_end(clf=clf)
        #     block_metrics.append({'corr': np.mean(curator_blk.correctness),
        #                           'conf': np.mean(curator_blk.confidence)})

        # # 选出 top 块
        # sorted_blocks = sorted(
        #     enumerate(block_metrics),
        #     key=lambda x: (x[1]['corr'], x[1]['conf']),
        #     reverse=True
        # )
        for blk in blocks:
            Xi, yi = X_sel.iloc[blk], y_sel[blk]
            curator_blk = BlockCuratorLite(Xi, yi)
            for _ in range(n_iterations):
                curator_blk.on_epoch_end(clf=clf)
            m = curator_blk.metrics()  # 只包含 bal_acc 和 conf
            block_metrics.append(m)

        # 排序时只用这两项（先按 bal_acc，再按 conf 破平手）
        sorted_blocks = sorted(
            enumerate(block_metrics),
            key=lambda x: (x[1]['bal_acc'], x[1]['conf']),
            reverse=True
        )

        # 计算保留比例与块数
        # p_sel = freqs[selected_classes]
        # r_opt = get_optimal_r(p_sel, ratio, beta)
        # r_opt = np.log(ratio+1)
        # r_opt = 0.9 - 0.6 * (1 - ratio)**2

        r_opt = 0.15 * np.log(ratio) + 0.55
        print(f"ratio 2 = {r_opt:.4f}")
        N_keep = int(np.floor(r_opt * n_sel)) + 1
        blocks_needed = int(np.ceil(N_keep / samples_per_block))

        top_block_indices = [idx for idx, _ in sorted_blocks[:blocks_needed]]
        # 累计保留冗余样本索引
        selected_redundant_idxs = np.concatenate([
            sel_indices[blocks[bi]] for bi in top_block_indices
        ]).astype(int)
    # Curate 非冗余子集

        
    print("筛选后数据大小:", len(selected_redundant_idxs), "(", np.sum(sel_mask), ") +" , len(final_nonred_idxs), "(", len(y_large) - np.sum(sel_mask), ") /", len(y_large))
    # 合并结果
    final_indices = np.concatenate([selected_redundant_idxs, final_nonred_idxs]).astype(int)

    return final_indices,ratio,ratio2,beta
    # if curate == True:
    #     # 8.4 对“非冗余子集”做同样处理
    #     other_global_idx = np.flatnonzero(~sel_mask)  # 全局下标，如 [0,1,3,4,7,...]
    #     # 注意这里的 X_other 也可以直接用 iloc(~sel_mask) ，
    #     # 但一定要用 other_global_idx 来映射相对下标到全局。
    #     X_other = X_large.iloc[other_global_idx]
    #     y_other = np.array(y_large)[other_global_idx]


    #     from filtering import data_centric_curation
    #     curation_metric='aleatoric'
    #     easy_train, ambig_train, _ = data_centric_curation(
    #         X_small, y_small,
    #         X_other, y_other,
    #         curation_metric=curation_metric,
    #         retrain=False,
    #         nest=100,
    #         ratio=ratio
    #     )

    #     # 合并 easy 和 ambiguous 的相对下标
    #     keep_other_rel = np.concatenate([easy_train]).astype(int)
    #     # 映射到全局下标
    #     other_keep_global = other_global_idx[keep_other_rel]

    #     final_indices = np.concatenate([selected_redundant_idxs, other_keep_global]).astype(int)

    #     print("筛选后数据大小:", len(selected_redundant_idxs), "(", np.sum(sel_mask), ") +" , len(keep_other_rel), "(", len(y_large) - np.sum(sel_mask), ") /", len(y_large))

    # else:

    #     for bi in top_block_indices:
    #         orig_idxs = sel_indices[blocks[bi]]
    #         final_mask[orig_idxs] = True
    #     final_indices = np.where(final_mask)[0]
    #     # np.sum(sel_mask), "+",len(y_large) - np.sum(sel_mask), 
    #     print("筛选后数据大小:", len(selected_redundant_idxs), "(", np.sum(sel_mask), ") +" , len(y_large) - np.sum(sel_mask), "/", len(y_large))




# ===================== 网格搜索与主流程 =====================
def grid_search_filter(
    X_small, y_small, X_large, y_large,
    X_test, y_test,
    numerical_features,
    categorical_features,
    block_sizes=[10,20,30],
    # ratios = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    n_iterations=10,
    ratio2=0.75,
    curate = True
):
    best = {
        'score': -1, 
        'surprisal': None, 
        'entropy': None, 
        'ale': None,
        'block_sizes': 0,
        'ratio1': 0,
        'ratio2': 0,
        'beta': 0
    }

    for bs in block_sizes:
        idxs, ratio1, ratio2, beta = filter_by_group_quality(
            X_small,y_small, X_large, y_large, 
            numerical_features = numerical_features, 
            categorical_features = categorical_features,
            samples_per_block=bs,
            n_iterations=n_iterations,
            ratio2=ratio2,
            curate = curate
        )
        if len(idxs)==0: continue
        Xf=X_large.iloc[idxs]; yf=np.array(y_large)[idxs]
        clf2 = XGBClassifier(n_estimators=50)
        clf2.fit(Xf, yf)

        # 1) 准确率
        preds = clf2.predict(X_test)
        acc   = accuracy_score(preds, y_test)

        # 2) 预测概率矩阵 (n_samples, n_classes)
        probs = clf2.predict_proba(X_test)

        print(probs.shape)
        # 3) Gold‐label 概率 p_i
        #    （每行取真实标签 y_large 对应列）
        # print(y_test)
        gold_probs = probs[np.arange(len(y_test)), y_test.astype(int)]
        # 4) 自信息（Surprisal） s_i = -log p_i
        surprisal = -np.log(gold_probs + 1e-12)
        mean_surprisal = surprisal.mean()

        # 5) 预测熵 H_i = -∑_k p_{i,k} log p_{i,k}
        predictive_entropy = -np.sum(probs * np.log(probs + 1e-12), axis=1)
        mean_entropy = predictive_entropy.mean()

        # 6) Aleatoric 不确定性 u_i = p_i (1 - p_i)
        aleatoric = gold_probs * (1 - gold_probs)
        mean_aleatoric = aleatoric.mean()

        current = {
            'score': acc,
            'surprisal': mean_surprisal,
            'entropy': mean_entropy,
            'ale': mean_aleatoric,
            'block_sizes': bs,
            'idxs':idxs,
            'ratio1': ratio1,
            'ratio2': ratio2,
            'beta': beta
        }
        # 定义优先级列表
        metrics = [
            ('surprisal', 'min'),   # 惊讶度越低越好
            ('score', 'max'),       # 准确率越高越好
            ('entropy', 'min'),     # 预测熵越低越好
            ('ale', 'min'),         # Aleatoric 越低越好
        ]

        if is_better(current, best, metrics):
            best.update(current)

        print(f"bs={bs}, acc={acc:.3f}, surprisal={mean_surprisal:.3f}, kept={len(idxs)}")

    print("best: score", best['score'], "surprisal:", best['surprisal'], "block size:", best['block_sizes'], "idxs:", len(best['idxs']), "ratio1:", best['ratio1'], "beta:", best['beta'])
    return best

# if __name__ == '__main__':
#     # 数据加载
#     df1 = pd.read_csv('./data/sampled_30.csv')
#     df1.drop('DoctorInCharge',axis=1,inplace=True)
#     X_small,y_small = df1.drop('Diagnosis',axis=1), df1['Diagnosis']
#     df8 = pd.read_csv('./sample_rf_llm/1_if+corr.csv')
#     X_large,y_large = df8.drop('Diagnosis',axis=1), df8['Diagnosis']

#     numerical_features = X_small.select_dtypes(include=[np.number]).columns.tolist()
#     categorical_features = X_small.select_dtypes(exclude=[np.number]).columns.tolist()

#     result = grid_search_filter(
#         X_small, y_small, X_large, y_large,
#         lambda_values=[0.1,0.2,0.3],
#         block_sizes=[20,30,40],
#         n_iterations=10
#     )
#     print("Best result:", result)