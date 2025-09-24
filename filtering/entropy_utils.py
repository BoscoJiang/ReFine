import numpy as np

def get_optimal_r(p_sel: np.ndarray, num_points: int = 1001, eps: float = 1e-4) -> float:
    """
    假设传入的 p_sel 已经是归一化后的概率向量（sum(p_sel)==1），
    直接在其上根据经验熵曲线拐点来找 r*。
    """
    def H(r: float) -> float:
        # 冗余簇权重按 r 缩放
        w_s = p_sel * r
        # 归一化常数：这里只对冗余簇做归一化
        Z = np.sum(w_s)
        # 避免 Z==0
        if Z <= 0:
            return 0.0
        # 归一化后的分布
        p_s_prime = w_s / Z
        # 经验熵
        return -np.sum(p_s_prime * np.log(p_s_prime + 1e-12))

    # 在 (eps, 1] 上网格搜索
    rs = np.linspace(eps, 1.0, num_points)
    curvatures = np.zeros_like(rs)

    # 数值差分求 H', H'' 和曲率
    for i, r in enumerate(rs):
        Hp  = (H(r + eps) - H(r - eps)) / (2 * eps)
        Hpp = (H(r + eps) - 2 * H(r) + H(r - eps)) / (eps * eps)
        curvatures[i] = abs(Hpp) / ((1 + Hp * Hp) ** 1.5)

    # 返回最大曲率对应的 r
    return float(rs[np.argmax(curvatures)])

# def get_optimal_r(p_sel: np.ndarray) -> float:
#     """
#     计算去掉冗余比例 r*，使得剩余数据的香农熵最大。
#     输入 p_sel 可以是归一化（sum=1）的概率分布，也可以是任意非负频度向量。
    
#     解析解：
#         H = -sum_i p_i' * log(p_i')    （p' = p_sel / sum(p_sel)）
#         r* = 1 / (1 + exp(H))
#     """
#     p = np.array(p_sel, dtype=float)
#     if np.any(p < 0):
#         raise ValueError("p_sel 中不能含有负值")
#     S = p.sum()
#     if S <= 0:
#         raise ValueError("p_sel 的和必须大于 0")
#     # 1) 归一化
#     p_norm = p / S
#     # 2) 计算熵
#     H = -np.sum(p_norm * np.log(p_norm + 1e-12))
#     # 3) 闭式解
#     r_star = 1.0 / (1.0 + np.exp(H))
#     return r_star

# def get_optimal_r(
#     freqs: np.ndarray,
#     base: float = np.e,
#     tau: float = None,
#     beta: float = 5.0,
#     r_max: float = 0.2
# ) -> float:
#     """
#     计算去掉冗余比例 r*，采用可调 Logistic 映射：
#         r* = r_max / (1 + exp(beta * (H - tau)))

#     参数:
#       freqs: 各组“有效”样本数向量（非负）
#       base: 对数底，熵用 ln → base=np.e
#       tau: 熵阈值，若为 None 则取 H 的中点 (log G) / 2
#       beta: Logistic 陡度参数 (>0)
#       r_max: 最大去冗余比例 (0<r_max<=1)

#     返回:
#       去冗余比例 r* ∈ (0, r_max)
#     """
#     p = np.asarray(freqs, dtype=float)
#     if np.any(p < 0):
#         raise ValueError("freqs 中不能含负值")
#     S = p.sum()
#     if S == 0:
#         return 0.0

#     # 归一化并计算香农熵
#     p_norm = p / S
#     nz = p_norm > 0
#     H = -np.sum(p_norm[nz] * np.log(p_norm[nz]))  # 自然对数

#     G = len(freqs)
#     H_max = np.log(G)
#     if tau is None:
#         tau = H_max / 2  # 默认用一半位置

#     # Logistic 映射
#     exponent = beta * (H - tau)
#     r_star = r_max / (1.0 + np.exp(exponent))
#     return float(r_star)

# def get_optimal_r(p_sel: np.ndarray) -> float:
#     p = np.array(p_sel, dtype=float)
#     if np.any(p < 0):
#         raise ValueError("p_sel 中含有负值")
#     S_sel = p.sum()
#     S_nonred = 1- S_sel
    
#     # —— 1) 熵的闭式 r* = 1/(1+exp(H)) —— #
#     p_norm = p / S_sel      # 只对冗余部分归一化
#     nz = p_norm > 0
#     H = -np.sum(p_norm[nz] * np.log(p_norm[nz]))
#     r_star = 1.0 / (1.0 + np.exp(H))

#     # —— 2) 下界：保证“筛后剩余”≥非冗余 ⇒ (1 – r) * S_sel ≥ S_nonred —— #
#     # print(r_star, S_nonred)

#     # —— 3) 最终：不让 r* 超过 r_max —— #
#     r_final = min(r_star, S_nonred/S_sel)
#     # r_final = 0.6
#     return r_final

from scipy.optimize import minimize_scalar

# def get_optimal_r(
#     p_sel: np.ndarray,
#     ratio: float,
#     lam: float = 1.0,
#     beta: float = 0.8,
# ) -> float:
#     """
#     在“熵最大化”和“贴近 Gini ratio”之间做平衡：
#       max_{r∈[0,1]} { H_remain(r) - λ * (r - ratio)^2 }

#     参数
#     ----
#     p_sel : np.ndarray
#         冗余簇的非归一化频度向量
#     S_nonred : float
#         非冗余簇总频度
#     ratio : float
#         前一步计算出的 Gini(p_sorted)，反映分布不均等程度
#     lam : float
#         正则化强度 λ，越大越贴近 ratio；可根据业务需求调整

#     返回
#     ----
#     r_opt : float
#         最优保留比例 r ∈ [0,1]
#     """
#     p_sel = np.array(p_sel, dtype=float)
#     S_sel = p_sel.sum()
#     S_nonred = 1- S_sel
#     if S_sel <= 0 or S_nonred < 0:
#         raise ValueError("p_sel sum must be >0 and S_nonred ≥0")

#     def H_remain(r):
#         # 删除比例为 r 时的剩余分布熵
#         rem_mass = r * S_sel + S_nonred
#         # 冗余各簇的新概率
#         q_sel = r * p_sel / rem_mass
#         # 把所有非冗余看作一个簇
#         q_non = S_nonred / rem_mass
#         probs = np.concatenate([q_sel, [q_non]])
#         nz = probs > 0
#         return -np.sum(probs[nz] * np.log(probs[nz]))

#     # 目标：- (H_remain(r) - λ*(r - ratio)^2)  （因为 minimize_scalar 最小化）
#     alpha = 0.9
#     def objective(r):
#         # 2. 计算自适应目标 1-(1-beta)(1-ratio)
#         t = np.log(ratio+1)

#         # 3. 正则惩罚
#         reg = 10 * (r - t)**2
#         # return -(H_remain(r))   
#         return -(H_remain(r) - reg)
#         # return -(H_remain(r) - 1 * (beta * (1 - ratio) - r * ratio)**2)
#         # return -(H_remain(r) - 10 * (0.7 - (beta * (1 - ratio) + r * ratio))**2)
#         # return -(H_remain(r) - (r - 1 + (1-alpha) / ratio)**2)

#     res = minimize_scalar(objective, bounds=(0, 1), method='bounded')

#     r = res.x

#     return float(res.x)

from scipy.special import expit  # 稳定计算 1/(1+exp(-x))

# def get_optimal_r(p_sel: np.ndarray) -> float:
#     """
#     计算保留比例 keep ∈ [0,1]，满足：
#       1) keep ≥ 1/(1 + exp(H)),  H = 冗余簇归一化后的熵（nats）
#       2) keep * S_sel ≥ S_nonred
#     假设 p_sel 已经是“在总和为 1 的情况下”冗余簇部分的频度。
#     """
#     p = np.array(p_sel, dtype=float)
#     if np.any(p < 0):
#         raise ValueError("p_sel 中含有负值")
#     S_sel = p.sum()
#     if S_sel <= 0:
#         raise ValueError("p_sel 全部为 0，无法计算保留比例")
#     S_nonred = 1.0 - S_sel

#     # 1) 归一化冗余簇
#     # p_norm = p / S_sel
#     # nz = p_norm > 0
#     # H = -np.sum(p_norm[nz] * np.log(p_norm[nz]))  # 熵（nats）

#     # # 2) 熵给出的下界：keep ≥ 1/(1+exp(H))
#     # r_entropy = expit(-H)  # = 1/(1 + exp(H)), 数值更稳定

#     # # 3) 保证“保留后冗余 ≥ 非冗余” ⇒ keep ≥ S_nonred/S_sel
#     # r_balance = S_nonred / S_sel

#     # # 4) 取二者的最大，并裁剪到 [0,1]
#     # keep = min(r_entropy, r_balance)
#     # return min(max(keep, 0.0), 1.0)
#         # 网格搜索 r ∈ [0, 1)
#     rs = np.linspace(0, 1, 100, endpoint=False)
#     entropies = []
    
#     for r in rs:
#         remain_mass = (1 - r) * S_sel + S_nonred
#         # 冗余部分各簇的新概率
#         q_sel = (1 - r) * p_sel / remain_mass
#         # 非冗余聚合为一个簇
#         q_nonred = S_nonred / remain_mass
        
#         # 计算熵：将非冗余看作一个额外簇
#         probs = np.concatenate([q_sel, [q_nonred]])
#         nz = probs > 0
#         H = -np.sum(probs[nz] * np.log(probs[nz]))
#         entropies.append(H)
    
#     entropies = np.array(entropies)
#     idx = np.argmax(entropies)
#     return rs[idx]

# def get_optimal_r(p_sel: np.ndarray, lam: float=1.0) -> float:
#     """
#     带正则化项 lambda*r 的最大熵解。
#     lam >= 0，越大结果 r 越大。
#     """
#     p = np.asarray(p_sel, float)
#     if np.any(p < 0) or p.sum() <= 0:
#         raise ValueError("p_sel 必须是非负且和>0")
#     p = p / p.sum()
#     H = -np.sum(p * np.log(p + 1e-12))
#     return 1.0 / (1.0 + np.exp(H - lam))
