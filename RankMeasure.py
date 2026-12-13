import numpy as np


# effort-aware performance measures
def rank_measure(predict_score, effort, test_label, opt=0):
    length = len(test_label)
    if 0 in effort:
        # for avoiding effort has zero
        effort = effort + 1

    # 使用 .astype(int) 确保不污染原始连续得分 predict_score，保证后续密度排序准确
    predict_label = (predict_score >= 0.5).astype(int)

    # predict defect density
    pred_density = predict_score / effort
    actual_density = test_label / effort

    if opt == 1:  # ManualDown, ManualUp methods
        data = np.zeros(shape=(len(test_label), 5))
        data[:, 0] = predict_label
        data[:, 1] = pred_density
        data[:, 2] = test_label
        data[:, 3] = actual_density
        data[:, 4] = effort

        # actual model
        data_mdl = sorted(data, key=lambda x: (-x[0]))  # x[0]:predict_label
        data_mdl = np.array(data_mdl)
        mdl = computeArea(data_mdl, length)
    else:
        # combining
        data = np.zeros(shape=(len(test_label), 5))
        data[:, 0] = predict_label
        data[:, 1] = pred_density
        data[:, 2] = test_label
        data[:, 3] = actual_density
        data[:, 4] = effort

        # actual model(CBS+)
        data_mdl = sorted(data, key=lambda x: (-x[0], -x[1]))
        data_mdl = np.array(data_mdl)
        mdl = computeArea(data_mdl, length)

    # optimal model
    data_opt = sorted(data, key=lambda x: (-x[3], x[4]))
    data_opt = np.array(data_opt)
    opt = computeArea(data_opt, length)

    # worst model
    data_wst = sorted(data, key=lambda x: (x[3], -x[4]))
    data_wst = np.array(data_wst)
    wst = computeArea(data_wst, length)

    if opt - wst != 0:
        Popt = 1 - (opt - mdl) / (opt - wst)
    else:
        Popt = 0.5
        
    (cErecall, cEprecision, cEfmeasure, cPMI, cIFA) = computeMeasure(data_mdl, length)
    
    return (Popt, cErecall, cEprecision, cEfmeasure, cPMI, cIFA)


def computeMeasure(data, length):
    cumXs = np.cumsum(data[:, 4])  # 累计代码行
    cumYs = np.cumsum(data[:, 2])  # 累计缺陷数
    total_effort = cumXs[length - 1]
    total_bugs = cumYs[length - 1]
    Xs = cumXs / total_effort  # 代码行占比

    idx_c = np.min(np.where(Xs >= 0.2))
    pos_c = idx_c + 1  

    cErecall = cumYs[idx_c] / total_bugs if total_bugs != 0 else 0
    cEprecision = cumYs[idx_c] / pos_c
    cEfmeasure = (2 * cErecall * cEprecision / (cErecall + cEprecision)) if (cErecall + cEprecision) != 0 else 0
    cPMI = pos_c / length
    
    if np.all(cumYs == 0):
        cIFA  = -1
    else:
        Iidx = np.min(np.where(cumYs >= 1))
        cIFA = float(Iidx) 

    return (cErecall, cEprecision, cEfmeasure, cPMI, cIFA)


def computeArea(data, length):
    data = np.array(data)
    cumXs = np.cumsum(data[:, 4])
    cumYs = np.cumsum(data[:, 2])
    Xs, Ys = cumXs / cumXs[length - 1], cumYs / cumYs[length - 1]

    fix_subareas = [0] * len(Ys)
    fix_subareas[0] = 0.5 * Ys[0] * Xs[0]
    for i in range(1, len(Ys)):
        fix_subareas[i] = 0.5 * (Ys[i - 1] + Ys[i]) * abs(Xs[i] - Xs[i - 1])
    return sum(fix_subareas)
