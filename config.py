RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

C_FW = (0.1, 100.0)  # SVM 参数 C 的搜索范围
GAMMA_FW = (0.001, 1.0)  # gamma 的搜索范围

WG_DS = 5  # 网格每维点数
SJ_DS = 25  # 随机搜索次数
YC_ZQS = 5  # 遗传算法(GA)种群大小
YC_DDS = 5  # GA 迭代代数
LZQ_LZS = 5  # 粒子群(PSO)粒子数
LZQ_DDS = 5  # PSO迭代数
