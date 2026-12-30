import pandas as pd
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from config import RANDOM_STATE, TEST_SIZE, CV_FOLDS


def load_data():  # 下载数据,并将数据划分为两类
    ur1 = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    df = pd.read_csv(ur1, sep=";")
    x = df.drop("quality", axis=1).values  # 处理数据江,将评分去掉只保留特征
    y = (df["quality"].values >= 6).astype(int)  # 将数据二分,评分>=6的为好酒,记为1.
    return x, y


x, y = load_data()
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)


def DF(params):
    C, gamma = params
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", SVC(C=float(C), gamma=float(gamma), kernel="rbf")),
        ]
    )
    cv = StratifiedKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    scores = cross_val_score(pipe, x_train, y_train, cv=cv, scoring="accuracy")
    return float(scores.mean())
