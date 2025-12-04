import numpy as np
from sklearn import metrics

def Self_Modularity(matrix,partition):

    Commnity = partition  # 索引对应的值为社区号

    y = max(Commnity) + 1  # 获取社区数量,矩阵列数
    x = len(Commnity)  # 获取节点总数
    cluster = np.zeros((x, y))

    for i in range(len(Commnity)):
        # 横坐标为第i个节点，纵坐标为该节点属于第几个社区
        cluster[i][Commnity[i]] = 1

    # 总边数
    m = sum(sum(matrix)) / 2
    k1 = np.sum(matrix, axis=1)
    k2 = k1.reshape(k1.shape[0], 1)
    # 节点度数积
    k1k2 = k1 * k2
    # 任意两点连接边数的期望值
    Eij = k1k2 / (2 * m)
    # 节点v和w的实际边数与随机网络下边数期望之差
    B = matrix - Eij
    # 获取节点、社区矩阵
    cluster_T=np.transpose(cluster).copy()
    # node_cluster = np.dot(cluster, np.transpose(cluster))
    # results = np.dot(B, node_cluster)
    node_cluster=np.dot(cluster_T,B)
    results=np.dot(node_cluster,cluster)
    # 求和
    sum_results = np.trace(results)
    # 模块度计算
    Q = sum_results / (2 * m)
    # print("Q:", Q)
    return Q
#
def getNMI(X_gt, X_ae):
    return metrics.normalized_mutual_info_score(X_gt, X_ae, average_method='arithmetic')

# 兰德指数
def getARI(X_gt, X_ae):
    return metrics.adjusted_rand_score(X_gt, X_ae)
# if __name__ == '__main__':
#     # 邻接矩阵，2表示节点2和节点3之间有两条边相连
#     # matrix = np.array([[0, 1, 1],
#     #                   [1, 0, 0],
#     #                   [1, 0, 0]])
#     #
#     # # 节点类别分别是2,1,2
#     # cluster = np.array([[0, 1], [1, 0], [0, 1]])
#     # Q(matrix, cluster)
#     G_dolphin, GTV, adjacencyMatrix = DrawPic.read_gml('./datasets/dolphins.gml')
#     print(Self_Modularity(G_dolphin,adjacencyMatrix))
