import igraph as ig
import networkx
import numpy as np

def listToClusters(l,ans):
    """
    :param l: 待转换的cluster数组
    如[[0, 1, 3, 7, 11, 12, 13, 17, 19, 21], [2, 24, 25, 27, 28, 31], [4, 5, 6, 10, 16], [8, 14, 15, 18, 20, 22, 23, 26, 29, 30, 32, 33], [9]]
    :param ans:存储符合后续NMI、ARI使用的格式，初始化为0*n（n为节点数量）
    :return:将ans用l填充为适当的格式
    如[0, 0, 1, 0, 2, 2, 2, 0, 3, 4, 2, 0, 0, 0, 3, 3, 2, 0, 3, 0, 3, 0, 3, 3, 1, 1, 3, 1, 1, 3, 3, 1, 3, 3]
    """
    for id, clusters in enumerate(l):
        for cluster in clusters:
            ans[cluster] = id
    return ans
# 输入的是igraph中的图——暂定
# print(len(g1.degree())) 获取图的结点个数
# 但是觉得还是放在读入位置，当做一个参数较好

# [Newman and Girvan, 2004]
# Community structure in social and biological networks
def GN(graph):
    # G = graph.community_edge_betweenness()

    ans = np.zeros(len(graph.degree()),dtype=int)
    TreeGraph = graph.community_edge_betweenness()#返回一个树状图
    temp = list(TreeGraph.as_clustering())#返回一个列表,其中包含数个列表代表各个社区
    return listToClusters(temp,ans)

def FN():
    pass
#CNM，又称fastgreedy
#Finding community structure in very large networks
def CNM(graph):
    ans = np.zeros(len(graph.degree()), dtype=int)
    TreeGraph = graph.community_fastgreedy()  # 返回一个树状图
    temp = list(TreeGraph.as_clustering())  # 返回一个列表,其中包含数个列表代表各个社区
    return listToClusters(temp, ans)

# louvain、BGLL
##• Fast unfolding of communities in large networks
def Louvain(graph):
    ans = np.zeros(len(graph.degree()), dtype=int)
    temp = graph.community_multilevel()
    return listToClusters(temp, ans)
# infomap
# Maps of random walks on complex networks reveal community structure
def Infomap(graph):
    ans = np.zeros(len(graph.degree()), dtype=int)
    temp = graph.community_infomap()
    return listToClusters(temp, ans)
# LPA
# Near linear time algorithm to detect community structures in large-scale networks.
def LPA(graph):
    ans = np.zeros(len(graph.degree()), dtype=int)
    temp = graph.community_label_propagation()
    return listToClusters(temp,ans)