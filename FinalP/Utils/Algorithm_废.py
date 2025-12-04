# coding=utf-8
# 首先导入包
import networkx as nx
import matplotlib.pyplot as plt

# import sys
# sys.path.append("../Utils")
import copy
import Assist
import Standard
import time
from sklearn.cluster import KMeans
import scipy.linalg as linalg
import numpy as np
import collections
import random

# 计算Q值
def cal_Q(partition, G):
    # start = time.clock()
    m = len(list(G.edges()))
    a = []
    e = []

    # 计算每个社区的a值
    for community in partition:
        t = 0
        for node in community:
            t += len(list(G.neighbors(node)))
        a.append(t / float(2 * m))

    # 计算每个社区的e值
    for community in partition:
        t = 0
        for i in range(len(community)):
            for j in range(len(community)):
                if i != j:
                    if G.has_edge(community[i], community[j]):
                        t += 1
        e.append(t / float(2 * m))

    # 计算Q
    q = 0
    for ei, ai in zip(e, a):
        q += (ei - ai ** 2)
    # end = time.clock()

    # print(end - start)
    return q


# 可视化划分结果
def showCommunity(G, partition, pos):
    # 划分在同一个社区的用一个符号表示，不同社区之间的边用黑色粗体
    cluster = {}
    labels = {}
    for index, item in enumerate(partition):
        for nodeID in item:
            labels[nodeID] = r'$' + str(nodeID) + '$'  # 设置可视化label
            cluster[nodeID] = index  # 节点分区号

    # 可视化节点
    colors = ['r', 'g', 'b', 'black']
    shapes = ['v', 'D', 'o', '^']
    for index, item in enumerate(partition):
        nx.draw_networkx_nodes(G, pos, nodelist=item,
                               node_color=colors[index],
                               node_shape=shapes[index],
                               node_size=350,
                               alpha=1)

    # 可视化边
    edges = {len(partition): []}
    for link in G.edges():
        # cluster间的link
        if cluster[link[0]] != cluster[link[1]]:
            edges[len(partition)].append(link)
        else:
            # cluster内的link
            if cluster[link[0]] not in edges:
                edges[cluster[link[0]]] = [link]
            else:
                edges[cluster[link[0]]].append(link)

    for index, edgelist in enumerate(edges.values()):
        # cluster内
        if index < len(partition):
            nx.draw_networkx_edges(G, pos,
                                   edgelist=edgelist,
                                   width=1, alpha=0.8, edge_color=colors[index])
        else:
            # cluster间
            nx.draw_networkx_edges(G, pos,
                                   edgelist=edgelist,
                                   width=3, alpha=0.8, edge_color=colors[index])

    # 可视化label
    nx.draw_networkx_labels(G, pos, labels, font_size=12)

    plt.axis('off')
    plt.show()


# 克隆
def clone_graph(G):
    cloned_graph = nx.Graph()
    for edge in G.edges():
        cloned_graph.add_edge(edge[0], edge[1])
    return cloned_graph


def GN(G):
    # G_cloned = clone_graph(G)
    G_cloned = copy.deepcopy(G)
    G1 = copy.deepcopy(G)
    partition = [[n for n in G.nodes()]]
    max_Q = 0.0
    # GN算法

    while len(G1.edges()) > 0:
        # 1.计算所有边的edge betweenness
        # edge = max(nx.edge_betweenness(G).items(),key=lambda item: item[1])[0]
        edge = max(nx.edge_betweenness_centrality(G1).items(), key=lambda item: item[1])[0]
        # 2.移去edge betweenness最大的边
        G1.remove_edge(edge[0], edge[1])
        # 获得移去边后的子连通图
        components = [list(c) for c in list(nx.connected_components(G1))]
        if len(components) != len(partition):
            # 3.计算Q值
            cur_Q = cal_Q(components, G_cloned)
            if cur_Q > max_Q:
                max_Q = cur_Q
                partition = components

    # 将partition转化为常用的
    # print(partition)
    temp = list(range(len(G.nodes)))
    for i in range(len(partition)):
        for j in partition[i]:
            temp[j] = i

    # return self._partition,temp
    return temp


##########GN垃圾版
# def all_results(G):
#     results = []
#     m = G.number_of_edges()
#     for i in range(m):
#         betweenness_dict = nx.edge_betweenness_centrality(G)
#         edge_max_betweenness = max(betweenness_dict.items(), key=lambda x:x[1])[0]
#         G.remove_edge(edge_max_betweenness[0], edge_max_betweenness[1])
#         community = [list(subgraph) for subgraph in nx.connected_components(G)]
#         community_dict = {node:0 for node in G.nodes()}
#         for i in range(len(community)):
#             each = community[i]
#             for node in each:
#                 community_dict[node] = i
#         results.append(community_dict)
#     return results
#
# def partition(Gx):
#     G=copy.deepcopy(Gx)
#     G_copy = copy.deepcopy(G)
#     results = all_results(G)
#     modularities = [cm.modularity(results[i], G_copy) for i in range(len(results))]
#     max_modularity = max(modularities)
#     max_index = modularities.index(max_modularity)
#     max_result = results[max_index]
#     return list(max_result.values())

# Spectral cluster algorithm
def SCA(G, k, normalized=False):
    # G = copy.deepcopy(Gx)
    A = nx.to_numpy_array(G)
    D = degree_matrix(G)
    L = D - A
    Dn = np.power(np.linalg.matrix_power(D, -1), 0.5)
    L = np.dot(np.dot(Dn, L), Dn)
    if normalized:
        pass
    eigvals, eigvecs = linalg.eig(L)
    n = len(eigvals)

    dict_eigvals = dict(zip(eigvals, range(0, n)))
    k_eigvals = np.sort(eigvals)[0:k]
    eigval_indexs = [dict_eigvals[k] for k in k_eigvals]
    k_eigvecs = eigvecs[:, eigval_indexs]
    result = KMeans(n_clusters=k).fit_predict(k_eigvecs)
    return result


def degree_matrix(G):
    n = G.number_of_nodes()
    V = [node for node in G.nodes()]
    D = np.zeros((n, n))
    for i in range(n):
        node = V[i]
        d_node = G.degree(node)
        D[i][i] = d_node
    return np.array(D)


# fast Newman
class FastNewman:
    def __init__(self, Gx):
        self.G = copy.deepcopy(Gx)
        self.A = nx.to_numpy_array(self.G)#邻接矩阵
        self.num_node = len(self.A)
        self.num_edge = sum(sum(self.A))  # 边数
        self.c = {}  # 记录所有Q值对应的社团分布


    def merge_community(self, iter_num, detaQ, e, b):
        (I, J) = np.where(detaQ == np.amax(detaQ)) #找到每一列最大值得坐标（元组表示）
        for m in range(len(I)):
            #将最大的合并
            e[J[m], :] = e[I[m], :] + e[J[m], :]
            e[I[m], :] = 0
            e[:, J[m]] = e[:, I[m]] + e[:, J[m]]
            e[:, I[m]] = 0
            #合并社区
            b[J[m]] = b[J[m]] + b[I[m]]

        e = np.delete(e, I, axis=0)
        e = np.delete(e, I, axis=1)
        I = sorted(list(set(I)), reverse=True)
        for i in I:
            b.remove(b[i])  # 删除第I组社团，（都合并到J组中了）
        self.c[iter_num] = b.copy()
        return e, b


    def Run(self):
        e = self.A / self.num_edge  # 连边数量占总的边的比例
        a = np.sum(e, axis=0)  # e的列和，表示与社区i中节点相连的边占总边数的比例
        b = [[i] for i in range(self.num_node)]  # 本轮迭代的社团分布，各自节点独立为社团
        Q = []
        iter_num = 0
        while len(e) > 1:
            num_com = len(e)

            # detaQ可能为负数，初始设为负无穷
            detaQ = -np.power(10, 9) * np.ones((self.num_node, self.num_node))#各个位置为1的num_node*num_node大小的矩阵

            for i in range(num_com - 1):
                for j in range(i + 1, num_com):
                    if e[i, j] != 0:
                        detaQ[i, j] = 2 * (e[i, j] - a[i] * a[j])

            if np.sum(detaQ + np.power(10, 9)) == 0:   #不再有变化后跳出循环
                break
            #合并社区
            e, b = self.merge_community(iter_num, detaQ, e, b)

            a = np.sum(e, axis=0)
            # 计算Q值
            Qt = 0.0
            for n in range(len(e)):
                Qt += e[n, n] - a[n] * a[n]
            Q.append(Qt)
            iter_num += 1
        max_Q, community = self.get_community(Q)

        return self.normal_format(community)


    def get_community(self, Q):
        max_k = np.argmax(Q)
        community = self.c[max_k]
        return Q[max_k], community

    def normal_format(self,community):
        res=list(np.arange(self.num_node))
        flag=0
        for i in community:
            for j in i:
                res[j]=flag
            flag+=1
        return res


class LPA:

    def __init__(self, G, max_iter=100):
        self._G = copy.deepcopy(G)
        self._n = len(self._G.nodes)  # number of nodes
        self._max_iter = max_iter

    def can_stop(self):
        # all node has the label same with its most neighbor
        for i in range(self._n):
            node = self._G.nodes[i]
            label = node["label"]
            max_labels = self.get_max_neighbor_label(i)
            if (label not in max_labels):
                return False
        return True

    def get_max_neighbor_label(self, node_index):
        m = collections.defaultdict(int)
        for neighbor_index in self._G.neighbors(node_index):
            neighbor_label = self._G.nodes[neighbor_index]["label"]
            m[neighbor_label] += 1
        max_v = max(m.values())
        return [item[0] for item in m.items() if item[1] == max_v]

    '''asynchronous update'''

    def populate_label(self):
        # random visit
        visitSequence = random.sample(self._G.nodes(), len(self._G.nodes()))
        for i in visitSequence:
            node = self._G.nodes[i]
            label = node["label"]
            max_labels = self.get_max_neighbor_label(i)
            if (label not in max_labels):
                newLabel = random.choice(max_labels)
                node["label"] = newLabel

    def get_communities(self):
        communities = collections.defaultdict(lambda: list())
        for node in self._G.nodes(True):
            label = node[1]["label"]
            communities[label].append(node[0])
        return self.normal_format(list(communities.values()))

    def normal_format(self, community):
        res = list(range(self._n))
        flag = 0
        for i in community:
            for j in i:
                res[j] = flag
            flag += 1
        return res

    def Run(self):
        # initial label
        for i in range(self._n):
            self._G.nodes[i]["label"] = i
        iter_time = 0
        # populate label
        while (not self.can_stop() and iter_time < self._max_iter):
            self.populate_label()
            iter_time += 1
        return self.get_communities()

if __name__ == '__main__':

    G_dolphin, GTV, adjacencyMatrix = Assist.read_gml('./datasets/polbooks.gml')
    print(GTV)
    save = []
    start = time.clock()
    for i in range(20):
        # x = GN(G_dolphin)
        # x=list(cm.best_partition(G_dolphin).values())
        # x=partition(G_dolphin)
        # print(x)
        # x = SCA(G_dolphin, 4)
        x=LPA(G_dolphin).Run()
        save.append(Standard.getNMI(GTV, x))
    end = time.clock()
    print(end - start)
    Assist.Writexcel(save, "./Result/12121212.xlsx", "hhh")

    # initneighbor = InitNeighbor(adjacencyMatrix)
    # print(initneighbor)
    # model = autoencoder(adjacencyMatrix)
    # G_dolphin = nx.read_gml('./datasets/dolphins.gml')
    # initMatrix = nx.modularity_matrix(G_dolphin)  # 返回模块化矩阵
