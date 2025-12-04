# from igraph import *
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import igraph as ig
def read_gml(data):
    rawG = nx.read_gml(data)
    # 对应结点属于第一个社区
    attributes = nx.get_node_attributes(rawG, 'value')  # 节点对应社区

    # print(attributes)
    # print(rawG.nodes())
    # 存储结点与边
    nodes = []
    edges = []
    # 存储邻接矩阵
    dimension = len(rawG.nodes())
    adMatrix = np.zeros((dimension, dimension), dtype=int)
    # 具体结点名称转化为0-n的数字
    nodes_id = dict()
    # 具体结点对应的社团
    c_groups = dict()

    for name, cluster in enumerate(attributes.values()):
        c_groups[name] = cluster
    for id, label in enumerate(rawG.nodes()):
        # 地名转化为id（0-n）
        nodes_id[label] = id  # 用于后续边的对应添加
        nodes.append(id)

    for (v0, v1) in rawG.edges():
        # 用key找出对应node的id
        temp = [nodes_id[v0], nodes_id[v1]]
        edges.append(temp)
        # 获得邻接矩阵
        adMatrix[nodes_id[v0]][nodes_id[v1]] = 1
        adMatrix[nodes_id[v1]][nodes_id[v0]] = 1

    G = nx.Graph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    # print(len(nodes))
    # print(edges)
    # print(len(edges))


    #返回图，结点对应的社团号，邻接矩阵
    return G, list(c_groups.values()),adMatrix
def drawNet(G, group):
    pos = nx.spring_layout(G)
    nx.draw_networkx_nodes(G, pos=pos, cmap=plt.get_cmap('jet'), node_color=group, node_size=20)
    nx.draw_networkx_edges(G, pos=pos, alpha=0.5)
    plt.show()
g,GroudTruth,ad= read_gml("../datasets/karate.gml")
# drawNet(g,GroudTruth)
print(GroudTruth)
g1 = ig.Graph.from_networkx(g)
# print(g1.degree())
# print(len(g1.degree()))
g2 = ig.Graph.to_networkx(g1)
# drawNet(g2,GroudTruth)
# c = g1.community_label_propagation()
# h1= g1.community_edge_betweenness()
# c=list(h1.as_clustering())

# c = g1.community_multilevel()
# c= g1.community_infomap()
h1= g1.community_fastgreedy()
c=list(h1.as_clustering())
print(c)

# print(g1)
ans = np.zeros(len(g1.degree()),dtype=int)
print(ans)
for i in c:
    print(i)
for id,clusters in enumerate(c):
    for cluster in clusters:
        ans[cluster] = id
print(list(ans))
# print(c)
