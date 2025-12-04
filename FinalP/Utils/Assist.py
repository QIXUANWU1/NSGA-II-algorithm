import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


# 抽取gml中的数据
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

# G——图
#group——每个结点对应的社团
def drawNet(G, group):
    pos = nx.spring_layout(G)
    nx.draw_networkx_nodes(G, pos=pos, cmap=plt.get_cmap('jet'), node_color=group, node_size=20)
    nx.draw_networkx_edges(G, pos=pos, alpha=0.5)
    plt.show()


def Writexcel(matrix, path, sheetName):
    data = pd.DataFrame(matrix)
    writer = pd.ExcelWriter(path)  # 写入excel文件
    data.to_excel(writer, sheet_name=sheetName, float_format='%.5f', index=None)
    writer.save()
    writer.close()


# 将邻接矩阵转化为图
def AdjacencyMatrxiToGraph(matrix):
    # print(matix.shape)
    dimension = matrix.shape[0]
    # 对应的结点
    nodes = np.arange(dimension, dtype=int)
    edges = []  # 对应的边
    # print(nodes)
    # 根据邻接矩阵获取边
    for i in range(dimension):
        for j in range(i + 1, dimension):  # 主对角线无连边，均为0
            if matrix[i][j] == 1:
                edges.append((i, j))

    # 形成图
    G = nx.Graph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    return G
if __name__ == "__main__":
    G, N,a= read_gml("./datasets/dolphins.gml")
    print(len(G.nodes))
    print(len(G.edges))
    drawNet(G, N)
