import pandas as pd
import numpy as np

np.set_printoptions(threshold=np.inf)
import networkx as nx
import random
import copy
# 聚类算法——Kmeans
from sklearn.cluster import KMeans
from sklearn import metrics
# 画图
import matplotlib.pyplot as plt
import DrawPic
import Standard
# 自动编码
from module_dolphins import autoencoder
# Louvain社团划分算法
import community as community_louvain


# 输入读取的图结构
def GetgroundTruthValue(G_dolphin):
    # 从图中获取节点属性，返回一个由节点属性值的字典，实际的数据集合划分结果
    c_attributes = nx.get_node_attributes(G_dolphin, 'value')
    c_groups = []

    for i, val in enumerate(c_attributes.values()):
        c_groups.append(val)

    X_gtv = np.array(c_groups)

    return X_gtv


def getNMI(X_gt, X_ae):
    return metrics.normalized_mutual_info_score(X_gt, X_ae, average_method='arithmetic')


# 兰德指数
def getARI(X_gt, X_ae):
    return metrics.adjusted_rand_score(X_gt, X_ae)


# 返回打乱后的邻接矩阵作为标签——不太行
def TargetAdjacencyMatrix(init, criterion, GTV):
    # 拷贝获取一个新的初始邻接矩阵
    target = copy.deepcopy(init)
    # 打乱邻接矩阵
    selfShuffle(target)

    # 对打乱后的邻接矩阵形成的图
    tempG = AdjacencyMatrxiToGraph(target)

    # 鲁万算法进行社团划分
    Partitino_dict = community_louvain.best_partition(tempG)
    # 获取结点社团的值（list形式也可），为getNMI中的函数传参
    X_target = np.array(list(Partitino_dict.values()))
    X_louvain_init = np.array(list(GTV.values()))

    while getNMI(X_louvain_init, X_target) > criterion:
        selfShuffle(target)
        # 对打乱后的邻接矩阵形成的图
        tempG = AdjacencyMatrxiToGraph(target)
        # 鲁万算法进行社团划分
        Partitino_dict = community_louvain.best_partition(tempG)
        X_target = np.array(list(Partitino_dict.values()))

    # print(getNMI(X_target,X_louvain_init))
    # DrawPic.drawNet(tempG,Partitino_dict)
    # return tempG
    return target


# 实际上返回的是图
def TargetAdjacencyMatrix_Graph(init, criterion, GTV):
    # 拷贝获取一个新的初始邻接矩阵
    target = copy.deepcopy(init)
    # 打乱邻接矩阵
    selfShuffle(target)
    # print(target)
    # 对打乱后的邻接矩阵形成的图
    tempG = AdjacencyMatrxiToGraph(target)

    # 鲁万算法进行社团划分
    Partitino_dict = community_louvain.best_partition(tempG)
    # 获取结点社团的值（list形式也可），为getNMI中的函数传参
    X_target = np.array(list(Partitino_dict.values()))
    X_louvain_init = np.array(list(GTV.values()))

    while getNMI(X_louvain_init, X_target) > criterion:
        selfShuffle(target)
        # 对打乱后的邻接矩阵形成的图
        tempG = AdjacencyMatrxiToGraph(target)
        # 鲁万算法进行社团划分
        Partitino_dict = community_louvain.best_partition(tempG)
        X_target = np.array(list(Partitino_dict.values()))

    # print(getNMI(X_target,X_louvain_init))
    # DrawPic.drawNet(tempG,Partitino_dict)
    return tempG
    # return target


# 第一版 无视代价打乱，全都清零后重新连接

# def selfShuffle(x):
#     print("1")
#     # 获取维度
#     dimension = x.shape[0]
#     # #所有结点编号
#     # sample = np.arange(dimension, dtype=int)
#     sample = [i for i in range(dimension)]
#     for i in range(dimension):
#         flag = 0
#         # 每行1的个数
#         for j in range(dimension):  # 主对角线无连边，均为0
#             if x[i][j] == 1:
#                 flag += 1
#                 # 对应位置归零,连边断开
#                 x[i][j] = 0
#                 x[j][i] = 0
#         # 随机打乱
#         random.shuffle(sample)
#
#         # # 将对角线去除
#         # sample.remove(i)
#
#         # 取前k个数位置设为1，一定不同，最差是k==dimension-1个连边，仅仅自身与自身不相连接
#         for k in range(dimension):
#             # 如果恰好为对角线位置，则取下一个数
#             if sample[k] == i:
#                 flag += 1
#                 continue
#             # 设置次数达到替换次数，跳出循环
#             if k == flag:
#                 break
#             x[i][sample[k]] = 1
#             x[sample[k]][i] = 1
#         # # 将本次对角线补回
#         # sample.append(i)


# 第二版 打乱每个结点的几分之1，来个超参数，初始设定更改三根之一，尝试一下
# 这个打乱位置这么做没啥用，可以在最后的模块度矩阵转化为边的位置，考虑这种思路
def selfShuffle(x):
    print("1")
    # 获取维度
    dimension = x.shape[0]
    # #所有结点编号
    # sample = np.arange(dimension, dtype=int)
    sample = [i for i in range(dimension)]
    # 记录每个结点的所有邻居结点
    neighbor = []
    for i in range(dimension):
        # 每行1的个数，即邻居的个数，其实有neighbor用一下len函数就可以计算得出
        flag = 0
        for j in range(dimension):  # 主对角线无连边，均为0
            if x[i][j] == 1:
                flag += 1
                # 记录邻居结点
                neighbor.append(j)
                # 对应位置归零,连边断开
                x[i][j] = 0
                x[j][i] = 0

        # 获得全部结点与neighbor的差集合，即可以更新的三分之1
        cha = list(set(sample) - set(neighbor))  # 返回的是个有顺序的列表，需要打乱
        cha.remove(i)  # 将当前的对角线结点去掉

        # 随机打乱
        # 取差集的三分之一
        random.shuffle(cha)
        # 去掉前三分之1，取后三分之2
        random.shuffle(neighbor)

        # 原来的三分之二
        for m in neighbor[flag // 3:]:
            x[i][m] = 1
            x[m][i] = 1
        for m in range(flag // 3):
            x[i][cha[m]] = 1
            x[cha[m]][i] = 1

        neighbor.clear()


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
    print("welcome:", len(edges))
    # 形成图
    G = nx.Graph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    return G


# def TargetValue(GTV, criterion):
#     init = list(GTV.values())
#     target = copy.copy(init)
#     random.shuffle(target)
#
#     while getNMI(target, init) >= criterion:
#         target = random.shuffle(target)
#
#     # target.append(getNMI(target,init))
#     return target

# 返回训练的history以及转化后的模块度矩阵（先用函数转化为邻接矩阵）组成的图
def trainModel(init_input, target_output, ae):
    # 100轮
    epochs = 100
    # 海豚网络一共就62个节点
    train_batch_size = 62

    # 以给定数量的轮次（数据集上的迭代）训练模型。
    # 返回一个history对象
    # 一个 History 对象。其 History.history（字典） 属性是连续 epoch 训练集合上损失（loss）和评估值（acc），以及验证集上的损失（val_loss）和评估值的记录(val_acc)（四个）
    history = ae.fit(init_input, target_output, batch_size=train_batch_size, epochs=epochs)
    # 为输入样本生成输出预测，返回numpy数组
    result = ae.predict(init_input)
    # DrawPic.Writexcel(result,"./result_A.xlsx", "BBB")  邻接矩阵事实证明不太行
    # DrawPic.Writexcel(result, "./result.xlsx", "hhh")   #采用模块矩阵
    # print(result)
    # adj = QToA2(result)
    # print(adj)
    # DrawPic.Writexcel(adj, "./adj.xlsx", "hhh")   #回复后的邻接矩阵

    return history, result


# 将模块度矩阵转化为邻接矩阵，本算法最核心部分
def QToA1(matrix):
    target = copy.deepcopy(matrix)
    dimension = matrix.shape[0]
    for i in range(dimension):
        # 以上三角矩阵为标准，取对称
        for j in range(i, dimension):
            if i == j:
                target[i][j] = 0
            if target[i][j] > 0.1:  # 尝试出来的值 相当于原来30/100=0.3
                target[i][j] = 1
                # target[j][i]=1  甚至都不需要
    return target


def QToA2(matrix):
    target = copy.deepcopy(matrix)
    dimension = matrix.shape[0]
    for i in range(dimension):
        # 以上三角矩阵为标准，取对称
        for j in range(i, dimension):
            if i == j:
                target[i][j] = 0
            # 加一层随机性
            if np.random.rand() < 0.5:
                if target[i][j] > 0.1:  # 尝试出来的值 相当于原来30/100=0.3
                    target[i][j] = 1
                # target[j][i]=1  甚至都不需要
            else:
                if target[j][i] > 0.1:  # 尝试出来的值 相当于原来30/100=0.3
                    target[i][j] = 1
    return target


# 代价固定Cost=Link*5%=8
# order：训练好的模型预测的模块度矩阵中值最大的点（最希望连边的点），从大到小排序
# initadmatrix：初始的邻接矩阵
# qmatrix:训练好的模型预测的模块度矩阵
# def QToA3(order, initadmatrix, Cost=24):
#     a = copy.deepcopy(initadmatrix)
#     reorder = copy.deepcopy(order)
#     reorder.reverse()
#     dimension=initadmatrix.shape[0]
#     W=True
#     W1=0
#     while W:
#         # 先归零一部分(8个连边),将最不需要的连边舍弃
#         temp=copy.deepcopy(a)
#         flag = 0
#         for i in reorder:
#             if flag == Cost:
#                 break
#             # 只针对这一个顺序（32，12）可以，（12，32）也可,
#             #其实是对称的，不用or后面的也可
#             if temp[i[1][0]][i[1][1]] == 1 or temp[i[1][1]][i[1][0]] == 1:
#                 temp[i[1][0]][i[1][1]] = 0
#                 temp[i[1][1]][i[1][0]] = 0
#                 flag += 1
#         #连接一部分，将最需要的连边的位置连接
#         fl=0
#         for i in order:
#             if  fl==Cost:
#                 break
#             if  temp[i[1][0]][i[1][1]] == 0 or temp[i[1][1]][i[1][0]] == 0:
#                 temp[i[1][0]][i[1][1]] = 1
#                 temp[i[1][1]][i[1][0]] = 1
#                 fl+=1
#         for i in range(dimension):
#             W1 = 0
#             for j in range(dimension):
#                 if temp[i][j]==1:
#                     #W1==1说明没有该结点不是孤立结点
#                     W1=1
#                     break
#             # W1！=1说明孤立结点，重新拆边
#             if W1!=1:
#                 break
#         if W1==1:
#             W=False
#
#     return temp

# print(reorder)
def QToA3(order, initadmatrix, Cost=24):
    temp = copy.deepcopy(initadmatrix)
    reorder = copy.deepcopy(order)
    reorder.reverse()
    dimension = initadmatrix.shape[0]
    num=0
    # 先归零一部分(8个连边),将最不需要的连边舍弃
    flag = 0
    for i in reorder:
        if flag == Cost:
            break
        # 只针对这一个顺序（32，12）可以，（12，32）也可,
        # 其实是对称的，不用or后面的也可
        if temp[i[1][0]][i[1][1]] == 1 or temp[i[1][1]][i[1][0]] == 1:
            for j in range(dimension):
                #i[1][0]为非孤立结点，可以拆    32
                if temp[i[1][0]][j]==1 and j!=i[1][1]:
                    num+=1
                    break
            for j in range(dimension):
                #i[1][1]为非孤立结点，可以拆    12
                if temp[i[1][1]][j]==1 and j!=i[1][0]:
                    num+=1
                    break
            if num==2:
                temp[i[1][0]][i[1][1]] = 0
                temp[i[1][1]][i[1][0]] = 0
                flag += 1
            num=0
    # 连接一部分，将最需要的连边的位置连接
    fl = 0
    for i in order:
        if fl == Cost:
            break
        if temp[i[1][0]][i[1][1]] == 0 or temp[i[1][1]][i[1][0]] == 0:
            temp[i[1][0]][i[1][1]] = 1
            temp[i[1][1]][i[1][0]] = 1
            fl += 1

    return temp


def drawLoss(history):
    # 查看关键字  dict_keys(['loss', 'accuracy'])
    # print(history.history.keys())
    # 画图
    ax = plt.subplot(111)
    ax.plot(history.history['loss'])
    # ax.plot(history.history['val_loss'],'r-')
    # plt.plot(ax, history.history['acc'])
    plt.title('Dolphin')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.show()


def InitNeighbor(initadj):
    neighbor = []
    temp = []
    dimension = initadj.shape[0]
    for i in range(dimension):
        for j in range(dimension):
            if initadj[i][j] == 1:
                temp.append(j)
        neighbor.append(temp.copy())
        temp.clear()
    return neighbor


def getTargetLink(qmatrix):
    dimension = qmatrix.shape[0]
    dict = {}

    for i in range(dimension):
        for j in range(dimension):
            if i == j:
                continue
            dict[qmatrix[i, j]] = (i, j)
    order = sorted(dict.items(), key=lambda x: x[0], reverse=True)
    return order


if __name__ == "__main__":
    G_dolphin, GTV, adjacencyMatrix = DrawPic.read_gml('./datasets/dolphins.gml')

    initneighbor = InitNeighbor(adjacencyMatrix)
    # print(initneighbor)
    model = autoencoder(adjacencyMatrix)
    # G_dolphin = nx.read_gml('./datasets/dolphins.gml')
    initMatrix = nx.modularity_matrix(G_dolphin)  # 返回模块化矩阵
    # G为初始图，N为真实划分，为dict形式

    Partitino_dict = community_louvain.best_partition(G_dolphin)
    DrawPic.drawNet(G_dolphin, Partitino_dict)
    # X_louvain_init = np.array(list(Partitino_dict.values()))

    #
    X_gtv = GetgroundTruthValue(nx.read_gml('./datasets/dolphins.gml'))
    # print(X_gtv)
    # 20次louvain与GroundTruthValue的NMI平均值，后面的为超参数
    criterion = 0.819394 * (1 - 0.8)
    # 获取训练集的标签
    targetG = TargetAdjacencyMatrix_Graph(adjacencyMatrix, criterion, GTV)
    targetMatrix_Q = nx.modularity_matrix(targetG)

    # targetMatrix_A=TargetAdjacencyMatrix(adjacencyMatrix, criterion,GTV)
    # print(adjacencyMatrix)
    # print(targetMatrix)
    # print(initMatrix)
    # print("-----------------------------------------------------------")
    # print(targetMatrix)
    # 获得history便于画图，以及模型预测的模块度矩阵
    his, adversarialQMatrix = trainModel(initMatrix * 100, targetMatrix_Q * 100, model)
    # print(initMatrix * 100)
    # print(targetMatrix_Q * 100)
    # print(adversarialQMatrix)
    # DrawPic.Writexcel(targetMatrix_Q, "./end.xlsx", "hhh")
    targetLink = getTargetLink(adversarialQMatrix)
    print(len(targetLink))
    print(targetLink[1])
    # for i in targetLink:
    #     print(i)
    # 恢复为邻接矩阵
    adversarialMatrix = QToA3(targetLink, adjacencyMatrix)
    # 邻接矩阵转化为图
    adversarialG = AdjacencyMatrxiToGraph(adversarialMatrix)
    # 最终得出对抗图的社团划分结果
    Partition_dict_adver = community_louvain.best_partition(adversarialG)
    X_louvain_adver = np.array(list(Partition_dict_adver.values()))

    print("初始NMI：", getNMI(X_gtv, list(Partitino_dict.values())))
    print("初始ARI：", getARI(X_gtv, list(Partitino_dict.values())))
    print("初始Q：  ", Standard.Self_Modularity(G_dolphin, adjacencyMatrix))
    print("结果NMI：", getNMI(X_gtv, X_louvain_adver))
    print("结果ARI：", getARI(X_gtv, X_louvain_adver))
    print("结果Q：  ", Standard.Self_Modularity(adversarialG, adversarialMatrix))
    print(X_louvain_adver)
    DrawPic.drawNet(adversarialG, Partition_dict_adver)
    # drawLoss(his)

    # save=[]
    # for i in range(20):
    #      save.append(TargetValue(GTV,criterion))
    # DrawPic.Writexcel(save, "./target.xlsx", "hhh")
    # print(criterion)

    # _______________________________________________________________________________-
    # 画出最初的图
    # G,N=DrawPic.read_gml('./datasets/dolphins.gml')
    # DrawPic.drawNet(G,N)
    #
    # 画出louvain划分的图
    # DrawPic.drawNet(G, Partitino_dict)
    # _______________________________________________________________________________
    # print(X_gtv)
    # save=[]
    # for i in range(20):
    #     Partitino_dict = community_louvain.best_partition(G_dolphin)
    #     X_louvain_init = np.array(list(Partitino_dict.values()))
    #     save.append(getNMI(X_gtv,X_louvain_init))
    # DrawPic.Writexcel(save, "./save.xlsx", "半")
    # print(getNMI(X_gtv,X_louvain_init))
