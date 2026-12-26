import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import DBSCAN
import numpy as np
from sklearn.neighbors import NearestNeighbors
import open3d as o3d
from scipy.spatial import KDTree
from sklearn.cluster import SpectralClustering
from pytorch3d.loss import chamfer_distance

def find_knn_indices_np(points, k_neighbors, kd_tree=None):
    """
    为点云查找k近邻的索引。
    """
    if kd_tree is None:
        kd_tree = KDTree(points)
    _, indices = kd_tree.query(points, k=k_neighbors + 1)
    return indices[:, 1:] if indices.shape[1] > k_neighbors else indices # 移除点本身

def identify_point_boundaries(points, masks, knn_indices, k_neighbors, boundary_ratio_threshold=0.1):
    """
    识别点云中点级别的边界点。
    """
    num_points = points.shape[0]
    is_point_boundary = np.zeros(num_points, dtype=bool)

    if num_points == 0:
        return is_point_boundary

    for i in range(num_points):
        current_mask = masks[i]
        neighbor_idx = knn_indices[i]
        neighbor_masks = masks[neighbor_idx]

        diff_label_count = np.sum(neighbor_masks != current_mask)
        if diff_label_count / k_neighbors > boundary_ratio_threshold:
            is_point_boundary[i] = True

    return is_point_boundary


class BoundaryPointVotingModule(nn.Module):
    """
    边界点局部投票模块，用于关节物体part分割的边界一致性优化
    """

    def __init__(self,
                 neighbor_k=16,  # K近邻数量用于边界检测
                 different_label_threshold=0.3,  # 边界判定阈值（新增）
                 boundary_neighbor_radius=0.02,
                 dbscan_eps=0.05,
                 dbscan_min_samples=5,  # 5
                 voting_radius=0.03,
                 voting_k=16,
                 boundary_threshold=0.6, #0.3
                 boundary_radius = 3):  # 1
        super(BoundaryPointVotingModule, self).__init__()
        self.neighbor_k = neighbor_k
        self.different_label_threshold = different_label_threshold  # 新增
        self.boundary_neighbor_radius = boundary_neighbor_radius
        self.dbscan_eps = dbscan_eps
        self.dbscan_min_samples = dbscan_min_samples
        self.voting_radius = voting_radius
        self.voting_k = voting_k
        self.boundary_threshold = boundary_threshold
        self.boundary_radius = boundary_radius


    def extract_boundary_points(self, points, part_mask,
                                different_label_threshold=0.3):
        """
        提取两个part间的重叠边界点（向量化版本，更快）

        Args:
            points: (N, 3) 点云坐标
            part_mask: (N, k) 每个点属于各part的概率
            different_label_threshold: float, 邻域内不同标签比例阈值
        Returns:
            boundary_mask: (N,) boolean tensor，True表示边界点
            boundary_indices: (M,) 边界点的索引
            part_labels: (N,) 每个点的part标签
        """
        N, k = part_mask.shape
        device = part_mask.device

        # 1. 将每个点分配到概率最大的part
        part_labels = torch.argmax(part_mask, dim=1)  # (N,)

        # 2. 使用K近邻查找
        points_np = points.detach().cpu().numpy()
        nbrs = NearestNeighbors(n_neighbors=self.neighbor_k + 1, radius= 3, # 1
                                algorithm='kd_tree').fit(points_np)
        distances, indices = nbrs.kneighbors(points_np)

        # 转换回torch tensor
        neighbor_indices = torch.from_numpy(indices[:, 1:]).long().to(device)  # (N, K)

        # 3. 向量化计算边界点
        # 获取所有邻居的标签
        neighbor_labels = part_labels[neighbor_indices]  # (N, K)

        # 计算每个点的标签与其邻居标签的差异
        current_labels_expanded = part_labels.unsqueeze(1).expand(-1, self.neighbor_k)  # (N, K)
        different_labels = (neighbor_labels != current_labels_expanded).float()  # (N, K)

        # 计算不同标签的比例
        different_ratio = different_labels.mean(dim=1)  # (N,)

        # 边界点：不同标签比例超过阈值
        boundary_mask = different_ratio >= different_label_threshold
        boundary_indices = torch.where(boundary_mask)[0]

        return boundary_mask, boundary_indices


    def spatial_clustering(self, points, boundary_indices):
        """
        对边界点进行空间聚类
        Args:
            points: (N, 3) 点云坐标
            boundary_indices: (M,) 边界点索引
        Returns:
            cluster_labels: (M,) 每个边界点的聚类标签，-1表示噪声点
        """
        if len(boundary_indices) == 0:
            return torch.tensor([], dtype=torch.long, device=points.device)

        # 提取边界点坐标
        boundary_points = points[boundary_indices]  # (M, 3)

        # 转换为numpy进行DBSCAN聚类（sklearn不支持GPU）
        boundary_points_np = boundary_points.detach().cpu().numpy()

        # DBSCAN聚类
        # clustering = DBSCAN(eps=self.dbscan_eps,
        #                     min_samples=self.dbscan_min_samples,
        #                     metric='euclidean')
        # cluster_labels_np = clustering.fit_predict(boundary_points_np)
        # KNN

        cluster = SpectralClustering(10, assign_labels='discretize', random_state=0)
        labels = cluster.fit_predict(boundary_points_np)

        # 转回torch tensor
        cluster_labels = torch.from_numpy(labels).long().to(points.device)

        return cluster_labels

    def local_voting(self, points, part_mask, boundary_indices, cluster_labels):
        """
        对每个聚类的边界点进行局部投票
        Args:
            points: (N, 3) 点云坐标
            part_mask: (N, k) part概率
            boundary_indices: (M,) 边界点索引
            cluster_labels: (M,) 聚类标签
        Returns:
            voting_mask: (M, k) 投票后的边界点part概率
        """
        M = len(boundary_indices)
        k = part_mask.shape[1]
        device = points.device

        if M == 0:
            return torch.zeros((0, k), device=device)

        voting_mask = torch.zeros((M, k), device=device)

        # 获取唯一的聚类标签（排除-1噪声点）
        unique_clusters = torch.unique(cluster_labels)
        unique_clusters = unique_clusters[unique_clusters >= 0]

        boundary_points = points[boundary_indices]

        for cluster_id in unique_clusters:
            # 获取当前聚类的点
            cluster_mask = cluster_labels == cluster_id
            cluster_point_indices = boundary_indices[cluster_mask]
            cluster_points = points[cluster_point_indices]  # (C, 3)

            # 对聚类中的每个点进行局部投票
            for i, point_idx in enumerate(cluster_point_indices):
                point = points[point_idx:point_idx + 1]  # (1, 3)

                # 计算与所有点的距离
                dists = torch.norm(points - point, dim=1)  # (N,)

                # 方法1: 基于半径的邻域
                neighbor_mask = dists < self.voting_radius

                # 方法2: K近邻（可选）
                if neighbor_mask.sum() < self.voting_k:
                    _, knn_indices = torch.topk(dists, k=min(self.voting_k, len(dists)),
                                                largest=False)
                    neighbor_mask = torch.zeros_like(neighbor_mask)
                    neighbor_mask[knn_indices] = True

                # 获取邻域点的part概率
                neighbor_probs = part_mask[neighbor_mask]  # (K, k)

                if len(neighbor_probs) > 0:
                    # 距离加权投票
                    neighbor_dists = dists[neighbor_mask].unsqueeze(1)  # (K, 1)
                    weights = torch.exp(-neighbor_dists / self.voting_radius)  # (K, 1)
                    weights = weights / (weights.sum() + 1e-8)

                    # 加权平均得到投票结果
                    voted_prob = (neighbor_probs * weights).sum(dim=0)  # (k,)
                    voting_mask[cluster_mask][i] = voted_prob
                else:
                    # 如果没有邻域点，保持原始概率
                    voting_mask[cluster_mask][i] = part_mask[point_idx]

        # 对噪声点（cluster_id == -1），保持原始概率
        noise_mask = cluster_labels == -1
        if noise_mask.any():
            voting_mask[noise_mask] = part_mask[boundary_indices[noise_mask]]

        # 归一化
        voting_mask = F.softmax(voting_mask, dim=1)

        return voting_mask

    def forward(self, points, part_mask):
        """
        前向传播
        Args:
            points: (N, 3) 点云坐标，GPU tensor
            part_mask: (N, k) part概率，GPU tensor
        Returns:
            boundary_indices: 边界点索引
            voting_mask: 投票后的边界点概率
            cluster_labels: 聚类标签
        """
        # 1. 提取边界点
        #boundary_mask, boundary_indices = self.extract_boundary_points(points, part_mask)
        boundary_mask, boundary_indices = self.extract_boundary_points(points, part_mask, self.different_label_threshold)
        boundary_mask = boundary_mask.detach() * 1


        # 2. 空间聚类
        cluster_labels = self.spatial_clustering(points, boundary_indices)

        # 3. 局部投票
        voting_mask = self.local_voting(points, part_mask, boundary_indices, cluster_labels)
        cluster_labels += 1
        boundary_mask[boundary_indices] = cluster_labels
        return boundary_mask, boundary_indices, voting_mask


class LocalConsistencyVotingLoss(nn.Module):
    """
    局部一致性投票损失
    """

    def __init__(self, loss_type='kl', temperature=1.0):
        super(LocalConsistencyVotingLoss, self).__init__()
        self.loss_type = loss_type
        self.temperature = temperature

    def forward(self, part_mask, voting_mask, boundary_indices):
        """
        计算边界点处原始mask与投票mask之间的一致性损失
        Args:
            part_mask: (N, k) 原始part概率
            voting_mask: (M, k) 边界点投票概率
            boundary_indices: (M,) 边界点索引
        Returns:
            loss: scalar tensor
        """
        if len(boundary_indices) == 0:
            return torch.tensor(0.0, device=part_mask.device, requires_grad=True)

        # 提取边界点的原始概率
        boundary_part_mask = part_mask[boundary_indices]  # (M, k)

        if self.loss_type == 'kl':
            # KL散度损失
            log_boundary_mask = torch.log(boundary_part_mask + 1e-8)
            loss = F.kl_div(log_boundary_mask, voting_mask, reduction='batchmean')

        elif self.loss_type == 'mse':
            # MSE损失
            loss = F.mse_loss(boundary_part_mask, voting_mask)

        elif self.loss_type == 'cosine':
            # 余弦相似度损失
            cos_sim = F.cosine_similarity(boundary_part_mask, voting_mask, dim=1)
            loss = 1.0 - cos_sim.mean()

        elif self.loss_type == 'smooth_l1':
            # Smooth L1损失
            loss = F.smooth_l1_loss(boundary_part_mask, voting_mask)

        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        return loss











