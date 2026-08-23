import numpy as np
import plotly.graph_objects as go
from scipy.spatial.transform import Rotation
import json

Rotation.from_euler

def apply_transform(points, transform):
    homo_points = np.column_stack([points, np.ones(len(points))])
    transformed = (homo_points @ transform.T)[:, :3]
    return transformed

def compute_trs_umeyama(src, dst, with_scale=True):
    """
    src: np.array(N, 3)
    dst: np.array(N, 3)
    """
    assert src.shape == dst.shape
    N = src.shape[0]

    mean_src = np.mean(src, axis=0)
    mean_dst = np.mean(dst, axis=0)

    src_centered = src - mean_src
    dst_centered = dst - mean_dst

    cov = dst_centered.T @ src_centered / N
    U, D, Vt = np.linalg.svd(cov)

    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt

    if with_scale:
        var_src = np.sum(src_centered ** 2) / N
        S = np.sum(D) / var_src
    else:
        S = 1.0

    T = mean_dst - S * R @ mean_src

    H = np.eye(4)
    H[:3, :3] = S * R
    H[:3, 3] = T

    return H,T,R,S
def compute_trs_umeyama_wo_prune(src, dst, with_scale=True):
    src_points = np.array(src, dtype=np.float64)
    dst_points = np.array(dst, dtype=np.float64)
    H, T, R, S = compute_trs_umeyama(src_points, dst_points, with_scale)
    return H, T, R, S

def compute_trs_umeyama_with_prune(src, dst, with_scale=True, max_deviation_threshold=0.1, min_points=5):
    """
    src: np.array(N, 3)
    dst: np.array(N, 3)
    若最大偏差大于一定值，则删除点
    删除点的原则是，删除点之后，最大偏差减小得最多
    循环删除，直到最大偏差小于一定值，或者剩余只有5个点了
    在确定删除的点之后，打印删除的情况和删除后的最大偏差
    """
    src_points = np.array(src, dtype=np.float64)
    dst_points = np.array(dst, dtype=np.float64)
    removed_indices = []
    
    while True:
        H, T, R, S = compute_trs_umeyama(src_points, dst_points, with_scale)
        transformed = apply_transform(src_points, H)
        deviations = np.linalg.norm(transformed - dst_points, axis=1)
        max_deviation = np.max(deviations)
        
        if max_deviation <= max_deviation_threshold or len(src_points) <= min_points:
            if max_deviation > max_deviation_threshold:
                print(f"Warning: max_deviation_threshold not be optimized at {max_deviation_threshold}")
            print(f"删除完成:")
            print(f" - 剩余点数: {len(src_points)}")
            print(f" - 最大偏差: {max_deviation:.6f}")
            if removed_indices: print(f" - 删除的点索引: {removed_indices}")
            else: print(" - 未删除任何点")
            return H, T, R, S, removed_indices
        
        best_max_deviation = float('inf')
        best_index = -1
        for i in range(len(src_points)):
            temp_src = np.delete(src_points, i, axis=0)
            temp_dst = np.delete(dst_points, i, axis=0)
            temp_H, _, _, _ = compute_trs_umeyama(temp_src, temp_dst, with_scale)
            temp_transformed = apply_transform(temp_src, temp_H)
            temp_deviations = np.linalg.norm(temp_transformed - temp_dst, axis=1)
            temp_max_deviation = np.max(temp_deviations)
            if temp_max_deviation < best_max_deviation:
                best_max_deviation = temp_max_deviation
                best_index = i
        original_index = best_index
        if removed_indices:
            for removed_idx in removed_indices:
                if removed_idx < original_index:
                    original_index += 1
        removed_indices.append(original_index)
        print(f"删除{original_index:3d}, 剩余{len(src_points)-1}, 最大偏差{max_deviation:.6f} -> {best_max_deviation:.6f}")
        src_points = np.delete(src_points, best_index, axis=0)
        dst_points = np.delete(dst_points, best_index, axis=0)

def get_unity_clipboard_content(T,R,S):
    # unity的复制粘贴格式为:
    #   UnityEditor.TransformWorldPlacementJSON:{"position":{"x":-0.550000011920929,"y":-0.699999988079071,"z":-7.099999904632568},"rotation":{"x":-0.14778690040111543,"y":-0.017260564491152765,"z":0.0025796086993068458,"w":-0.9888651967048645},"scale":{"x":1.0,"y":1.0,"z":1.0}}
    # 根据以上数据，仿照实现一版，打印在命令行
    quat = Rotation.from_matrix(R).as_quat()
    unity_json = {
        "position": {"x": float(T[0])    , "y": float(T[1])    , "z": float(T[2])                          },
        "rotation": {"w": float(quat[0]) , "x": float(quat[1]) , "y": float(quat[2]) , "z": float(quat[3]) },
        "scale"   : {"x": float(S)       , "y": float(S)       , "z": float(S)                             }
    }
    print("\nUnity复制粘贴格式:")
    print(f"UnityEditor.TransformWorldPlacementJSON:{json.dumps(unity_json)}")

def print_unity_result(point_set1, point_set2, H,T,R,S): # p1:colmap变换到p2:unity
    transformed = apply_transform(point_set1, H)
    # print("旋转矩阵:", R)
    eular = Rotation.from_matrix(R).as_euler('zxy', degrees=True)
    max_d = np.max(np.linalg.norm(transformed - point_set2, axis=1))
    print("\n【最终结果】")
    print("最大偏差:", max_d)
    print(f"坐标平移: Vector3({T[0]},{T[1]},{T[2]})")
    print(f"旋转角度: Vector3({eular[1]},{eular[2]},{eular[0]})",)
    print(f"缩放比例: Vector3({S},{S},{S})",)
    return transformed

# 用plotly可视化点集
def plot_vis(point_set1, point_set2, H,T,R,S):

    transformed = apply_transform(point_set1, H)
    eular = Rotation.from_matrix(R).as_euler('zxy', degrees=True)
    print("坐标平移:", T)
    print("旋转矩阵:", R)
    print("缩放比例:", S)
    print("旋转角度:", eular)
    print("旋转角度(写入Unity顺序:)",eular[1],eular[2],eular[0])

    print("最大偏差:", np.max(np.linalg.norm(transformed - point_set2, axis=1)))
    print("匹配：蓝(set1) -> 红 <-> 绿(set2)")
    
    fig = go.Figure()
    # 添加点集1（蓝色）
    fig.add_trace(go.Scatter3d(
        x=point_set1[:, 0], y=point_set1[:, 1], z=point_set1[:, 2],
        mode='markers',
        marker=dict(size=5, color='blue'),
        name='原始点集1'
    ))

    # 添加变换后的点集1（红色）
    fig.add_trace(go.Scatter3d(
        x=transformed[:, 0], y=transformed[:, 1], z=transformed[:, 2],
        mode='markers',
        marker=dict(size=5, color='red'),
        name='变换后点集1'
    ))

    # 添加点集2（绿色）
    fig.add_trace(go.Scatter3d(
        x=point_set2[:, 0], y=point_set2[:, 1], z=point_set2[:, 2],
        mode='markers',
        marker=dict(size=5, color='green'),
        name='目标点集2'
    ))

    # 设置图表布局
    fig.update_layout(
        scene=dict(
            xaxis_title='X轴',
            yaxis_title='Y轴',
            zaxis_title='Z轴',
            aspectmode='data'  # 保持坐标轴比例一致
        ),
        title='3D点集变换可视化',
        margin=dict(l=0, r=0, b=0, t=30)
    )

    # 显示图形
    fig.show()