import json
import numpy as np
import trimesh
import sys
from tqdm import tqdm, trange
import torch
import numpy as np
from typing import Any, Dict, List, Union
from trimesh.creation import cylinder, icosphere

def load_data(path):
    with open(path, 'r') as f:
        data = json.load(f)
    return data

def tensor_to_list(obj: Any) -> Union[Dict, List, Any]:
    if isinstance(obj, torch.Tensor): return obj.cpu().tolist()  # 将tensor移到CPU并转换为列表
    if isinstance(obj, np.ndarray)  : return obj.tolist()  # 将NumPy数组转换为列表
    if isinstance(obj, dict)        : return {k: tensor_to_list(v) for k, v in obj.items()}
    if isinstance(obj, list) or isinstance(obj, tuple):return [tensor_to_list(item) for item in obj]
    return obj

def normalize_confidences(confs):
    confs = [c.item() if hasattr(c, "item") else c for c in confs]
    confs = np.array(confs)
    min_c, max_c = confs.min(), confs.max()
    return (confs - min_c) / (max_c - min_c + 1e-6)

def export_gltf_colored_points_torch(points, confs, output_path,
                            point_radius=0.02):
    scene = trimesh.Scene()
    confs_norm = normalize_confidences(confs)
    for i in trange(len(points)):
        point = points[i]
        conf = confs_norm[i]
        color = (np.array([1 - conf, conf, 0.0, 1.0]) * 255).astype(np.uint8)
        sphere = icosphere(subdivisions=2, radius=point_radius)
        sphere.apply_translation(point)
        sphere.visual.vertex_colors = np.tile(color, (sphere.vertices.shape[0], 1))
        scene.add_geometry(sphere)

    scene.export(output_path)
    print(f"✅ 已导出：{output_path}")

def export_gltf_colored_points(data, output_path,
                            point_radius=0.02):
    scene = trimesh.Scene()

    confs = [item['conf'] for item in data]
    confs_norm = normalize_confidences(confs)

    for i, item in enumerate(tqdm(data, desc="points")):
        p0 = np.array(item['unity']['3d'])
        p1 = np.array(item['colmap']['3d'])
        conf = confs_norm[i]

        # 颜色从红到绿
        color = (np.array([1 - conf, conf, 0.0, 1.0]) * 255).astype(np.uint8)

        # 添加两端点球体
        for p in [p0, p1]:
            sphere = icosphere(subdivisions=2, radius=point_radius)
            sphere.apply_translation(p)
            sphere.visual.vertex_colors = np.tile(color, (sphere.vertices.shape[0], 1))
            scene.add_geometry(sphere)

        # # 添加灰色线段（细 cylinder）
        # vec = p1 - p0
        # length = np.linalg.norm(vec)
        # if length > 0:
        #     # 创建细 cylinder 并定向
        #     axis = vec / length
        #     cyl = cylinder(radius=line_radius, height=length, sections=6)
        #     cyl.apply_translation([0, 0, length / 2])
        #     T = trimesh.geometry.align_vectors([0, 0, 1], axis)
        #     cyl.apply_transform(T)
        #     cyl.apply_translation(p0)

        #     gray = np.array([150, 150, 150, 100], dtype=np.uint8)  # 半透明灰
        #     cyl.visual.vertex_colors = np.tile(gray, (cyl.vertices.shape[0], 1))
        #     scene.add_geometry(cyl)

    scene.export(output_path)
    # 转一个无tensor的data
    
    with open(f"{output_path}.json", 'w') as f:
        json.dump(tensor_to_list(data), f)
    print(f"✅ 已导出：{output_path}")

def export_gltf_colored_points_with_lines(data, output_path,
                                          point_radius=0.02,
                                          line_radius=0.005):
    scene = trimesh.Scene()

    confs = [item['conf'] for item in data]
    confs_norm = normalize_confidences(confs)

    for i, item in enumerate(data):
        p0 = np.array(item['unity']['3d'])
        p1 = np.array(item['colmap']['3d'])
        conf = confs_norm[i]

        # 颜色从红到绿
        color = (np.array([1 - conf, conf, 0.0, 1.0]) * 255).astype(np.uint8)

        # 添加两端点球体
        for p in [p0, p1]:
            sphere = icosphere(subdivisions=2, radius=point_radius)
            sphere.apply_translation(p)
            sphere.visual.vertex_colors = np.tile(color, (sphere.vertices.shape[0], 1))
            scene.add_geometry(sphere)

        # 添加灰色线段（细 cylinder）
        vec = p1 - p0
        length = np.linalg.norm(vec)
        if length > 0:
            # 创建细 cylinder 并定向
            axis = vec / length
            cyl = cylinder(radius=line_radius, height=length, sections=6)
            cyl.apply_translation([0, 0, length / 2])
            T = trimesh.geometry.align_vectors([0, 0, 1], axis)
            cyl.apply_transform(T)
            cyl.apply_translation(p0)

            gray = np.array([150, 150, 150, 100], dtype=np.uint8)  # 半透明灰
            cyl.visual.vertex_colors = np.tile(gray, (cyl.vertices.shape[0], 1))
            scene.add_geometry(cyl)

    scene.export(output_path)
    print(f"✅ 已导出：{output_path}")

def export_lines_gltf(data, output_path):
    vertices = []
    segments = []
    point_colors = []

    confs = [entry["conf"] for entry in data]
    confs_norm = normalize_confidences(confs)

    for i, entry in enumerate(data):
        p0 = entry["unity"]["3d"]
        p1 = entry["colmap"]["3d"]
        conf = confs_norm[i]
        color = [1 - conf, conf, 0.0, 1.0]  # RGBA, 红到绿

        start_idx = len(vertices)
        vertices.append(p0)
        vertices.append(p1)

        segments.append([start_idx, start_idx + 1])
        point_colors.append(color)
        point_colors.append(color)

    vertices_np = np.array(vertices)
    segments_np = np.array(segments)

    # 创建 Path3D（线段）
    path = trimesh.load_path(vertices_np[segments_np])

    # 创建点云用于显示颜色
    colors_np = (np.array(point_colors) * 255).astype(np.uint8)
    pointcloud = trimesh.points.PointCloud(vertices_np, colors=colors_np)

    # 合成场景
    scene = trimesh.Scene()
    scene.add_geometry(path)
    scene.add_geometry(pointcloud)
    scene.export(output_path)

    print(f"✅ 成功导出到 {output_path}")

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("用法: python export_gltf_points_lines.py input.json output.glb")
        sys.exit(1)

    input_json = sys.argv[1]
    output_glb = sys.argv[2]

    data = load_data(input_json)
    data = [dict(item, conf=item['conf'].item() if hasattr(item['conf'], 'item') else item['conf']) for item in data]
    export_gltf_colored_points_with_lines(data, output_glb)
