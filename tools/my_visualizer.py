import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib import cm
import torch

def create_matching_figure(data, b_id, override_color0=None, override_color1=None, 
                          cmap='viridis', mask_alpha=0.3, gap=10):
    """
    创建上下布局的匹配可视化图像，color1设为透明，无描边效果，且两张图之间有指定间隙
    
    参数:
        data: 包含匹配数据的字典
        b_id: 批次索引
        override_color0/override_color1: 可选的覆盖图像（PyTorch张量）
        cmap: matplotlib色彩映射名称
        mask_alpha: mask的透明度
        gap: color1和color0之间的像素间隙
    返回:
        拼接后的可视化图像（RGBA格式的numpy数组）
    """
    # 获取色彩映射
    colormap = cm.get_cmap(cmap)
    
    def process_image(img_tensor, alpha=255):
        """处理单个图像：转换为numpy、归一化、应用色彩映射，支持透明化"""
        # 转换为numpy数组 (格式: [C, H, W])
        img_np = img_tensor.cpu().detach().numpy()
        
        # 如果是3通道RGB图像，先转为灰度（取平均值）
        if img_np.shape[0] == 3:
            # 计算三通道平均值作为灰度值
            gray_np = np.mean(img_np, axis=0, keepdims=True)
        else:
            # 单通道直接使用
            gray_np = img_np
        
        # 归一化到0-1范围
        min_val = gray_np.min()
        max_val = gray_np.max()
        if max_val - min_val < 1e-8:
            gray_norm = np.zeros_like(gray_np)
        else:
            gray_norm = (gray_np - min_val) / (max_val - min_val)
        
        # 去除通道维度，变为[H, W]
        gray_norm = gray_norm.squeeze(0)
        
        # 应用色彩映射并转换为RGBA格式 (H, W, 4)
        mapped_rgba = (colormap(gray_norm) * 255).astype(np.uint8)
        
        # 如果需要透明化，设置alpha通道为较低值
        if alpha != 255:
            # 保留色彩但降低不透明度（alpha通道设为100，范围0-255）
            mapped_rgba[:, :, 3] = alpha
            
        return mapped_rgba
    
    # 处理第一幅图像（上方，设置为透明）
    if override_color1 is not None:
        color1_rgba = process_image(override_color1.squeeze(0), alpha=0)
        print("using override color 1 (top image, transparent)")
    else:
        color1_rgba = process_image(data['color1'][b_id], alpha=0)
    
    # 处理第二幅图像（下方）
    if override_color0 is not None:
        color0_rgba = process_image(override_color0.squeeze(0))
        print("using override color 0 (bottom image)")
    else:
        color0_rgba = process_image(data['color0'][b_id])
    
    # 应用mask（只在非透明图像上应用）
    if 'mask0' in data and data['mask0'] is not None:
        mask0 = data['mask0'][b_id].cpu().detach().numpy().squeeze()
        mask0 = np.where(mask0 > 0.5, 1, 0).astype(np.uint8)
        # 创建半透明的红色mask
        mask0_rgba = np.zeros_like(color0_rgba)
        mask0_rgba[:, :, 0] = 255  # 红色通道
        mask0_rgba[:, :, 3] = int(255 * mask_alpha)  # alpha通道
        # 混合mask
        color0_rgba = cv2.addWeighted(color0_rgba, 1, mask0_rgba, mask_alpha, 0)
    
    # 获取图像尺寸
    h1, w1 = color1_rgba.shape[:2]
    h0, w0 = color0_rgba.shape[:2]
    
    # 计算画布尺寸
    margin = 2
    w = max(w0, w1)  # 取最大宽度
    W = margin * 2 + w  # 总宽度
    # 总高度 = 上边距 + 上方图像高度 + 自定义间隙 + 下方图像高度 + 下边距
    H = margin + h1 + gap + h0 + margin
    
    # 创建白色背景的RGBA画布
    out = np.ones((H, W, 4), np.uint8) * 255  # 白色背景，完全不透明
    
    # 定义图像位置 - 无描边
    # 上方图像位置
    top_y = margin
    top_x = margin
    out[top_y:top_y+h1, top_x:top_x+w1] = color1_rgba
    
    # 下方图像位置（上方图像 + 间隙）
    bottom_y = top_y + h1 + gap
    bottom_x = margin
    out[bottom_y:bottom_y+h0, bottom_x:bottom_x+w0] = color0_rgba
    
    # 获取关键点和匹配信息
    kpts1 = data['mkpts1_f'].cpu().detach().numpy()  # 上方图像的关键点
    kpts0 = data['mkpts0_f'].cpu().detach().numpy()  # 下方图像的关键点
    inliers = data['inliers']
    
    # 绘制匹配点（只绘制内点，无描边）
    mkpts1, mkpts0 = np.round(kpts1).astype(int), np.round(kpts0).astype(int)
    
    for (x1, y1), (x0, y0) in zip(mkpts1[inliers], mkpts0[inliers]):
        # 绿色表示匹配点，无描边（通过线宽参数控制）
        c = (0, 255, 0, 255)  # RGBA格式，完全不透明
        
        # 上方图像的点 - 填充圆，无描边
        top_point_y = top_y + y1
        top_point_x = top_x + x1
        cv2.circle(out, (top_point_x, top_point_y), 3, c, -1, lineType=cv2.LINE_AA)
        
        # 下方图像的点 - 填充圆，无描边
        bottom_point_y = bottom_y + y0
        bottom_point_x = bottom_x + x0
        cv2.circle(out, (bottom_point_x, bottom_point_y), 3, c, -1, lineType=cv2.LINE_AA)
        
        # 绘制匹配线 - 无描边效果
        cv2.line(out, (top_point_x, top_point_y), (bottom_point_x, bottom_point_y), 
                 c, 1, lineType=cv2.LINE_AA)
    
    return out