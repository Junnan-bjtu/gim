import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

import sys
import cv2
import json
import warnings
import numpy as np
import matplotlib.pyplot as plt
import torchvision.transforms.functional as F

from tqdm import tqdm
from jupyter_paint_segment import SegmentWidget

from PIL import Image
from os.path import join
from typing import Literal
from scipy.ndimage import sobel
from scipy.spatial.transform import Rotation
from depthanythingv2.depth_anything_v2.dpt import DepthAnythingV2
from networks.roma.roma import RoMa
from networks.loftr.loftr import LoFTR
from networks.loftr.misc import lower_config
from networks.loftr.config import get_cfg_defaults
from networks.lightglue.superpoint import SuperPoint
from networks.dkm.models.model_zoo.DKMv3 import DKMv3
from networks.lightglue.models.matchers.lightglue import LightGlue

from tools import get_padding_size
from demo import fast_make_matching_figure, fast_make_matching_overlay, make_matching_figure_no_gap
from demo import resize_image, preprocess, compute_geom, wrap_images, plot_images, fig2im

from my_colmap_loader import my_camera_params_loader, my_find_camera_params
from my_homo_calc import compute_trs_umeyama_with_prune, print_unity_result

import torch
device = 'cuda' if torch.cuda.is_available() else 'cpu'

import gradio as gr
import tempfile
import threading

import time, datetime
current_time = lambda : datetime.datetime.now().strftime("%y_%m_%d-%H_%M_%S")
debug_log = False
using_sam = True
pre_sam = True
current_time_str = None

def set_using_sam(value):
    global using_sam
    using_sam = value

def set_pre_sam(value):
    global pre_sam
    pre_sam = value

def display_npimage(img):
    plt.imshow(img)
    plt.axis('off')
    plt.show()

def set_current_time():
    global current_time_str
    current_time_str = f"{current_time()}"

set_current_time()


def draw_mask_gradio(img, brush_radius=20):
    """
    在 Gradio 网页上标注图像 mask，提交后返回 numpy mask（255/0）。
    
    参数：
        img: Image
        brush_radius: 画笔粗细，默认 20
    
    返回：
        mask: numpy.ndarray (H, W)，值为 0 或 255
    """
    result = {'mask': None}
    done = threading.Event()

    def annotate_mask(img, mask):
        if mask is None:
            return "请先标注再提交"

        mask_img = mask["mask"] if isinstance(mask, dict) else mask
        mask_np = np.array(mask_img.convert("L"))

        result['mask'] = np.where(mask_np > 0, 255, 0).astype(np.uint8)
        done.set()
        return "标注提交成功！窗口可关闭"


    img = img.convert("RGB")

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        img.save(tmp.name)
        image_url = tmp.name

    def launch_ui():
        with gr.Blocks() as demo:
            with gr.Row():
                image = gr.Image(
                    value=image_url, tool="sketch", type="pil", image_mode="RGB", label="标注需要删除的点"
                )
            submit_btn = gr.Button("提交标注")
            submit_btn.click(
                fn=lambda : "上传中...",
                outputs=submit_btn,
            ).then(
                fn=annotate_mask, 
                inputs=[image, image],
                outputs=submit_btn
            )

        demo.launch(share=False, inbrowser=True)

    # 启动 UI（阻塞直到完成）
    launch_thread = threading.Thread(target=launch_ui)
    launch_thread.start()
    done.wait()  # 等待用户提交
    manual_mask = result['mask'] # np.ndarray, shape=(1024,2048)
    mid_point = manual_mask.shape[1] // 2
    left_mask = ~manual_mask[:, :mid_point]   # 左半部分
    right_mask = ~manual_mask[:, mid_point:]  # 右半部分
    return left_mask, right_mask


# region Depth Image

class DepthImage():
    def __init__(self, path:str, width:int=None, height:int=None, camera_path = None, images_path = None, rgb_path = None):
        self._pil    = None
        self._raw    = None
        self._cv2    = None
        self._Q      = None #默认为Pinhole模型, qw,qx,qy,qz
        self._T      = None #默认为Pinhole模型, tx,ty,tz
        self._intr   = None #默认为Pinhole模型, fx,fy,cx,cy
        self._width  = None #默认为Pinhole模型, Width , 比传入的参数优先使用
        self._height = None #默认为Pinhole模型, Height, 比传入的参数优先使用
        self._rgb    = None #用RGB进行匹配时用这个
        
        # 若为colmap格式，需要读取cameras.txt和images.txt, 否则按照之前的读取
        if images_path is not None: self._read_colmap_cameras_images(path, camera_path, images_path)
        else: self._read_camera(path, camera_path)

        # 加载深度图
        self._manual_mask = None
        self._sam_mask = None
        if path is None: return
        elif path.endswith(".raw"):
            self._raw = self._read_raw_depth(path, width, height)
            self._sam_mask  = self.read_sam_mask(path)
            self._grad_mask = self.mask_by_gradient()
            self._cv2 = self._get_cv2_rgba()
        else:
            self._raw = None
            self._grad_mask = None
            self._sam_mask  = self.read_sam_mask(path)
            self._cv2 = self._read_cv2_depth(path)
        self._preprocess()

        # 加载RGB图（optional），加载后匹配点的获取使用RGB图
        if rgb_path is not None: self._rgb=self._read_cv2_depth(rgb_depth)

    def rgb_domain_addup(self, rgb_path):
        self._rgb=self._read_cv2_depth(rgb_path)
        print(f"RGB DOMAIN LOADED: {rgb_path}")
        self._preprocess()


    def _read_colmap_cameras_images(self, depth_path, cameras_path, images_path):
        assert os.path.isfile(cameras_path), f"[Error] No Camera File: [{cameras_path}]"
        assert os.path.isfile(images_path) , f"[Error] No Camera File: [{images_path}]"
        camera_param = my_find_camera_params(cameras_path, images_path, depth_path)
        if camera_param is None:
            print(f"[Warning] No camera data for: [{depth_image_name}]")
            return
        self._type = camera_param["model"]
        self._width, self._height = camera_param["width"], camera_param["height"]
        self._w2c = camera_param["w2c"]
        self._intr = camera_param["intr"]
        pass

    def _read_camera(self, image_path, camera_path):
        if camera_path is None: camera_path = image_path + ".txt"
        if not os.path.isfile(camera_path):
            print(f"[Warning] No Camera File: [{camera_path}]")
            return
        with open(camera_path, "r") as f:
            for line in f:
                if line.startswith('#'): continue
                parts = line.strip().split()
                if len(parts) >= 14:
                    if not image_path.split("/")[-1] == parts[0]: continue
                    try:
                        self._type = parts[1]
                        self._width, self._height = int(parts[2]), int(parts[3]),
                        self._intr = (float(parts[4]),float(parts[5]),float(parts[6]),float(parts[7]))
                        if self._type == "Pinhole":
                            self._wxyz = (float(parts[8]),float(parts[9]),float(parts[10]),float(parts[11]))
                            self._xyz  = (float(parts[12]),float(parts[13]),float(parts[14]))
                        elif self._type == "Unity":
                            self._rx, self._ry, self._rz = float(parts[8]),float(parts[9]),float(parts[10])
                            self._xyz  = (float(parts[11]),float(parts[12]),float(parts[13]))
                    except:
                        print(f"[Warning] Read {camera_path} failed.")
                        self._width, self._height, self._intr, self._wxyz, self._xyz = None,None,None,None,None
                    finally:
                        return
            print(f"[Warning] No camera data for: [{image_path}]")

    def _preprocess(self, grayscale: bool = False, resize_max: int = None, dfactor: int = 8):
        image = self._cv2.astype(np.float32, copy=False)
        if self._rgb is not None: image=self._rgb.astype(np.float32, copy=False)
        size = image.shape[:2][::-1]
        scale = np.array([1.0, 1.0])

        if resize_max:
            scale = resize_max / max(size)
            if scale < 1.0:
                size_new = tuple(int(round(x*scale)) for x in size)
                image = resize_image(image, size_new, 'cv2_area')
                scale = np.array(size) / np.array(size_new)

        if grayscale:
            assert image.ndim == 2, image.shape
            image = image[None]
        else:
            image = image.transpose((2, 0, 1))  # HxWxC to CxHxW
        image = torch.from_numpy(image / 255.0).float()

        # assure that the size is divisible by dfactor
        size_new = tuple(map(
                lambda x: int(x // dfactor * dfactor),
                image.shape[-2:]))
        self.image = F.resize(image, size=size_new).to(device)[None] # B=1，C=4，H，W
        self.scale = np.array(size) / np.array(size_new)[::-1]
        def check_image_range(img):
            min_val = img.min().item()
            max_val = img.max().item()
            avg_val = img.mean().item()
            print(f"Image value range: [{min_val:.4f}, {max_val:.4f}], avg = {avg_val:.4f}]")
        check_image_range(self.image)
        return self.image, self.scale

    def _read_cv2_depth(self, path):
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None: raise ValueError(f'Cannot read image {path}.')
        if len(image.shape) == 2: image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGBA)
        elif image.shape[2] == 3: image = cv2.cvtColor(image, cv2.COLOR_BGR2RGBA)
        elif image.shape[2] == 4:
            b,g,r,a = cv2.split(image)
            image = cv2.merge([r,g,b,a])
        else: raise ValueError(f"Unsupported image format with {image.shape} shape")
        return image
    
    def _get_cv2_rgba(self, max_depth = 15):
        """
        将 float32 深度图转换为 RGBA 彩图（深度越远越亮），返回 np.ndarray 对象。
        背景透明（即 depth == 0）。
        在归一化时排除透明区域。
        有缓存时返回缓存。
        """
        if self._cv2 is not None: return self._cv2
        
        h, w = self.get_size()
        depth = self._raw.copy()
        
        depth[depth <= 1e-4] = 0
        if max_depth is None: max_depth = np.max(depth[depth > 0])
        norm = np.clip(depth / max_depth, 0, 1)
        gray = (norm * 255).astype(np.uint8)
        
        alpha = (depth > 1e-4).astype(np.uint8) * 255
        rgba = cv2.merge([gray, gray, gray, alpha])
        # rgba = np.flipud(rgba)
        self._cv2 = rgba
        return self._cv2

    def read_sam_mask(self, path):
        mask_path = path.replace(".png", "_mask.png")
        mask_path = path.replace(".raw", "_mask.png")
        if os.path.isfile(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = mask / 255.0
            print(f"[INFO] Mask: {mask_path} Loaded")
            return mask
        else: 
            print(f"[INFO] Mask: {mask_path} Not Found")
            return None

    def _read_raw_depth(self, path, width, height):
        """
        读取 Unity 导出的 RFloat 深度图 raw 文件，返回 shape 为 (H, W) 的 float32 数组。
        """
        data = np.fromfile(path, dtype=np.float32)
        if self._width is not None and self._height is not None and data.size == self._width * self._height:
            return data.reshape((self._height, self._width))
        if width is not None and height is not None and data.size != width * height:
            raise ValueError(f"Data size mismatch f{data.size}. Check width ({width}) / height ({height}).")
        self._width, self._height = width, height

        return data.reshape((height, width))

    def get_depth_at2(self, x, y, threshold=1e-7):
        """
        给定像素 (x, y)，返回 (是否有物体, 深度值)。
        支持浮点坐标，计算5*5像素范围内最大值；均没有物体则返回False,None。
        """
        h, w = self.get_size()
        
        # 边界检查
        if not (0 <= x <= w-1 and 0 <= y <= h-1):
            raise ValueError(f"Pixel out of bounds: {(x,y)} not in {(w,h)}")
            
        # 获取5x5邻域内的所有整数坐标
        x_min = max(0  , int(np.floor(x - 2)))
        x_max = min(w-1, int(np.floor(x + 2)))
        y_min = max(0  , int(np.floor(y - 2)))
        y_max = min(h-1, int(np.floor(y + 2)))
        if self._raw is not None:
            neighborhood = self._raw[y_min:y_max+1, x_min:x_max+1]
            valid_depths = neighborhood[neighborhood > threshold]
            if len(valid_depths) == 0: return False, None
            return True, np.max(valid_depths)
            
        else:
            neighborhood = self._cv2[y_min:y_max+1, x_min:x_max+1, 3]
            valid_pixels = neighborhood > 0
            if not np.any(valid_pixels): return False, None
            depth_values = self._cv2[y_min:y_max+1, x_min:x_max+1, 0][valid_pixels] / 255.0
            return True, np.max(depth_values)
        
    def get_depth_at(self, x, y, threshold=1e-5):
        """
        给定像素 (x, y)，返回 (是否有物体, 深度值)。
        支持浮点坐标，使用双线性插值计算深度值。
        优化边缘处理：先判断点是否含物体，若不含则直接返回；若含物体则忽略插值中的0值
        """
        h, w = self.get_size()
        if isinstance(x, torch.Tensor): x = x.item()
        if isinstance(y, torch.Tensor): y = y.item()
        # 边界检查
        if not (0 <= x <= w-1 and 0 <= y <= h-1):
            raise ValueError(f"Pixel out of bounds: {(x,y)} not in {(w,h)}")
            
        if self._raw is not None:
            # 先检查四个角点是否含物体
            x0, y0 = int(np.floor(x)), int(np.floor(y))
            x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
            
            # 获取四个邻近点的值和是否有物体
            points = [
                (y0, x0), (y0, x1), 
                (y1, x0), (y1, x1)
            ]
            values = []
            has_objects = []
            for py, px in points:
                val = self._raw[py, px]
                has_obj = val > threshold
                if               self._grad_mask is not None: has_obj = has_obj and self._grad_mask[py, px]
                if using_sam and self._sam_mask  is not None: has_obj = has_obj and self._sam_mask[py, px]
                values.append(val)
                has_objects.append(has_obj)
            
            # 如果四个点都不含物体，直接返回
            if not any(has_objects):
                return False, 0.0
                
            # 双线性插值，忽略不含物体的点
            dx = x - x0
            dy = y - y0
            weights = [
                (1 - dx) * (1 - dy),  # q11
                dx * (1 - dy),        # q21
                (1 - dx) * dy,        # q12
                dx * dy               # q22
            ]
            
            # 只计算含物体点的加权平均
            total_weight = 0.0
            depth = 0.0
            for i in range(4):
                if has_objects[i]:
                    depth += values[i] * weights[i]
                    total_weight += weights[i]
            
            if total_weight > 0:
                depth /= total_weight
                return True, depth
            return False, 0.0
        else:
            # 对_cv2图像的处理也做类似优化
            x0, y0 = int(np.floor(x)), int(np.floor(y))
            x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
            
            # 获取四个邻近点的深度和alpha值
            points = [
                (y0, x0), (y0, x1), 
                (y1, x0), (y1, x1)
            ]
            depths = []
            alphas = []
            for py, px in points:
                d = self._cv2[py, px, 0] / 255.0
                a = self._cv2[py, px, 3] > 0
                depths.append(d)
                alphas.append(a)
            
            # 如果四个点都不含物体，直接返回
            if not any(alphas):
                return False, 0.0
                
            dx = x - x0
            dy = y - y0
            weights = [
                (1 - dx) * (1 - dy),
                dx * (1 - dy),
                (1 - dx) * dy,
                dx * dy
            ]
            
            # 只计算含物体点的加权平均
            total_weight = 0.0
            depth = 0.0
            for i in range(4):
                if alphas[i]:
                    depth += depths[i] * weights[i]
                    total_weight += weights[i]
            
            if total_weight > 0:
                depth /= total_weight
                return True, depth
            return False, 0.0

    def get_size(self):
        if hasattr(self, "_raw") and self._raw is not None: return self._raw.shape
        else: return self._cv2.shape[:2]

    def get_pil_rgba(self):
        """
        将 float32 深度图转换为 RGBA 彩图（深度越远越亮），返回 PIL.Image 对象。
        背景透明（即 depth == 0）。
        在归一化时排除透明区域。
        有缓存时返回缓存。
        """
        if self._pil is not None: return self._pil
            
        if self._raw is not None:
            # 处理_raw数据
            h, w = self._raw.shape
            depth = self._raw.copy()
            depth[depth <= 1e-4] = 0
            max_depth = np.max(depth[depth > 0])
            norm = np.clip(depth / max_depth, 0, 1)
            gray = (norm * 255).astype(np.uint8)
            alpha = (depth > 1e-4).astype(np.uint8) * 255
            rgba = np.stack([gray, gray, gray, alpha], axis=-1)
            # rgba = np.flipud(rgba)  # 保持与之前一致的上下翻转
        else:
            # 处理_cv2数据
            rgba = self._cv2.copy()
            if rgba.shape[2] == 3:  # 如果是RGB图，添加alpha通道
                alpha = np.ones((rgba.shape[0], rgba.shape[1], 1), dtype=np.uint8) * 255
                rgba = np.concatenate([rgba, alpha], axis=2)
            elif rgba.shape[2] == 1:  # 如果是灰度图，转换为RGBA
                rgba = cv2.cvtColor(rgba, cv2.COLOR_GRAY2RGBA)
        
        self._pil = Image.fromarray(rgba, mode='RGBA')
        return self._pil

    def load_from_cv2depth(cv2depth: np.ndarray):
        depth_image = DepthImage(None)
        if len(cv2depth.shape) == 2: cv2depth = cv2.cvtColor(cv2depth, cv2.COLOR_GRAY2RGBA)
        elif cv2depth.shape[2] == 3: cv2depth = cv2.cvtColor(cv2depth, cv2.COLOR_BGR2RGBA)
        elif cv2depth.shape[2] == 4: pass
        else: raise ValueError(f"Unsupported image format with {cv2depth.shape} shape")
        depth_image._cv2 = depth_image._preprocess(cv2depth)

    def get_rgb_depth(self, bgcolor=[0,0,0], show_sam_mask = False, show_grad_mask=False):
        if not hasattr(self, 'image'): raise AttributeError("图像未初始化，请先调用_preprocess方法")
        img = self.image

        # 确保bgcolor是正确的设备上的tensor
        bgcolor = torch.tensor(bgcolor, device=img.device)
        if len(bgcolor.shape) == 1: bgcolor = bgcolor.view(1, 3, 1, 1)
        alpha_mask = img[:, 3:, :, :] > 0
        
        img_rgb = img[:, :3, :, :]
        img_rgb = img_rgb * alpha_mask + bgcolor * (~alpha_mask)

        if pre_sam and self._sam_mask is not None and show_sam_mask:
            # if pre_sam: print(f"get_rgb_depth: Using Pre Sam: True")
            # if show_sam_mask: print("get_rgb_depth: Visualize Sam Mask True")
            sam_mask = torch.from_numpy(self._sam_mask).float().to(img.device)
            sam_mask = sam_mask.view(1, 1, *sam_mask.shape)
            sam_mask = sam_mask.expand(-1, 3, -1, -1)
            img_rgb = img_rgb * sam_mask + bgcolor * (1-sam_mask)
        else: 
            if pre_sam == False: print(f"get_rgb_depth: Using Pre Sam: False")
            if show_sam_mask == False: print("get_rgb_depth: Visualize Sam Mask False")
            if self._sam_mask is None: print("get_rgb_depth: Sam Mask is None")

        # 如果需要显示grad mask，将有效区域（mask为True的区域）显示为蓝色
        if show_grad_mask and hasattr(self, '_grad_mask'):
            # 将gradient_mask转换为与img_rgb相同设备的tensor
            gradient_mask = torch.from_numpy(self._grad_mask).to(img.device)
            # 扩展维度以匹配img_rgb的形状：[B, C, H, W]
            gradient_mask = gradient_mask.view(1, 1, *gradient_mask.shape)
            gradient_mask = gradient_mask.expand(-1, 3, -1, -1)
            
            # 创建蓝色遮罩 [0, 0, 1]
            blue_mask = torch.zeros_like(img_rgb)
            blue_mask[:, 2:3, :, :] = 1.0  # 将蓝色通道设为1
            
            # 在有效区域（gradient_mask为True）应用蓝色遮罩
            # 使用alpha混合让原图仍然可见
            alpha = 0.3  # 蓝色的透明度
            img_rgb = img_rgb * (1 - alpha * gradient_mask) + blue_mask * (alpha * gradient_mask) 

        return img_rgb

    def get_3d_colmap(self, x, y, threshold=1e-7):
        has_obj, d = self.get_depth_at(x, y, threshold)
        if not has_obj: return False, None
        fx, fy, cx, cy = self._intr

        # 计算相机坐标系下的3D点
        x_norm = (x - cx) / fx
        y_norm = (y - cy) / fy
        p_camera = np.array([x_norm * d, y_norm * d, d])
        
        R = self._w2c[:3, :3]  # 提取旋转部分
        t = self._w2c[:3, 3]   # 提取平移部分
        
        # 计算世界坐标系下的3D点 (w2c的逆变换)
        p_world = np.linalg.inv(R) @ (p_camera - t)
        return True, p_world

    def get_3d(self, x, y, threshold=1e-7):
        has_obj, d = self.get_depth_at(x, y, threshold)
        if not has_obj: return False, None
            
        qw, qx, qy, qz = self._wxyz
        fx, fy, cx, cy = self._intr
        x_norm, y_norm = (x - cx) / fx, (y - cy) / fy
        X_c, Y_c, Z_c = d * x_norm, d * y_norm, d

        R = np.array([
            [1 - 2 * qy * qy - 2 * qz * qz,     2 * qx * qy - 2 * qz * qw,     2 * qx * qz + 2 * qy * qw],
            [    2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz,     2 * qy * qz - 2 * qx * qw],
            [    2 * qx * qz - 2 * qy * qw,     2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy]
        ])
        p_camera = np.array([X_c, Y_c, Z_c])
        p_world = R @ p_camera + np.array(self._xyz)
        return True, p_world

    def get_3d2(self, x, y, threshold=1e-7):
        has_obj, d = self.get_depth_at2(x, y, threshold)
        if not has_obj: return False, None
            
        qw, qx, qy, qz = self._wxyz
        fx, fy, cx, cy = self._intr
        x_norm, y_norm = (x - cx) / fx, (y - cy) / fy
        X_c, Y_c, Z_c = d * x_norm, d * y_norm, d
        
        R = np.array([
            [1 - 2 * qy * qy - 2 * qz * qz,     2 * qx * qy - 2 * qz * qw,     2 * qx * qz + 2 * qy * qw],
            [    2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz,     2 * qy * qz - 2 * qx * qw],
            [    2 * qx * qz - 2 * qy * qw,     2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy]
        ])
        p_camera = np.array([X_c, Y_c, Z_c])
        p_world = R @ p_camera + np.array(self._T)
        return True, p_world
    
    def get_3d3(self, x, y, threshold=1e-7):
        """
        给定像素 (x, y)，返回 (是否有物体, 3D世界坐标)。
        使用从colmap的w2c矩阵计算得到的_wxyz(旋转四元数)和_xyz(平移向量)参数。
        """
        has_obj, d = self.get_depth_at2(x, y, threshold)
        if not has_obj: return False, None
            
        qw, qx, qy, qz = self._wxyz
        fx, fy, cx, cy = self._intr
        
        # 计算相机坐标系下的3D点
        x_norm = (x - cx) / fx
        y_norm = (y - cy) / fy
        X_c = d * x_norm
        Y_c = d * y_norm
        Z_c = d
        p_camera = np.array([X_c, Y_c, Z_c])
        
        # 从四元数构建旋转矩阵 (c2w)
        R = np.array([
            [1 - 2 * qy * qy - 2 * qz * qz,     2 * qx * qy - 2 * qz * qw,     2 * qx * qz + 2 * qy * qw],
            [    2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz,     2 * qy * qz - 2 * qx * qw],
            [    2 * qx * qz - 2 * qy * qw,     2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy]
        ])
        
        # 计算世界坐标系下的3D点 (w2c的逆变换)
        p_world = R.T @ (p_camera - np.array(self._xyz))
        return True, p_world
    
    def _get_3d_depth_refine(self, x, y, threshold=1e-7): # 无使用
        """
        给定像素 (x, y)，返回 (是否有物体, 3D世界坐标)。
        使用从colmap的w2c矩阵计算得到的_wxyz(旋转四元数)和_xyz(平移向量)参数。
        """
        has_obj, d = self.get_depth_at(x, y, threshold)
        if not has_obj: return False, None
            
        qw, qx, qy, qz = self._wxyz
        fx, fy, cx, cy = self._intr
        x_norm, y_norm = (x + 0.5 - cx) / fx, (y + 0.5 - cy) / fy
        X_c, Y_c, Z_c = d * x_norm, d * y_norm, d

        R = np.array([
            [1 - 2 * qy * qy - 2 * qz * qz,     2 * qx * qy - 2 * qz * qw,     2 * qx * qz + 2 * qy * qw],
            [    2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz,     2 * qy * qz - 2 * qx * qw],
            [    2 * qx * qz - 2 * qy * qw,     2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy]
        ])
        p_camera = np.array([X_c, Y_c, Z_c])
        p_world = R @ p_camera + np.array(self._xyz)
        ray_world = (p_world - p_camera)
        ray_world = ray_world / np.linalg.norm(ray_world)
        if isinstance(d, torch.Tensor): d = d.item()
        p_world_fixed = p_camera + ray_world * d  # d 为已知的真实深度
        return True, p_world_fixed

    def get_3d_unity_bak(self, x, y, threshold=1e-7) -> np.ndarray:
        """
        x,y: 点在图片上的像素坐标
        cam_xyz: 相机在世界坐标系下的位置
        cam_rx, cam_ry, cam_rz: 相机的旋转角度（绕x和y轴），以角度为单位
        f, cx, cy: 相机的焦距、相机的主点坐标，像素

        函数功能：计算图片像素坐标位置在世界坐标系下的三维坐标，单位米
        """
        def unity_euler_to_matrix(z_deg, x_deg, y_deg):
            return Rotation.from_euler('zxy', [z_deg, x_deg, y_deg], degrees=True).as_matrix()
        has_obj, d = self.get_depth_at(x, y, threshold)
        if not has_obj: return False, None

        f = self._intr[0]
        cx = self._intr[2]
        cy = self._intr[3]
        cam_xyz = self._xyz
        cam_rz, cam_rx, cam_ry = self._rz, self._rx, self._ry
        cam_pos = np.array(cam_xyz)
        x_cam = (x + 0.5 - cx) * d / f
        y_cam = (cy - y - 0.5) * d / f  # 注意这里翻转了y坐标
        z_cam = d

        # 创建相机坐标系下的点
        p_camera = np.array([x_cam, y_cam, z_cam])
        
        # 转换到世界坐标系
        R = unity_euler_to_matrix(cam_rz, cam_rx, cam_ry)
        p_world = R @ p_camera + cam_pos

        # get_depth_at的结果是正确的。相机坐标和答案坐标距离确实是这个值
        # 重投影后，角度值没问题，但是深度值和实际差别比较大。因此需要纠正深度偏差。
        ray_world = (p_world - cam_pos)
        ray_world = ray_world / np.linalg.norm(ray_world)
        if isinstance(d, torch.Tensor): d = d.item()
        p_world_fixed = cam_pos + ray_world * d  # d 为你已知的真实深度（8.981）
        return True, p_world_fixed

    def get_3d_unity(self, x, y, threshold=1e-7) -> np.ndarray:
        def unity_euler_to_matrix(z_deg, x_deg, y_deg):
            return Rotation.from_euler('zxy', [z_deg, x_deg, y_deg], degrees=True).as_matrix()

        has_obj, d = self.get_depth_at(x, y, threshold)
        if not has_obj:
            return False, None

        f = self._intr[0]
        cx = self._intr[2]
        cy = self._intr[3]
        cam_xyz = self._xyz
        cam_rz, cam_rx, cam_ry = self._rz, self._rx, self._ry
        cam_pos = np.array(cam_xyz)

        R = unity_euler_to_matrix(cam_rz, cam_rx, cam_ry)

        ray_camera = np.array([
            (x + 0.5 - cx) / f,
            (cy - y - 0.5) / f,
            1.0
        ])
        ray_camera = ray_camera / np.linalg.norm(ray_camera)
        ray_world = R @ ray_camera
        if isinstance(d, torch.Tensor): d = d.item()
        p_world_fixed = cam_pos + ray_world * d

        return True, p_world_fixed

    def mask_by_gradient(self, threshold: float = 0.9) -> np.ndarray:
        """
        利用梯度幅值检测边缘异常点。
        
        参数：
            depth: 深度图 (H, W)
            threshold: 梯度幅值阈值（绝对值或分位数）

        返回：
            mask: 布尔掩码，True 表示异常点
        """
        # 创建有效区域掩码
        depth = self._raw
        valid_mask = depth > 0.1
        
        dx = sobel(depth, axis=1)
        dy = sobel(depth, axis=0)
        grad_mag = np.sqrt(dx**2 + dy**2)
        
        if 0 < threshold < 1: thresh_val = np.quantile(grad_mag[valid_mask], threshold)
        else: thresh_val = threshold
        
        # 将无效区域标记为异常
        result_mask = grad_mag > thresh_val
        result_mask[~valid_mask] = True
            
        return ~result_mask # False: Invalid

# endregion
# region GIM

class GIM():
    def __init__(
        self,
        gim_model_name: Literal['gim_roma', 'gim_dkm', 'gim_loftr', 'gim_lightglue'] = "gim_roma",
        depth_encoder_name: Literal['vitl', 'vits', 'vitb', 'vitg'] = 'vitl'
        ):
        self.gim_model_name = gim_model_name
        self.depth_encoder_name = depth_encoder_name
        print("[Pipe] Loading GIM")
        self.load_gim(gim_model_name)
        print("[Pipe] Loading Depth Anything V2")
        self.load_depth_anything_v2(depth_encoder_name)
    
    def load_gim(self, model_name: Literal['gim_roma', 'gim_dkm', 'gim_loftr', 'gim_lightglue'], device: str = "cuda"):
        gim_ckpt = None
        gim_detector = None
        self.gim_model = None
        if model_name == 'gim_dkm':
            gim_ckpt = 'gim_dkm_100h.ckpt'
            self.gim_model = DKMv3(weights=None, h=672, w=896)
        elif model_name == 'gim_roma':
            gim_ckpt = 'gim_roma_100h.ckpt'
            self.gim_model = RoMa(img_size=[672])
        elif model_name == 'gim_loftr':
            gim_ckpt = 'gim_loftr_50h.ckpt'
            self.gim_model = LoFTR(lower_config(get_cfg_defaults())['loftr'])
        elif model_name == 'gim_lightglue':
            gim_ckpt = 'gim_lightglue_100h.ckpt'
            gim_detector = SuperPoint({
                'max_num_keypoints': 2048,
                'force_num_keypoints': True,
                'detection_threshold': 0.0,
                'nms_radius': 3,
                'trainable': False,
            })
            self.gim_model = LightGlue({
                'filter_threshold': 0.1,
                'flash': False,
                'checkpointed': True,
            })

        # weights path
        checkpoints_path = join('weights', gim_ckpt)

        # load state dict
        if model_name == 'gim_dkm':
            state_dict = torch.load(checkpoints_path, map_location='cpu')
            if 'state_dict' in state_dict.keys(): state_dict = state_dict['state_dict']
            for k in list(state_dict.keys()):
                if k.startswith('model.'):
                    state_dict[k.replace('model.', '', 1)] = state_dict.pop(k)
                if 'encoder.net.fc' in k:
                    state_dict.pop(k)
            self.gim_model.load_state_dict(state_dict)

        elif model_name == 'gim_roma':
            state_dict = torch.load(checkpoints_path, map_location='cpu')
            if 'state_dict' in state_dict.keys(): state_dict = state_dict['state_dict']
            for k in list(state_dict.keys()):
                if k.startswith('model.'):
                    state_dict[k.replace('model.', '', 1)] = state_dict.pop(k)
            self.gim_model.load_state_dict(state_dict)

        elif model_name == 'gim_loftr':
            state_dict = torch.load(checkpoints_path, map_location='cpu')
            if 'state_dict' in state_dict.keys(): state_dict = state_dict['state_dict']
            self.gim_model.load_state_dict(state_dict)

        elif model_name == 'gim_lightglue':
            state_dict = torch.load(checkpoints_path, map_location='cpu')
            if 'state_dict' in state_dict.keys(): state_dict = state_dict['state_dict']
            for k in list(state_dict.keys()):
                if k.startswith('model.'):
                    state_dict.pop(k)
                if k.startswith('superpoint.'):
                    state_dict[k.replace('superpoint.', '', 1)] = state_dict.pop(k)
            gim_detector.load_state_dict(state_dict)

            state_dict = torch.load(checkpoints_path, map_location='cpu')
            if 'state_dict' in state_dict.keys(): state_dict = state_dict['state_dict']
            for k in list(state_dict.keys()):
                if k.startswith('superpoint.'):
                    state_dict.pop(k)
                if k.startswith('model.'):
                    state_dict[k.replace('model.', '', 1)] = state_dict.pop(k)
            self.gim_model.load_state_dict(state_dict)

        # eval mode
        if gim_detector is not None:
            gim_detector = gim_detector.eval().to(device)
        self.gim_model = self.gim_model.eval().to(device)

    def load_depth_anything_v2(self, encoder: Literal['vitl', 'vits', 'vitb', 'vitg']='vitl'):
        depth_model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
            'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
        }
        assert encoder in depth_model_configs.keys(), \
            f"Invalid depth anything model config: {encoder}, as available: {depth_model_config.keys()}"

        self.depth_model = DepthAnythingV2(**depth_model_configs[encoder])
        self.depth_model.load_state_dict(torch.load(f'./depthanythingv2/checkpoints/depth_anything_v2_{encoder}.pth', map_location='cpu'))
        self.depth_model = self.depth_model.to(device).eval()

    def _read_image_to_depth(self, image_path):
        assert self.depth_model is not None
        mode = cv2.IMREAD_COLOR
        image = cv2.imread(str(image_path), mode)
        if image is None: raise ValueError(f'Cannot read image {image_path}.')
        depth = self.depth_model.infer_image(image) # [H,W] raw depth map in numpy

        # 将深度图归一化到uint8 0-255
        depth_normalized = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
        depth_uint8 = depth_normalized.astype(np.uint8)
        depth_rgb = cv2.cvtColor(depth_uint8, cv2.COLOR_GRAY2RGB)
        return DepthImage.load_from_cv2depth(depth_rgb), image

    def predict(self, depth_image0: DepthImage, depth_image1: DepthImage):
        image0 = depth_image0.get_rgb_depth(show_sam_mask = True)
        image1 = depth_image1.get_rgb_depth(show_sam_mask = True)

        b_ids, mconf, kpts0, kpts1 = None, None, None, None
        data = dict(color0=image0, color1=image1, image0=image0, image1=image1)
        
        if self.gim_model_name == 'gim_dkm' or self.gim_model_name == 'gim_roma':
            if   self.gim_model_name == 'gim_dkm' : width, height = 672, 896
            elif self.gim_model_name == 'gim_roma': width, height = 672, 672

            orig_width0, orig_height0, pad_left0, pad_right0, pad_top0, pad_bottom0 = get_padding_size(image0, width, height)
            orig_width1, orig_height1, pad_left1, pad_right1, pad_top1, pad_bottom1 = get_padding_size(image1, width, height)
            image0_ = torch.nn.functional.pad(image0, (pad_left0, pad_right0, pad_top0, pad_bottom0))
            image1_ = torch.nn.functional.pad(image1, (pad_left1, pad_right1, pad_top1, pad_bottom1))

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dense_matches, dense_certainty = self.gim_model.match(image0_, image1_)
                sparse_matches, mconf = self.gim_model.sample(dense_matches, dense_certainty, 5000)

            height0, width0 = image0_.shape[-2:]
            height1, width1 = image1_.shape[-2:]

            kpts0 = sparse_matches[:, :2]
            kpts0 = torch.stack((
                width0 * (kpts0[:, 0] + 1) / 2, height0 * (kpts0[:, 1] + 1) / 2), dim=-1,)
            kpts1 = sparse_matches[:, 2:]
            kpts1 = torch.stack((
                width1 * (kpts1[:, 0] + 1) / 2, height1 * (kpts1[:, 1] + 1) / 2), dim=-1,)
            b_ids = torch.where(mconf[None])[0]

            # before padding
            kpts0 -= kpts0.new_tensor((pad_left0, pad_top0))[None]
            kpts1 -= kpts1.new_tensor((pad_left1, pad_top1))[None]
            mask_ = (kpts0[:, 0] > 0) & \
                    (kpts0[:, 1] > 0) & \
                    (kpts1[:, 0] > 0) & \
                    (kpts1[:, 1] > 0)
            mask_ = mask_ & \
                    (kpts0[:, 0] <= (orig_width0 - 1)) & \
                    (kpts1[:, 0] <= (orig_width1 - 1)) & \
                    (kpts0[:, 1] <= (orig_height0 - 1)) & \
                    (kpts1[:, 1] <= (orig_height1 - 1))

            mconf = mconf[mask_]
            b_ids = b_ids[mask_]
            kpts0 = kpts0[mask_]
            kpts1 = kpts1[mask_]

        elif self.gim_model_name == 'gim_loftr':
            with torch.no_grad():
                self.gim_model(data)
            kpts0 = data['mkpts0_f']
            kpts1 = data['mkpts1_f']
            b_ids = data['m_bids']
            mconf = data['mconf']

        elif self.gim_model_name == 'gim_lightglue':
            gray0 = read_image(img_path0, grayscale=True)
            gray1 = read_image(img_path1, grayscale=True)
            gray0 = preprocess(gray0, grayscale=True)[0]
            gray1 = preprocess(gray1, grayscale=True)[0]

            gray0 = gray0.to(device)[None]
            gray1 = gray1.to(device)[None]
            scale0 = torch.tensor(scale0).to(device)[None]
            scale1 = torch.tensor(scale1).to(device)[None]

            data.update(dict(gray0=gray0, gray1=gray1))

            size0 = torch.tensor(data["gray0"].shape[-2:][::-1])[None]
            size1 = torch.tensor(data["gray1"].shape[-2:][::-1])[None]

            data.update(dict(size0=size0, size1=size1))
            data.update(dict(scale0=scale0, scale1=scale1))

            pred = {}
            with torch.no_grad():
                pred.update({k + '0': v for k, v in detector({"image": data["gray0"],}).items()})
                pred.update({k + '1': v for k, v in detector({"image": data["gray1"],}).items()})
                pred.update(self.gim_model({**pred, **data,
                                    **{'image_size0': data['size0'],
                                        'image_size1': data['size1']}}))

            kpts0 = torch.cat([kp * s for kp, s in zip(pred['keypoints0'], data['scale0'][:, None])])
            kpts1 = torch.cat([kp * s for kp, s in zip(pred['keypoints1'], data['scale1'][:, None])])
            m_bids = torch.nonzero(pred['keypoints0'].sum(dim=2) > -1)[:, 0]
            matches = pred['matches']
            bs = data['image0'].size(0)
            kpts0 = torch.cat([kpts0[m_bids == b_id][matches[b_id][..., 0]] for b_id in range(bs)])
            kpts1 = torch.cat([kpts1[m_bids == b_id][matches[b_id][..., 1]] for b_id in range(bs)])
            b_ids = torch.cat([m_bids[m_bids == b_id][matches[b_id][..., 0]] for b_id in range(bs)])
            mconf = torch.cat(pred['scores'])

        # robust fitting
        data.update({
            'hw0_i'   : image0.shape[-2:], # 第一张图像的高度和宽度
            'hw1_i'   : image1.shape[-2:], # 第二张图像的高度和宽度  
            'mkpts0_f': kpts0,             # 第一张图像中的匹配关键点坐标
            'mkpts1_f': kpts1,             # 第二张图像中的匹配关键点坐标
            'm_bids'  : b_ids,             # 匹配关键点的批次ID  
            'mconf'   : mconf,             # 匹配置信度
            'inliers' : np.ones([len(mconf)], dtype=bool), # 内点掩码(标记哪些匹配是内点)
        })
        geom_info = compute_geom(data)
        return data, geom_info

    def read_preprocess_image(self, image_path, use_depth):
        if not use_depth: depth = DepthImage(image_path, 1024,1024)
        else: depth, rgb = self._read_image_to_depth(image_path) # cv2 -> depthRGB
        return depth

    def save_data(data, save_dir, only_mask=True):
        # 保存data字典中的torch张量和numpy数组数据为txt格式
        print(f"Saving data to {save_dir} ...")
        os.makedirs(join(save_dir, "data"), exist_ok=True)
        if only_mask: data = self.get_masked_data(data)
        for key, value in data.items():
            if "image" not in key and "color" not in key:
                if isinstance(value, torch.Tensor):
                    # 将tensor转换为numpy数组并保存为txt
                    np_array = value.cpu().detach().numpy()
                    save_path = join(save_dir, "data", f"{key}.txt")
                    np.savetxt(save_path, np_array.reshape(-1), fmt='%.6f')
                elif isinstance(value, np.ndarray):
                    # 直接保存numpy数组为txt
                    save_path = join(save_dir, "data", f"{key}.txt") 
                    np.savetxt(save_path, value.reshape(-1), fmt='%.6f')
    def load_data(save_dir, shapes=None):
        """
        从指定目录加载之前保存的txt数据，并转换为torch tensor
        
        参数:
            save_dir (str): 包含数据文件的目录路径
            shapes (dict, optional): 数据形状的字典，键为数据名称，值为形状元组
        
        返回:
            dict: 包含加载数据的字典，键与原始保存时相同
        """
        print(f"从 {save_dir} 加载数据...")
        data_dir = os.path.join(save_dir, "data")
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"数据目录不存在: {data_dir}")
        data = {}
        for file_name in os.listdir(data_dir):
            if file_name.endswith(".txt"):
                key = file_name[:-4]
                file_path = os.path.join(data_dir, file_name)
                try:
                    loaded_array = np.loadtxt(file_path)
                    # 如果提供了形状信息，则重塑数组
                    if shapes and key in shapes:
                        try:
                            loaded_array = loaded_array.reshape(shapes[key])
                        except ValueError as e:
                            print(f"重塑数据 {key} 时出错: {e}")
                    tensor_data = torch.tensor(loaded_array, dtype=torch.float32)
                    data[key] = tensor_data
                except Exception as e:
                    print(f"加载文件 {file_path} 时出错: {e}")
        print(f"成功加载了 {len(data)} 个数据项")
        return data
    def visualization(depth_image0, depth_image1, data, save_base=None, save_name=None, save_path=None):
        image0 = depth_image0.get_rgb_depth(show_sam_mask = False)
        image1 = depth_image1.get_rgb_depth(show_sam_mask = False)

        alpha = 0.5
        out = fast_make_matching_figure(data, b_id=0, override_color0 = image0, override_color1 = image1)
        overlay = fast_make_matching_overlay(data, b_id=0)
        out = cv2.addWeighted(out, 1 - alpha, overlay, alpha, 0)
        # display_npimage(out)

        geom_info = compute_geom(data)

        if debug_log: print(data.keys())
        if debug_log: print(geom_info.keys())

        if debug_log: print("Homography")
        if debug_log: print("\n".join([str(x) for x in geom_info["Homography"]]))
        wrapped_images = wrap_images(image0, image1, geom_info, "Homography")
        # display_npimage(wrapped_images)
        if   save_base is not None: this_save_path = join(save_base, current_time_str, save_name)
        elif save_name is not None: this_save_path = join(save_path, current_time_str)
        print(this_save_path, save_base, current_time_str, save_name, save_path)
        os.makedirs(this_save_path, exist_ok = True)
        cv2.imwrite(join(this_save_path, f'{current_time_str}_match.png'), out[..., ::-1])
        cv2.imwrite(join(this_save_path, f'{current_time_str}_warp.png'), wrapped_images)

        # 保存data字典中的torch张量和numpy数组数据为txt格式
        print(f"Saving data to {this_save_path} ...")
        os.makedirs(join(this_save_path, "data"), exist_ok=True)
        for key, value in data.items():
            if "image" not in key and "color" not in key:
                if isinstance(value, torch.Tensor):
                    # 将tensor转换为numpy数组并保存为txt
                    np_array = value.cpu().detach().numpy()
                    np_save_path = join(this_save_path, "data", f"{key}.txt")
                    np.savetxt(np_save_path, np_array.reshape(-1), fmt='%.6f')
                elif isinstance(value, np.ndarray):
                    # 直接保存numpy数组为txt
                    np_save_path = join(this_save_path, "data", f"{key}.txt") 
                    np.savetxt(np_save_path, value.reshape(-1), fmt='%.6f')
        if debug_log: print()

    def prune_by_sam_mask(self, data, depth0, depth1): # -> torch[n]: Boolean
        mask0 = depth0._sam_mask
        mask1 = depth1._sam_mask
        if mask0 is None and mask1 is None: return None
        kpts0 = data["mkpts0_f"]
        kpts1 = data["mkpts1_f"]
        kpts0_int = torch.round(kpts0).long().cpu().numpy()  # [n, 2]
        kpts1_int = torch.round(kpts1).long().cpu().numpy()  # [n, 2]
        mask0_valid = mask0[kpts0_int[:, 1], kpts0_int[:, 0]] != 0 if mask0 is not None else np.ones(kpts0_int.shape[0], dtype=bool)
        mask1_valid = mask1[kpts1_int[:, 1], kpts1_int[:, 0]] != 0 if mask1 is not None else np.ones(kpts1_int.shape[0], dtype=bool)
        valid_list = mask0_valid & mask1_valid
        return valid_list

    def prune_by_manual_mask(self, data, depth0, depth1):
        kpts0 = data["mkpts0_f"]
        kpts1 = data["mkpts1_f"]
        mask0 = depth0._manual_mask
        mask1 = depth1._manual_mask
        kpts0_int = torch.round(kpts0).long().cpu().numpy()  # [n, 2]
        kpts1_int = torch.round(kpts1).long().cpu().numpy()  # [n, 2]
        mask0_valid = mask0[kpts0_int[:, 1], kpts0_int[:, 0]] != 0
        mask1_valid = mask1[kpts1_int[:, 1], kpts1_int[:, 0]] != 0
        valid_list = mask0_valid & mask1_valid
        return valid_list

    # valid_list: torch[n] boolean
    def prune_data_and_visualize(self, data, depth0, depth1, valid_list, save_path=None, save_base=None, save_name=None):
        kpts0 = data["mkpts0_f"]
        kpts1 = data["mkpts1_f"]
        assert len(kpts0) == len(valid_list), f"{len(kpts0)} != {len(valid_list)}"
        data1 = data.copy()
        data1["inliers"] = valid_list
        data1 = self.get_masked_data(data1)
        GIM.visualization(depth0, depth1, data1, save_path=save_path, save_base=save_base, save_name=save_name)
        return data1

    def get_non_zero_points_mask(self, data, depth0, depth1, threshold = 1e-5):
        """
        筛选出在两个深度图中都有有效深度值的特征点
        
        参数:
            data: 包含特征点信息的字典
            depth0: 第一张图的深度图对象
            depth1: 第二张图的深度图对象
            threshold: 深度阈值，小于此值被视为无效深度
            
        返回:
            应用了掩码后的数据
        """
        if debug_log: print(data.keys())
        kpts0 = data["mkpts0_f"]
        kpts1 = data["mkpts1_f"]
        
        # 获取两组特征点的深度值，并创建掩码
        depths0 = np.zeros(len(kpts0))
        depths1 = np.zeros(len(kpts1))
        valid0 = np.zeros(len(kpts0), dtype=bool)
        valid1 = np.zeros(len(kpts1), dtype=bool)
        
        # 逐点获取深度值
        for i in range(len(kpts0)):
            has_depth0, d0 = depth0.get_depth_at(kpts0[i, 0], kpts0[i, 1], threshold)
            has_depth1, d1 = depth1.get_depth_at(kpts1[i, 0], kpts1[i, 1], threshold)
            
            if has_depth0:
                depths0[i] = d0
                valid0[i] = True
            
            if has_depth1:
                depths1[i] = d1
                valid1[i] = True
        
        # 创建最终掩码：两个深度图中都有有效深度的点
        mask = valid0 & valid1
        print(f"[INFO] get_non_zero_point_mask: {len(mask)} -> {mask.sum()}")
        # 将掩码和深度值添加到数据字典中
        data["inliers"] = mask
        data["depths0"] = depths0
        data["depths1"] = depths1
        
        # 应用掩码过滤数据
        return self.get_masked_data(data)

    def fitting_top_points(self, data, top_num):
        _, mask = cv2.findFundamentalMat(
            data["mkpts0_f"].cpu().detach().numpy(),
            data["mkpts1_f"].cpu().detach().numpy(),
            cv2.USAC_MAGSAC, ransacReprojThreshold=1.0,
            confidence=0.999999, maxIters=10000
        )
        mask = mask.ravel() > 0
        if top_num == None or top_num <= 0: return np.ones_like(mask)
        if len(data["mconf"]) > top_num:
            top_indices = torch.topk(data["mconf"], top_num).indices.tolist()
            mask = np.zeros_like(mask)
            mask[top_indices] = True
            # mask = mask.bool() if mask.is_cuda else mask.numpy().astype(bool)
            mask = mask.astype(bool)
        return mask
    
    def cluster_matches(self, data, eps=10.0, min_samples=1):
        """
        对匹配点进行联合聚类(同时考虑图1和图2的坐标)
        
        参数:
            data: 包含匹配点信息的字典
            eps: 聚类距离阈值(像素单位)
            min_samples: 形成聚类的最小点数
            
        返回:
            新的data字典，只保留每个聚类中置信度最高的点
        """
        # 获取匹配点坐标和置信度
        mask   = data["inliers"]
        mkpts0 = data["mkpts0_f"][mask].cpu().detach().numpy()
        mkpts1 = data["mkpts1_f"][mask].cpu().detach().numpy()
        mconf  = data["mconf"]   [mask].cpu().detach().numpy()
        if debug_log: print(f"{mask.shape} {mask.sum()} {mkpts0.shape} {mkpts1.shape} {mconf.shape}")
        original_keep_indices = np.where(mask)[0]

        # 使用DBSCAN进行聚类
        features = np.hstack([mkpts0, mkpts1])
        from sklearn.cluster import DBSCAN
        clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(features)
        labels = clustering.labels_
        
        # 在每个聚类中保留置信度最高的点
        keep_indices = []
        for label in np.unique(labels):
            if label == -1: continue # 噪声点
            cluster_indices = np.where(labels == label)[0]
            best_idx = cluster_indices[np.argmax(mconf[cluster_indices])]
            keep_indices.append(best_idx)
        
        if debug_log: print(original_keep_indices)
        if debug_log: print(keep_indices)
        if debug_log: print(original_keep_indices[keep_indices])

        # 创建新的mask
        mask = np.zeros(len(data["mkpts0_f"]), dtype=bool)
        mask[original_keep_indices[keep_indices]] = True
        
        return mask, keep_indices

    def get_masked_data(self, data):
        mask = data["inliers"]
        data1 = data.copy()
        data1['mkpts0_f'] = data1['mkpts0_f'][mask]
        data1['mkpts1_f'] = data1['mkpts1_f'][mask]
        data1['m_bids'  ] = data1['m_bids'  ][mask]
        data1['mconf'   ] = data1['mconf'   ][mask]
        data1['inliers' ] = data1['inliers' ][mask]
        return data1
    
    def print_points_info_colmap(points, conf, depth: DepthImage):
        for idx in range(len(points)):
            x,y,c = points[idx][0], points[idx][1], conf[idx]
            x,y = x.cpu(), y.cpu()
            pdepth = depth.get_depth_at(x,y)
            p3d = depth.get_3d_colmap(x,y)
            point3d = f"[{p3d[1][0]:10.7f}, {p3d[1][1]:10.7f}, {p3d[1][2]:10.7f}]" if pdepth[0] else "None"
            string = f"({x:.6f},{y:.6f}) -> {str(pdepth[0]):7s}{pdepth[1]:.7f} {point3d} ({c})"
            print(string)

    def print_points_info_unity(points, conf, depth: DepthImage):
        for idx in range(len(points)):
            x,y,c = points[idx][0], points[idx][1], conf[idx]
            x,y = x.cpu(), y.cpu()
            pdepth = depth.get_depth_at(x,y)
            p3d = depth.get_3d_unity(x,y)
            point3d = f"[{p3d[1][0]:10.7f}, {p3d[1][1]:10.7f}, {p3d[1][2]:10.7f}]" if pdepth[0] else "None"
            string = f"({x:.6f},{y:.6f}) -> {str(pdepth[0]):7s}{pdepth[1]:.7f} {point3d} ({c})"
            print(string)

    def get_gim_result(data, depth0, depth1): # depth0: unity, depth1: colmap
        point_pairs = zip(data['mkpts0_f'], data['mkpts1_f'], data['mconf'])
        # result: [
        #       {
        #            "unity"|"colmap": {"p":points,"d":distance,"3d":get3d result}
        #            "conf": confidence
        #       }
        #  ]
        results = []
        for p0,p1,c in point_pairs:
            p0,p1 = p0.cpu(), p1.cpu()
            x0,y0,x1,y1 = p0[0],p0[1],p1[0],p1[1]
            enable0, pdepth0 = depth0.get_depth_at(x0,y0)
            enable1, pdepth1 = depth1.get_depth_at(x1,y1)
            if not (enable0 and enable1): continue
            _, p3d0 = depth0.get_3d_unity(x0,y0)
            _, p3d1 = depth1.get_3d_colmap(x1,y1)
            p3d1[2] *= -1  # 将第三列(z轴)乘以-1
            results.append({
                "unity" :{"p":p0,"d":pdepth0,"3d":p3d0},
                "colmap":{"p":p1,"d":pdepth1,"3d":p3d1},
                "conf":c})
        for item in results:
            iu = item["unity"]
            ic = item["colmap"]
            print(f'unity :({iu["p"][0]:7.3f},{iu["p"][1]:7.3f}) -> [{iu["3d"][0]:11.7f}, {iu["3d"][1]:11.7f}, {iu["3d"][2]:11.7f}],',end="  ")
            print(f'colmap:({ic["p"][0]:7.3f},{ic["p"][1]:7.3f}) -> [{ic["3d"][0]:11.7f}, {ic["3d"][1]:11.7f}, {ic["3d"][2]:11.7f}],',end="  ")
            print(f'conf: ({item["conf"]})')
        return results

    # d_thres   : 删除到多少偏差以内，单位为m，是unity里的单位
    # min_points: 删除到最少的匹配点数
    def calc_3dhom(gim_result, d_thres=0.1, min_points = 5):
        pu, pc = [], []
        for item in gim_result:
            iu, ic = item["unity"], item["colmap"]
            pu.append(iu['3d']) # np[3]
            pc.append(ic['3d']) # np[3]
        pu = np.stack(pu)
        pc = np.stack(pc)
        H, T, R, S, removed_indices = \
            compute_trs_umeyama_with_prune(pc, pu, max_deviation_threshold=d_thres, min_points=min_points)
        pu_pruned = np.delete(pu, removed_indices, axis=0)
        pc_pruned = np.delete(pc, removed_indices, axis=0)
        print_unity_result(pc_pruned, pu_pruned, H,T,R,S) # p1:colmap变换到p2:unity
        return removed_indices, H,T,R,S

# endregion

# region Data Tools

# def read_preprocess_depth_folder(image_folder_path, cam_path = None):
#     if cam_path == None: cam_path = image_folder_path + "/cam.txt"
#     dlist = os.listdir(image_folder_path)
#     dlist = list(filter(lambda x: x.endswith(".raw"), dlist))
#     depths = {}
#     for dpath in dlist:
#         depth = DepthImage(os.path.join(image_folder_path, dpath), camera_path=cam_path)
#         depths[dpath] = depth
#     return depths

def read_preprocess_depth_folder(image_folder_path, cameras_path, images_path=None, image_name = None):
    if images_path is not None:
        dlist = os.listdir(image_folder_path)
        dlist = list(filter(lambda x: x.endswith(".raw"), dlist))
        depths = {}
        if image_name is not None:
            dlist = list(filter(lambda x: x.startswith(image_name), dlist))
        for dpath in dlist:
            depth = DepthImage(os.path.join(image_folder_path, dpath), camera_path=cameras_path, images_path=images_path)
            depths[dpath] = depth
        return depths

    if cam_path == None:
        cam_path = image_folder_path + "/cam.txt"
    dlist = os.listdir(image_folder_path)
    dlist = list(filter(lambda x: x.endswith(".raw"), dlist))
    depths = {}
    for dpath in dlist:
        depth = DepthImage(os.path.join(image_folder_path, dpath), camera_path=cam_path)
        depths[dpath] = depth
    return depths

def read_trellis_depth_folder(base_folder, image_name = None, read_rgb=False): # ".../source"
    depths = read_preprocess_depth_folder(
        base_folder+"/depths/absdepth",
        base_folder+"/sparse/0/cameras.txt",
        base_folder+"/sparse/0/images.txt",
        image_name
    )
    if read_rgb:
        image_path = base_folder+"/images/"+image_name.replace(".raw",".png")
        depths[image_name].rgb_domain_addup(image_path)
    if image_name is not None: return depths[image_name]
    else: return depths

# endregion

# region pipeline

gim = GIM()

def read_data(base_folder = "assets/0513/hall/WaterDispenser",trellis_id = "47.raw",timestr = None, unity_name = "depth",read_rgb=False):
    image_path0  = base_folder+f"/unity/{unity_name}.raw"

    if timestr == None:
        folders = []
        for name in os.listdir(base_folder):
            folder_path = os.path.join(base_folder, name)
            if os.path.isdir(folder_path):
                try:
                    dt = datetime.datetime.strptime(name, "%y_%m_%d-%H_%M_%S")
                    folders.append((dt, name))
                except ValueError: pass

        # 找到时间最新的
        if folders: timestr = max(folders)[1]
        else:
            print("找不到trellis文件夹")
            
    trellis_path = base_folder+f"/{timestr}/source"
        
    depth0 = DepthImage(image_path0, 1024,1024)
    depth1 = read_trellis_depth_folder(trellis_path, trellis_id, read_rgb)
    if read_rgb: depth0.rgb_domain_addup(base_folder+f"/unity/{unity_name.replace('depth','image')}.png")
    # depth1 = trellis_depths[trellis_id]
    return depth0, depth1

def get_3D_points3(base_folder = "assets/0513/hall/WaterDispenser",trellis_id = "47.raw", unity_name = "depth",timestr = None,top_num = 500, view_name=None):
    print("\n","[INFO] 0. loading data")
    depth0, depth1 = read_data(base_folder,trellis_id,timestr, unity_name)
    save_base = base_folder+"/gim"
    # */gim/[timestr]/sv_1-使用SAM[原始]
    # */gim/[timestr]/sv_1-不用SAM[原始]
    # */gim/[timestr]/sv_2-使用SAM[原始]
    # */gim/[timestr]/sv_2-不用SAM[原始]
    # */gim/[timestr]/sv_1-使用SAM
    # */gim/[timestr]/sv_1-不用SAM
    # */gim/[timestr]/sv_2-使用SAM
    # */gim/[timestr]/sv_2-不用SAM
    # */gim/[timestr]/mv_1-使用SAM
    # */gim/[timestr]/mv_1-不用SAM
    # */gim/[timestr]/mv_2-使用SAM
    # */gim/[timestr]/mv_2-不用SAM
    def get_3d_points_local(depth0, depth1): # 输入图片，输出data。可以设置pre sam和sam prune
        print("\n","[INFO] 1. gim original match")
        data1, geom_info = gim.predict(depth0, depth1)
        save_name = f"[原始]-{view_name if view_name is not None else ''}-{'使用SAM' if using_sam else '不用SAM'}"
        GIM.visualization(depth0, depth1, data1, save_base=save_base, save_name = save_name)

        print("\n","[INFO] 2. top points")
        data2 = data1.copy()
        if using_sam:
            data2["inliers"] = gim.prune_by_sam_mask(data2, depth0, depth1)
            data2 = gim.get_masked_data(data2)
        data2 = gim.get_non_zero_points_mask(data2, depth0, depth1)
        data2['inliers'] = gim.fitting_top_points(data2, top_num=top_num)
        print(f"Top Points: points  shape: {data2['mkpts0_f'].shape}")
        print(f"Top Points: inliers shape: {data2['inliers'].shape }")
        print(f"Top Points: inliers sum  : {data2['inliers'].sum() }")
        save_name = f"{view_name if view_name is not None else ''}-{'使用SAM' if using_sam else '不用SAM'}"
        GIM.visualization(depth0, depth1, data2, save_base=save_base, save_name = save_name)
        
        print("\n","[INFO] 3. get 3D points")
        data3 = data2.copy()
        point_pairs = zip(data3['mkpts0_f'], data3['mkpts1_f'], data3['mconf'])
        point_features = []
        for p0,p1,c in tqdm(point_pairs,desc="Getting 3D points"):
            p0,p1 = p0.cpu(), p1.cpu()
            x0,y0,x1,y1 = p0[0],p0[1],p1[0],p1[1]
            enable0, pdepth0 = depth0.get_depth_at(x0,y0)
            enable1, pdepth1 = depth1.get_depth_at(x1,y1)
            if not (enable0 and enable1): continue
            _, p3d0 = depth0.get_3d_unity(x0,y0)
            _, p3d1 = depth1.get_3d_colmap(x1,y1)
            p3d1[2] *= -1  # 将第三列(z轴)乘以-1
            # 构建特征向量 [p0(2), d0(1), p3d0(3), p1(2), d1(1), p3d1(3), c(1)]
            feature_vector = torch.cat([
                p0,  # 2D坐标 (2)
                torch.tensor([pdepth0]),  # 深度值 (1)
                torch.tensor(p3d0, dtype=torch.float32),  # 3D坐标 (3)
                p1,  # 2D坐标 (2)
                torch.tensor([pdepth1]),  # 深度值 (1)
                torch.tensor(p3d1, dtype=torch.float32),  # 3D坐标 (3)
                torch.tensor([c])  # 置信度 (1)
            ])
            
            point_features.append(feature_vector)
        
        if point_features: result = torch.stack(point_features)
        else: result = torch.empty(0, 13)
        return result, data3

    print(f"No  SAM prune")
    set_using_sam(False), set_pre_sam(False)
    result, data = get_3d_points_local(depth0, depth1)
    print(f"Use SAM prune.")
    set_using_sam(True), set_pre_sam(True)
    result_sam, data_sam = get_3d_points_local(depth0, depth1)
    return result, data, result_sam, data_sam, depth0, depth1

def get_3D_points_rgb_domain(base_folder = "assets/0513/hall/WaterDispenser",trellis_id = "47.raw", unity_name = "depth",timestr = None,top_num = 500, view_name=None):
    image_name=""
    print("\n","[INFO] 0. loading data")
    depth0, depth1 = read_data(base_folder,trellis_id,timestr, unity_name, read_rgb=True)

    save_base = base_folder+"/gim"
    # */gim/[timestr]/sv_1-使用SAM[原始]
    # */gim/[timestr]/sv_1-不用SAM[原始]
    # */gim/[timestr]/sv_2-使用SAM[原始]
    # */gim/[timestr]/sv_2-不用SAM[原始]
    # */gim/[timestr]/sv_1-使用SAM
    # */gim/[timestr]/sv_1-不用SAM
    # */gim/[timestr]/sv_2-使用SAM
    # */gim/[timestr]/sv_2-不用SAM
    # */gim/[timestr]/mv_1-使用SAM
    # */gim/[timestr]/mv_1-不用SAM
    # */gim/[timestr]/mv_2-使用SAM
    # */gim/[timestr]/mv_2-不用SAM
    def get_3d_points_local(depth0, depth1): # 输入图片，输出data。可以设置pre sam和sam prune
        print("\n","[INFO] 1. gim original match")
        data1, geom_info = gim.predict(depth0, depth1)
        save_name = f"[原始]-{view_name if view_name is not None else ''}-{'使用SAM' if using_sam else '不用SAM'}"
        GIM.visualization(depth0, depth1, data1, save_base=save_base, save_name = save_name)

        print("\n","[INFO] 2. top points")
        data2 = data1.copy()
        if using_sam:
            data2["inliers"] = gim.prune_by_sam_mask(data2, depth0, depth1)
            data2 = gim.get_masked_data(data2)
        data2 = gim.get_non_zero_points_mask(data2, depth0, depth1)
        data2['inliers'] = gim.fitting_top_points(data2, top_num=top_num)
        print(f"Top Points: points  shape: {data2['mkpts0_f'].shape}")
        print(f"Top Points: inliers shape: {data2['inliers'].shape }")
        print(f"Top Points: inliers sum  : {data2['inliers'].sum() }")
        save_name = f"{view_name if view_name is not None else ''}-{'使用SAM' if using_sam else '不用SAM'}"
        GIM.visualization(depth0, depth1, data2, save_base=save_base, save_name = save_name)
        
        print("\n","[INFO] 3. get 3D points")
        data3 = data2.copy()
        point_pairs = zip(data3['mkpts0_f'], data3['mkpts1_f'], data3['mconf'])
        point_features = []
        for p0,p1,c in tqdm(point_pairs,desc="Getting 3D points"):
            p0,p1 = p0.cpu(), p1.cpu()
            x0,y0,x1,y1 = p0[0],p0[1],p1[0],p1[1]
            enable0, pdepth0 = depth0.get_depth_at(x0,y0)
            enable1, pdepth1 = depth1.get_depth_at(x1,y1)
            if not (enable0 and enable1): continue
            _, p3d0 = depth0.get_3d_unity(x0,y0)
            _, p3d1 = depth1.get_3d_colmap(x1,y1)
            p3d1[2] *= -1  # 将第三列(z轴)乘以-1
            # 构建特征向量 [p0(2), d0(1), p3d0(3), p1(2), d1(1), p3d1(3), c(1)]
            feature_vector = torch.cat([
                p0,  # 2D坐标 (2)
                torch.tensor([pdepth0]),  # 深度值 (1)
                torch.tensor(p3d0, dtype=torch.float32),  # 3D坐标 (3)
                p1,  # 2D坐标 (2)
                torch.tensor([pdepth1]),  # 深度值 (1)
                torch.tensor(p3d1, dtype=torch.float32),  # 3D坐标 (3)
                torch.tensor([c])  # 置信度 (1)
            ])
            
            point_features.append(feature_vector)
        
        if point_features: result = torch.stack(point_features)
        else: result = torch.empty(0, 13)
        return result, data3

    print(f"No  SAM prune")
    set_using_sam(False), set_pre_sam(False)
    result, data = get_3d_points_local(depth0, depth1)
    print(f"Use SAM prune.")
    set_using_sam(True), set_pre_sam(True)
    result_sam, data_sam = get_3d_points_local(depth0, depth1)
    return result, data, result_sam, data_sam, depth0, depth1


def get_3D_points2(base_folder = "assets/0513/hall/WaterDispenser",trellis_id = "47.raw", unity_name = "depth",timestr = None, top_num = 500):
    print("\n","[INFO] 0. loading data")
    depth0, depth1 = read_data(base_folder,trellis_id,timestr, unity_name)
    save_path = base_folder+"/gim"
    print("\n","[INFO] 1. gim original match")
    data1, geom_info = gim.predict(depth0, depth1)
    GIM.visualization(depth0, depth1, data1, save_path=save_path+"/orig")

    def get_3d_points_local(pruned_data):
        pruned_data = gim.get_non_zero_points_mask(pruned_data, depth0, depth1)
        pruned_data['inliers'] = gim.fitting_top_points(pruned_data, top_num=top_num)
        print(f"Top Points: points  shape: {pruned_data['mkpts0_f'].shape}")
        print(f"Top Points: inliers shape: {pruned_data['inliers'].shape }")
        print(f"Top Points: inliers sum  : {pruned_data['inliers'].sum() }")
        GIM.visualization(depth0, depth1, pruned_data, save_path=save_path+"/topk")
        
        print("\n","[INFO] 3. get 3D points")
        point_pairs = zip(pruned_data['mkpts0_f'], pruned_data['mkpts1_f'], pruned_data['mconf'])
        point_features = []
        for p0,p1,c in tqdm(point_pairs,desc="Getting 3D points"):
            p0,p1 = p0.cpu(), p1.cpu()
            x0,y0,x1,y1 = p0[0],p0[1],p1[0],p1[1]
            enable0, pdepth0 = depth0.get_depth_at(x0,y0)
            enable1, pdepth1 = depth1.get_depth_at(x1,y1)
            if not (enable0 and enable1): continue
            _, p3d0 = depth0.get_3d_unity(x0,y0)
            _, p3d1 = depth1.get_3d_colmap(x1,y1)
            p3d1[2] *= -1  # 将第三列(z轴)乘以-1
            # 构建特征向量 [p0(2), d0(1), p3d0(3), p1(2), d1(1), p3d1(3), c(1)]
            feature_vector = torch.cat([
                p0,  # 2D坐标 (2)
                torch.tensor([pdepth0]),  # 深度值 (1)
                torch.tensor(p3d0, dtype=torch.float32),  # 3D坐标 (3)
                p1,  # 2D坐标 (2)
                torch.tensor([pdepth1]),  # 深度值 (1)
                torch.tensor(p3d1, dtype=torch.float32),  # 3D坐标 (3)
                torch.tensor([c])  # 置信度 (1)
            ])
            
            point_features.append(feature_vector)
        
        # 将所有特征向量堆叠成一个矩阵 [nPoints, 13]
        if point_features: result = torch.stack(point_features)
        else: result = torch.empty(0, 13)
        return result, pruned_data
        
    print("\n","[INFO] 2. top points")
    valid_list = gim.prune_by_sam_mask(data1, depth0, depth1)
    if valid_list is not None:
        print(f"SAM pruned: valid_list shape: {valid_list.shape}, sum: {valid_list.sum()}")
        print(f"No  SAM prune.")
        set_using_sam(False), set_pre_sam(False)
        result1, pruned_data1 = get_3d_points_local(data1)
        print(f"Use SAM prune.")
        set_using_sam(True) , set_pre_sam(True)
        data1["inliers"] = valid_list
        data2 = gim.get_masked_data(data1)
        print(f"Top Points: sam_pruned shape: {data2['mkpts0_f'].shape}")
        result2, pruned_data2 = get_3d_points_local(data2)
        return result1, pruned_data1, result2, pruned_data2, depth0, depth1 # No SAM, SAM
    else: 
        print("No SAM pruned")
        result1, pruned_data1 = get_3d_points_local(data1)
        return result1, pruned_data1, None, None, depth0, depth1 # No SAM, None
    

def get_3D_points(base_folder = "assets/0513/hall/WaterDispenser",trellis_id = "47.raw", unity_name = "depth",timestr = None,top_num = 500):
    depth0, depth1 = read_data(base_folder,trellis_id,timestr, unity_name)
    save_base = base_folder+"/gim" 
    # */gim/[current_time_str]/orig
    # */gim/[current_time_str]/topk
    # */gim/[current_time_str]/mv_1
    # */gim/[current_time_str]/mv_2

    print("\n","[INFO] 1. gim original match")
    data1, geom_info = gim.predict(depth0, depth1)
    GIM.visualization(depth0, depth1, data1, save_base = save_base, save_name = "orig")

    print("\n","[INFO] 2. top points")
    data2 = gim.get_non_zero_points_mask(data1, depth0, depth1)
    data2['inliers'] = gim.fitting_top_points(data2, top_num=top_num)
    print(f"Top Points: points  shape: {data2['mkpts0_f'].shape}")
    print(f"Top Points: inliers shape: {data2['inliers'].shape }")
    print(f"Top Points: inliers sum  : {data2['inliers'].sum() }")
    GIM.visualization(depth0, depth1, data1, save_base = save_base, save_name = "topk")
    
    data = data2
    print("\n","[INFO] 3. get 3D points")
    point_pairs = zip(data['mkpts0_f'], data['mkpts1_f'], data['mconf'])
    results = []
    for p0,p1,c in point_pairs:
        p0,p1 = p0.cpu(), p1.cpu()
        x0,y0,x1,y1 = p0[0],p0[1],p1[0],p1[1]
        enable0, pdepth0 = depth0.get_depth_at(x0,y0)
        enable1, pdepth1 = depth1.get_depth_at(x1,y1)
        if not (enable0 and enable1): continue
        _, p3d0 = depth0.get_3d_unity(x0,y0)
        _, p3d1 = depth1.get_3d_colmap(x1,y1)
        p3d1[2] *= -1  # 将第三列(z轴)乘以-1
        results.append({
            "unity" :{"p":p0,"d":pdepth0,"3d":p3d0},
            "colmap":{"p":p1,"d":pdepth1,"3d":p3d1},
            "conf":c})
    return results, data

def my_pipeline(base_folder = "assets/0513/hall/WaterDispenser",trellis_id = "47.raw",timestr = None,top_num = 500,):

    depth0, depth1 = read_data(base_folder,trellis_id,timestr)
    save_path = base_folder+"/gim"

    print("\n","[INFO] 1. gim original match")
    data1, geom_info = gim.predict(depth0, depth1)
    GIM.visualization(depth0, depth1, data1, save_path=save_path+"/orig")

    print("\n","[INFO] 2. top points")
    data2 = gim.get_non_zero_points_mask(data1, depth0, depth1)
    data2['inliers'] = gim.fitting_top_points(data2, top_num=top_num)
    print(f"Top Points: points  shape: {data2['mkpts0_f'].shape}")
    print(f"Top Points: inliers shape: {data2['inliers'].shape }")
    print(f"Top Points: inliers sum  : {data2['inliers'].sum() }")
    GIM.visualization(depth0, depth1, data1, save_path=save_path+"/topk")
    out2 = make_matching_figure_no_gap(data2, b_id=0)
    display_npimage(out2)

    print("\n","[INFO] 3. Manual Mask")
    data3 = gim.get_masked_data(data2)
    l_manual_mask, r_manual_mask = draw_mask_gradio(Image.fromarray(out2, 'RGB'))
    print("\n","[INFO] Manual mask")
    depth0._manual_mask = l_manual_mask
    depth1._manual_mask = r_manual_mask
    valid_list = gim.prune_by_manual_mask(data3, depth0, depth1)
    data3["inliers"] = valid_list
    data3 = gim.get_masked_data(data3)
    out3 = make_matching_figure_no_gap(data3, b_id=0)
    display_npimage(out3)
    print(f"{valid_list.shape} -> {valid_list.sum()}")

    print("\n","[INFO] 4. cluster remain points")
    data4 = data3.copy()
    data4['inliers'], keep_indices = gim.cluster_matches(data3)
    GIM.visualization(depth0, depth1, data4, save_path=save_path+"/clst")
    data4 = gim.get_masked_data(data4)

    print("\n","[INFO] 5. 3D Match")
    gim_result = GIM.get_gim_result(data4, depth0, depth1)
    removed_indices, H,T,R,S = GIM.calc_3dhom(gim_result,d_thres=0.1, min_points=5)

    print("\n","[INFO] Final result")
    data5 = data4.copy()
    data5["inliers"] = np.ones(len(data4["mkpts0_f"]),dtype=bool)
    data5["inliers"][removed_indices] = False
    data5 = gim.get_masked_data(data5)
    GIM.visualization(depth0, depth1, data5, save_path=save_path+"/final")

# endregion

# region Main

if __name__ == "__main__":
    
    base_folder = "assets/0513/hall/WaterDispenser"
    trellis_id = "47.raw"

    base_folder = "assets/0513/hall/bowlapple"
    trellis_id = "68.raw"

    if "" == "cuteroom" or True: 

        base_folder = "assets/0513/cuteroom/shelf"
        trellis_id = "29.raw"
        
        base_folder = "assets/0513/cuteroom/bear"
        trellis_id = "16.raw"
        
        base_folder = "assets/0513/cuteroom/sitgirl"
        trellis_id = "16.raw"
                
        base_folder = "assets/0513/cuteroom/shelf"
        trellis_id = "0.raw"
    
    base_folder = "assets/0513/vangogh-chairman"
    trellis_id = "49.raw"
    
    base_folder = "assets/0513/PostApocalypticHouse/window-outdoorunit"
    trellis_id = "0.raw"

    base_folder = "assets/0513/PostApocalypticHouse/RoofDragon"
    trellis_id = "40.raw"

    my_pipeline(base_folder, trellis_id)
    sys.exit(0)