import json
import numpy as np
from scipy.interpolate import splprep, splev
from scipy.spatial.transform import Rotation as R
import torch
from scene import Scene
from tqdm import tqdm
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
from config import Config
import torch
import numpy as np
from utils.graphics_utils import getWorld2View2, getProjectionMatrix
import warnings
warnings.filterwarnings('ignore')
import torch
import torch.nn as nn
import cv2
import os
import torch
import random
import matplotlib.pyplot as plt
import json
from score import get_score
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import copy

def rot_psi(phi):
    phi = torch.tensor(phi, dtype=torch.float32)
    return torch.tensor([
        [1, 0, 0],
        [0, torch.cos(phi), -torch.sin(phi)],
        [0, torch.sin(phi), torch.cos(phi)]
    ], dtype=torch.float32)

def rot_theta(th):
    th = torch.tensor(th, dtype=torch.float32)
    return torch.tensor([
        [torch.cos(th), 0, -torch.sin(th)],
        [0, 1, 0],
        [torch.sin(th), 0, torch.cos(th)]
    ], dtype=torch.float32)

def rot_phi(phi):
    phi = torch.tensor(phi, dtype=torch.float32)
    return torch.tensor([
        [torch.cos(phi), -torch.sin(phi), 0],
        [torch.sin(phi), torch.cos(phi), 0],
        [0, 0, 1]
    ], dtype=torch.float32)

def setSeed(seed = 312551116):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
setSeed()

def show_curve(data, file_name = 'learning_curve.png', title = 'Learning Curve', x = 'step', y = 'score'):
    plt.figure()
    plt.title(title)
    for i in data:
        plt.plot(data[i], label = i)
    plt.xlabel(x)
    plt.ylabel(y)
    plt.legend()
    plt.savefig(file_name)

def make_video(folder_path = '/disk2/twhuang/test_image/flower/', data = 'trajectory/', video_name = 'output_video.mp4'):
    image_path = os.path.join(folder_path, data)
    images = [img for img in os.listdir(image_path) if img.endswith(".png")]
    images.sort(key = lambda x:int(x[:-4]))
    frame = cv2.imread(os.path.join(image_path, images[-1]))
    height, width, layers = frame.shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(os.path.join(folder_path, video_name), fourcc, 30, (width, height))

    print('Video writing')
    with tqdm(images, unit = 'Image', desc = 'Video') as tqdm_loader:
        for image in tqdm_loader:
            video.write(cv2.imread(os.path.join(image_path, image)))
    cv2.destroyAllWindows()
    video.release()

class ViewpointCamera:
    def __init__(self, R_matrix, T_matrix, trans = torch.tensor([0.0, 0.0, 0.0]), scale = 1.0, image_width = 5025, image_height = 3312):
        self.R = torch.tensor(R_matrix, dtype=torch.float32)
        self.T = torch.tensor(T_matrix, dtype=torch.float32)
        self.trans = trans
        self.scale = scale
        self.image_width = image_width
        self.image_height = image_height

    def prepare_camera(self):
        self.FoVy = 0.7374954338802485
        self.FoVx = 1.051830354529398 
        self.zfar = 100.0
        self.znear = 0.01
        R_matrix = torch.tensor(R.from_quat(self.R).as_matrix(), dtype=torch.float32)
        self.world_view_transform = torch.tensor(getWorld2View2(R_matrix.cpu().numpy(), self.T.cpu().numpy(), self.trans.cpu().numpy(), self.scale), dtype=torch.float32).transpose(0, 1).cuda()
        self.projection_matrix = torch.tensor(getProjectionMatrix(znear = self.znear, zfar = self.zfar, fovX = self.FoVx, fovY = self.FoVy), dtype=torch.float32).transpose(0, 1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

    def prepare_camera_from_world(self):
        self.FoVy = 0.7374954338802485
        self.FoVx = 1.051830354529398 
        self.zfar = 100.0
        self.znear = 0.01
        self.world_view_transform = torch.eye(4).cuda()
        R_matrix = torch.tensor(R.from_quat(self.R).as_matrix(), dtype=torch.float32)
        self.world_view_transform[:3, :3] = R_matrix
        self.world_view_transform[3, :3] = self.T
        self.world_view_transform = self.world_view_transform.inverse()
        self.projection_matrix = torch.tensor(getProjectionMatrix(znear = self.znear, zfar = self.zfar, fovX = self.FoVx, fovY = self.FoVy), dtype=torch.float32).transpose(0, 1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

class TrajectoryModel(nn.Module):
    def __init__(self, pipeline, background, samp_model, cfg, gaussians, T_smooth, R_smooth, T_original = None, R_original = None):
        super().__init__()
        self.samp_model = samp_model
        self.gaussians = gaussians
        self.pipeline = pipeline
        self.background = background
        self.cfg = cfg
        self.random_exploration = cfg.random_exploration
        self.lr = cfg.learning_rate
        self.lr_rotate = 0.01
        self.current_epoch = 0
        self.T_smooth = T_smooth
        self.R_smooth = R_smooth
        if T_original is not None or R_original is not None:
            self.T_original = T_original
            self.R_original = R_original

    def get_score(self, image):
        if len(image.shape) == 3:
            image = image.unsqueeze(0)
        return get_score(image, self.samp_model, self.cfg)
    
    def render(self, R_matrix, T_matrix):
        view = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
        view.prepare_camera()
        image = render(view, self.gaussians, self.pipeline, self.background)["render"]
        torchvision.utils.save_image(image, 'image.png')

    def cal_aesthetic_gradient(self, batch_size = 15, eps = 3e-2):
        aesthetic_gradient_T = torch.zeros(self.T_smooth.shape)
        aesthetic_gradient_R = torch.zeros(self.R_smooth.shape)

        scores_left = []
        scores_right = []
        with torch.no_grad():
            for batch in range(int(len(self.T_smooth) / batch_size)):
                images_left = []
                images_right = []
                for step in range(batch * batch_size, batch * batch_size + batch_size):
                    T_matrix = self.T_smooth[step]
                    R_matrix = self.R_smooth[step]

                    view_left = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
                    view_left.T[0] = view_left.T[0] - eps
                    view_left.prepare_camera_from_world()
                    images_left.append(render(view_left, self.gaussians, self.pipeline, self.background)["render"])

                    view_right = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
                    view_right.T[0] = view_right.T[0] + eps
                    view_right.prepare_camera_from_world()
                    images_right.append(render(view_right, self.gaussians, self.pipeline, self.background)["render"])
            
                images_left = torch.stack(images_left)
                images_right = torch.stack(images_right)
                
                scores_left.append(self.get_score(images_left))
                scores_right.append(self.get_score(images_right))
        
            scores_left = torch.cat(scores_left, dim = 0).squeeze()
            scores_right = torch.cat(scores_right, dim = 0).squeeze()
            aesthetic_gradient_T[:, 0] = (scores_right - scores_left)/(2 * eps)

            scores_down = []
            scores_up = []
            
            for batch in range(int(len(self.T_smooth) / batch_size)):
                images_down = []
                images_up = []
                for step in range(batch * batch_size, batch * batch_size + batch_size):
                    T_matrix = self.T_smooth[step]
                    R_matrix = self.R_smooth[step]

                    view_down = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
                    view_down.T[1] = view_down.T[1] - eps
                    view_down.prepare_camera_from_world()
                    images_down.append(render(view_down, self.gaussians, self.pipeline, self.background)["render"])

                    view_up = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
                    view_up.T[1] = view_up.T[1] + eps
                    view_up.prepare_camera_from_world()
                    images_up.append(render(view_up, self.gaussians, self.pipeline, self.background)["render"])
            
                images_down = torch.stack(images_down)
                images_up = torch.stack(images_up)
                
                scores_down.append(self.get_score(images_down))
                scores_up.append(self.get_score(images_up))
            
            scores_down = torch.cat(scores_down).squeeze()
            scores_up = torch.cat(scores_up).squeeze()
            aesthetic_gradient_T[:, 1] = (scores_up - scores_down)/(2 * eps)

            scores_near = []
            scores_far = []
            
            for batch in range(int(len(self.T_smooth) / batch_size)):
                images_near = []
                images_far = []
                for step in range(batch * batch_size, batch * batch_size + batch_size):
                    T_matrix = self.T_smooth[step]
                    R_matrix = self.R_smooth[step]

                    view_near = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
                    view_near.T[2] = view_near.T[2] - eps
                    view_near.prepare_camera_from_world()
                    images_near.append(render(view_near, self.gaussians, self.pipeline, self.background)["render"])

                    view_far = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
                    view_far.T[2] = view_far.T[2] + eps
                    view_far.prepare_camera_from_world()
                    images_far.append(render(view_far, self.gaussians, self.pipeline, self.background)["render"])
            
                images_near = torch.stack(images_near)
                images_far = torch.stack(images_far)
                
                scores_near.append(self.get_score(images_near))
                scores_far.append(self.get_score(images_far))
            
            scores_near = torch.cat(scores_near).squeeze()
            scores_far = torch.cat(scores_far).squeeze()
            aesthetic_gradient_T[:, 2] = (scores_far - scores_near)/(2 * eps)

            scores_0_decay = []
            scores_0_plus= []
            
            for batch in range(int(len(self.T_smooth) / batch_size)):
                images_0_decay = []
                images_0_plus = []
                for step in range(batch * batch_size, batch * batch_size + batch_size):
                    T_matrix = self.T_smooth[step]
                    R_matrix = self.R_smooth[step]

                    view_0_decay = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
                    view_0_decay.R[0] = view_0_decay.R[0] - eps
                    view_0_decay.prepare_camera_from_world()
                    images_0_decay.append(render(view_0_decay, self.gaussians, self.pipeline, self.background)["render"])

                    view_0_plus = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
                    view_0_plus.R[0] = view_0_plus.R[0] + eps
                    view_0_plus.prepare_camera_from_world()
                    images_0_plus.append(render(view_0_plus, self.gaussians, self.pipeline, self.background)["render"])
            
                images_0_decay = torch.stack(images_0_decay)
                images_0_plus = torch.stack(images_0_plus)
                
                scores_0_decay.append(self.get_score(images_0_decay))
                scores_0_plus.append(self.get_score(images_0_plus))
            
            scores_0_decay = torch.cat(scores_0_decay).squeeze()
            scores_0_plus = torch.cat(scores_0_plus).squeeze()
            aesthetic_gradient_R[:, 0] = (scores_0_plus - scores_0_decay)/(2 * eps)

            scores_1_decay = []
            scores_1_plus= []
            
            for batch in range(int(len(self.T_smooth) / batch_size)):
                images_1_decay = []
                images_1_plus = []
                for step in range(batch * batch_size, batch * batch_size + batch_size):
                    T_matrix = self.T_smooth[step]
                    R_matrix = self.R_smooth[step]

                    view_1_decay = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
                    view_1_decay.R[1] = view_1_decay.R[1] - eps
                    view_1_decay.prepare_camera_from_world()
                    images_1_decay.append(render(view_1_decay, self.gaussians, self.pipeline, self.background)["render"])

                    view_1_plus = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
                    view_1_plus.R[1] = view_1_plus.R[1] + eps
                    view_1_plus.prepare_camera_from_world()
                    images_1_plus.append(render(view_1_plus, self.gaussians, self.pipeline, self.background)["render"])
            
                images_1_decay = torch.stack(images_1_decay)
                images_1_plus = torch.stack(images_1_plus)
                
                scores_1_decay.append(self.get_score(images_1_decay))
                scores_1_plus.append(self.get_score(images_1_plus))
            
            scores_1_decay = torch.cat(scores_1_decay).squeeze()
            scores_1_plus = torch.cat(scores_1_plus).squeeze()
            aesthetic_gradient_R[:, 1] = (scores_1_plus - scores_1_decay)/(2 * eps)

            scores_2_decay = []
            scores_2_plus= []
            
            for batch in range(int(len(self.T_smooth) / batch_size)):
                images_2_decay = []
                images_2_plus = []
                for step in range(batch * batch_size, batch * batch_size + batch_size):
                    T_matrix = self.T_smooth[step]
                    R_matrix = self.R_smooth[step]

                    view_2_decay = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
                    view_2_decay.R[2] = view_2_decay.R[2] - eps
                    view_2_decay.prepare_camera_from_world()
                    images_2_decay.append(render(view_2_decay, self.gaussians, self.pipeline, self.background)["render"])

                    view_2_plus = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
                    view_2_plus.R[2] = view_2_plus.R[2] + eps
                    view_2_plus.prepare_camera_from_world()
                    images_2_plus.append(render(view_2_plus, self.gaussians, self.pipeline, self.background)["render"])
                
                images_2_decay = torch.stack(images_2_decay)
                images_2_plus = torch.stack(images_2_plus)
                    
                scores_2_decay.append(self.get_score(images_2_decay))
                scores_2_plus.append(self.get_score(images_2_plus))
            
            scores_2_decay = torch.cat(scores_2_decay).squeeze()
            scores_2_plus = torch.cat(scores_2_plus).squeeze()
            aesthetic_gradient_R[:, 2] = (scores_2_plus - scores_2_decay)/(2 * eps)

            scores_3_decay = []
            scores_3_plus= []
            
            for batch in range(int(len(self.T_smooth) / batch_size)):
                images_3_decay = []
                images_3_plus = []
                for step in range(batch * batch_size, batch * batch_size + batch_size):
                    T_matrix = self.T_smooth[step]
                    R_matrix = self.R_smooth[step]

                    view_3_decay = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
                    view_3_decay.R[3] = view_3_decay.R[3] - eps
                    view_3_decay.prepare_camera_from_world()
                    images_3_decay.append(render(view_3_decay, self.gaussians, self.pipeline, self.background)["render"])

                    view_3_plus = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
                    view_3_plus.R[3] = view_3_plus.R[3] + eps
                    view_3_plus.prepare_camera_from_world()
                    images_3_plus.append(render(view_3_plus, self.gaussians, self.pipeline, self.background)["render"])
            
                images_3_decay = torch.stack(images_3_decay)
                images_3_plus = torch.stack(images_3_plus)
                
                scores_3_decay.append(self.get_score(images_3_decay))
                scores_3_plus.append(self.get_score(images_3_plus))
            
            scores_3_decay = torch.cat(scores_3_decay).squeeze()
            scores_3_plus = torch.cat(scores_3_plus).squeeze()
            aesthetic_gradient_R[:, 3] = (scores_3_plus - scores_3_decay)/(2 * eps)

        # print(aesthetic_gradient_R)
        # print(aesthetic_gradient_T)

        return np.array(aesthetic_gradient_R), np.array(aesthetic_gradient_T)

        # translation_diff_plus = np.linalg.norm(view_point_plus.T - self.T_smooth[step - 1], axis = 0)
        # translation_diff_decay = np.linalg.norm(view_point_decay.T - self.T_smooth[step - 1], axis = 0)
        # translation_loss = (translation_diff_decay - translation_diff_plus)/(2 * eps)
        
        # rotation_diff_plus = np.degrees((R.from_quat(view_point_plus.R) * R.from_quat(self.R_smooth[step - 1]).inv()).magnitude())
        # rotation_diff_decay = np.degrees((R.from_quat(view_point_decay.R) * R.from_quat(self.R_smooth[step - 1]).inv()).magnitude())
        # rotation_loss = (rotation_diff_decay - rotation_diff_plus)/(2 * eps)

    def cal_diff_gradient(self, eps = 3e-2):
        first_diff_gradient_T = np.zeros(self.T_smooth.shape)
        second_diff_gradient_T = np.zeros(self.T_smooth.shape)
        diff_gradient_R = np.zeros(self.R_smooth.shape)
        T_left = np.array(self.T_smooth)
        T_right = np.array(self.T_smooth)
        T_down = np.array(self.T_smooth)
        T_up = np.array(self.T_smooth)
        T_near = np.array(self.T_smooth)
        T_far = np.array(self.T_smooth)

        R_0_decay = np.array(self.R_smooth)
        R_0_plus = np.array(self.R_smooth)
        R_1_decay = np.array(self.R_smooth)
        R_1_plus = np.array(self.R_smooth)
        R_2_decay = np.array(self.R_smooth)
        R_2_plus = np.array(self.R_smooth)
        R_3_decay = np.array(self.R_smooth)
        R_3_plus = np.array(self.R_smooth)
        # T_left[:, 0] = T_left[:, 0] - eps * (1 + 5 * np.random.randn(self.T_smooth.shape[0]))
        # T_right[:, 0] = T_right[:, 0] + eps * (1 + 5 * np.random.randn(self.T_smooth.shape[0]))
        # T_down[:, 1] = T_down[:, 1] - eps * (1 + 5 * np.random.randn(self.T_smooth.shape[0]))
        # T_up[:, 1] = T_up[:,1] + eps * (1 + 5 * np.random.randn(self.T_smooth.shape[0]))
        # T_near[:, 2] = T_near[:, 2] - eps * (1 + 5 * np.random.randn(self.T_smooth.shape[0]))
        # T_far[:, 2] = T_far[:, 2] + eps * (1 + 5 * np.random.randn(self.T_smooth.shape[0]))
        # R_0_decay[:, 0] = R_0_decay[:, 0] - eps * (1 + 5 * np.random.randn(self.R_smooth.shape[0]))
        # R_0_plus[:, 0] = R_0_plus[:, 0] + eps * (1 + 5 * np.random.randn(self.R_smooth.shape[0]))
        # R_1_decay[:, 1] = R_1_decay[:, 1] - eps * (1 + 5 * np.random.randn(self.R_smooth.shape[0]))
        # R_1_plus[:, 1] = R_1_plus[:, 1] + eps * (1 + 5 * np.random.randn(self.R_smooth.shape[0]))
        # R_2_decay[:, 2] = R_2_decay[:, 2] - eps * (1 + 5 * np.random.randn(self.R_smooth.shape[0]))
        # R_2_plus[:, 2] = R_2_plus[:, 2] + eps * (1 + 5 * np.random.randn(self.R_smooth.shape[0]))
        # R_3_decay[:, 3] = R_3_decay[:, 3] - eps * (1 + 5 * np.random.randn(self.R_smooth.shape[0]))
        # R_3_plus[:, 3] = R_3_plus[:, 3] + eps * (1 + 5 * np.random.randn(self.R_smooth.shape[0]))

        T_left[:, 0] = T_left[:, 0] - eps
        T_right[:, 0] = T_right[:, 0] + eps
        T_down[:, 1] = T_down[:, 1] - eps
        T_up[:, 1] = T_up[:,1] + eps
        T_near[:, 2] = T_near[:, 2] - eps
        T_far[:, 2] = T_far[:, 2] + eps
        R_0_decay[:, 0] = R_0_decay[:, 0] - eps
        R_0_plus[:, 0] = R_0_plus[:, 0] + eps
        R_1_decay[:, 1] = R_1_decay[:, 1] - eps
        R_1_plus[:, 1] = R_1_plus[:, 1] + eps
        R_2_decay[:, 2] = R_2_decay[:, 2] - eps
        R_2_plus[:, 2] = R_2_plus[:, 2] + eps
        R_3_decay[:, 3] = R_3_decay[:, 3] - eps
        R_3_plus[:, 3] = R_3_plus[:, 3] + eps

        translation_diff_left = T_left[1:] - self.T_smooth[:-1]
        translation_diff_right = T_right[1:] - self.T_smooth[:-1]
        translation_first_left = np.linalg.norm(translation_diff_left, axis = 1)
        translation_first_right = np.linalg.norm(translation_diff_right, axis = 1)
        translation_second_left = np.linalg.norm(translation_diff_left[1:] - translation_diff_left[:-1], axis = 1)
        translation_second_right = np.linalg.norm(translation_diff_right[1:] - translation_diff_right[:-1], axis = 1)
        first_diff_gradient_T[1:, 0] = (translation_first_left - translation_first_right)/(2 * eps)
        second_diff_gradient_T[2:, 0] = (translation_second_left - translation_second_right)/(2 * eps)

        translation_diff_down = T_down[1:] - self.T_smooth[:-1]
        translation_diff_up = T_up[1:] - self.T_smooth[:-1]
        translation_first_down = np.linalg.norm(translation_diff_down, axis = 1)
        translation_first_up = np.linalg.norm(translation_diff_up, axis = 1)
        translation_second_down = np.linalg.norm(translation_diff_down[1:] - translation_diff_down[:-1], axis = 1)
        translation_second_up = np.linalg.norm(translation_diff_up[1:] - translation_diff_up[:-1], axis = 1)
        first_diff_gradient_T[1:, 1] = (translation_first_down - translation_first_up)/(2 * eps)
        second_diff_gradient_T[2:, 1] = (translation_second_down - translation_second_up)/(2 * eps)

        translation_diff_near = T_near[1:] - self.T_smooth[:-1]
        translation_diff_far = T_far[1:] - self.T_smooth[:-1]
        translation_first_near = np.linalg.norm(translation_diff_near, axis = 1)
        translation_first_far = np.linalg.norm(translation_diff_far, axis = 1)
        translation_second_near = np.linalg.norm(translation_diff_near[1:] - translation_diff_near[:-1], axis = 1)
        translation_second_far = np.linalg.norm(translation_diff_far[1:] - translation_diff_far[:-1], axis = 1)
        first_diff_gradient_T[1:, 0] = (translation_first_near - translation_first_far)/(2 * eps)
        second_diff_gradient_T[2:, 0] = (translation_second_near - translation_second_far)/(2 * eps)

        rotation_diff_0_decay = np.degrees((R.from_quat(R_0_decay[1:]) * R.from_quat(self.R_smooth[:-1]).inv()).magnitude())
        rotation_diff_0_plus = np.degrees((R.from_quat(R_0_plus[1:]) * R.from_quat(self.R_smooth[:-1]).inv()).magnitude())
        diff_gradient_R[1:, 0] = (rotation_diff_0_decay - rotation_diff_0_plus)/(2 * eps)

        rotation_diff_1_decay = np.degrees((R.from_quat(R_1_decay[1:]) * R.from_quat(self.R_smooth[:-1]).inv()).magnitude())
        rotation_diff_1_plus = np.degrees((R.from_quat(R_1_plus[1:]) * R.from_quat(self.R_smooth[:-1]).inv()).magnitude())
        diff_gradient_R[1:, 1] = (rotation_diff_1_decay - rotation_diff_1_plus)/(2 * eps)

        rotation_diff_2_decay = np.degrees((R.from_quat(R_2_decay[1:]) * R.from_quat(self.R_smooth[:-1]).inv()).magnitude())
        rotation_diff_2_plus = np.degrees((R.from_quat(R_2_plus[1:]) * R.from_quat(self.R_smooth[:-1]).inv()).magnitude())
        diff_gradient_R[1:, 2] = (rotation_diff_2_decay - rotation_diff_2_plus)/(2 * eps)

        rotation_diff_3_decay = np.degrees((R.from_quat(R_3_decay[1:]) * R.from_quat(self.R_smooth[:-1]).inv()).magnitude())
        rotation_diff_3_plus = np.degrees((R.from_quat(R_3_plus[1:]) * R.from_quat(self.R_smooth[:-1]).inv()).magnitude())
        diff_gradient_R[1:, 3] = (rotation_diff_3_decay - rotation_diff_3_plus)/(2 * eps)

        return diff_gradient_R, first_diff_gradient_T + second_diff_gradient_T
    
    def train_batch(self, batch_size = 15, epochs = 10):
        total_score = 0
        self.plot_trajectory(image_name = 'old_trajectory', plot_gaussian = True)
        self.plot_trajectory(image_name = 'old_trajectory_no_gaussian', plot_gaussian = False)
        print('-' * 50)

        print('Calculating initial aesthetic score...')
        for step in tqdm((range(len(self.T_smooth)))):
            view_point = ViewpointCamera(R_matrix = self.R_smooth[step], T_matrix = self.T_smooth[step], image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
            view_point.prepare_camera_from_world()
            image = render(view_point, self.gaussians, self.pipeline, self.background)["render"]
            # torchvision.utils.save_image(image, os.path.join(str(cfg.image_path), str(step + 1) + '.png'))
            total_score = total_score + self.get_score(image).item()
        print('Initial aesthetic score: ' + str(total_score/len(self.T_smooth)))
        #make_video()
        
        print('Start training...')
        
        scores = {'score': []}
        T_diffs = {'T_diff': []}
        R_diffs = {'R_diff': []}

        with tqdm(range(epochs), unit = 'Epoch', desc = 'Train') as tqdm_loader:
            for epoch in tqdm_loader:
                total_score = 0
                # print('Epoch ' + str(epoch + 1) + ' training...')
                diff_gradient_R, diff_gradient_T = self.cal_diff_gradient()
                aesthetic_gradient_R, aesthetic_gradient_T = self.cal_aesthetic_gradient(batch_size = batch_size)
                # print(self.T_smooth.shape)
                # print(aesthetic_gradient_T.shape)
                self.T_smooth = self.T_smooth + self.lr * (1 * aesthetic_gradient_T + 0.2 * diff_gradient_T)
                self.R_smooth = self.R_smooth + self.lr * 0.1 * (1 * aesthetic_gradient_R + 0.2 * diff_gradient_R)

                for step in (range(len(self.T_smooth))):
                    view_point = ViewpointCamera(R_matrix = self.R_smooth[step], T_matrix = self.T_smooth[step], image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
                    view_point.prepare_camera_from_world()
                    image = render(view_point, self.gaussians, self.pipeline, self.background)["render"]
                    if epoch == epochs - 1:
                        torchvision.utils.save_image(image, os.path.join(str(cfg.image_path), str(step + 1) + '.png'))
                    total_score = total_score + self.get_score(image).item()
                
                self.plot_trajectory(image_name = 'trajectory' + str(epoch), make_gif = False)
                T_diff = np.mean(np.abs(diff_gradient_T))
                R_diff = np.mean(np.abs(diff_gradient_R))
                score = total_score/len(self.T_smooth)
                scores['score'].append(score)
                T_diffs['T_diff'].append(T_diff)
                R_diffs['R_diff'].append(R_diff)
                tqdm_loader.set_postfix(avg_score = score, avg_a_R = np.mean(aesthetic_gradient_R), avg_a_T = np.mean(aesthetic_gradient_T), avg_d_R = R_diff, avg_d_T = T_diff)
        
        self.plot_trajectory(image_name = 'new_trajectory', plot_gaussian = True)
        self.plot_trajectory(image_name = 'new_trajectory_no_gaussian', plot_gaussian = False)
        show_curve(scores, 'score')
        show_curve(T_diffs, 'T')
        show_curve(R_diffs, 'R')
        make_video()

    def train_once(self, step, eps = 3e-2):
        with torch.no_grad():
            T_matrix = self.T_smooth[step]
            R_matrix = self.R_smooth[step]

            view_left = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
            view_left.T[0] = view_left.T[0] - eps
            view_left.prepare_camera()
            view_right = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
            view_right.T[0] = view_right.T[0] + eps
            view_right.prepare_camera()
            x_gradient, x_aesthetic_loss, x_diff_loss = self.criterion(view_right, view_left, step, eps)

            view_down = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
            view_down.T[1] = view_down.T[1] - eps
            view_down.prepare_camera()
            view_up = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
            view_up.T[1] = view_up.T[1] + eps
            view_up.prepare_camera()
            y_gradient, y_aesthetic_loss, y_diff_loss = self.criterion(view_up, view_down, step, eps)

            view_near = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
            view_near.T[2] = view_near.T[2] - eps
            view_near.prepare_camera()
            view_far = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
            view_far.T[2] = view_far.T[2] + eps
            view_far.prepare_camera()
            z_gradient, z_aesthetic_loss, z_diff_loss = self.criterion(view_far, view_near, step, eps)

            view_0_decay = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
            view_0_decay.R[0] = view_0_decay.R[0] - eps
            view_0_decay.prepare_camera()
            view_0_plus = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
            view_0_plus.R[0] = view_0_plus.R[0] + eps
            view_0_plus.prepare_camera()
            R_0_gradient, R_0_aesthetic_loss, R_0_diff_loss= self.criterion(view_0_plus, view_0_decay, step, eps)
        
            view_1_decay = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
            view_1_decay.R[1] = view_1_decay.R[1] - eps
            view_1_decay.prepare_camera()
            view_1_plus = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
            view_1_plus.R[1] = view_1_plus.R[1] + eps
            view_1_plus.prepare_camera()
            R_1_gradient, R_1_aesthetic_loss, R_1_diff_loss= self.criterion(view_1_plus, view_1_decay, step, eps)

            view_2_decay = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
            view_2_decay.R[2] = view_2_decay.R[2] - eps
            view_2_decay.prepare_camera()
            view_2_plus = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
            view_2_plus.R[2] = view_2_plus.R[2] + eps
            view_2_plus.prepare_camera()
            R_2_gradient, R_2_aesthetic_loss, R_2_diff_loss = self.criterion(view_2_plus, view_2_decay, step, eps)

            view_3_decay = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
            view_3_decay.R[3] = view_3_decay.R[3] - eps
            view_3_decay.prepare_camera()
            view_3_plus = ViewpointCamera(R_matrix = R_matrix, T_matrix = T_matrix, image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
            view_3_plus.R[3] = view_3_plus.R[3] + eps
            view_3_plus.prepare_camera()
            R_3_gradient, R_3_aesthetic_loss, R_3_diff_loss = self.criterion(view_3_plus, view_3_decay, step, eps)

            self.T_smooth[step][0] = self.T_smooth[step][0] + self.lr * x_gradient
            self.T_smooth[step][1] = self.T_smooth[step][1] + self.lr * y_gradient
            self.T_smooth[step][2] = self.T_smooth[step][2] + self.lr * z_gradient

            self.R_smooth[step][0] = self.R_smooth[step][0] + self.lr * R_0_gradient
            self.R_smooth[step][1] = self.R_smooth[step][1] + self.lr * R_1_gradient
            self.R_smooth[step][2] = self.R_smooth[step][2] + self.lr * R_2_gradient
            self.R_smooth[step][3] = self.R_smooth[step][3] + self.lr * R_3_gradient

            loss = x_gradient + y_gradient + z_gradient + R_0_gradient + R_1_gradient + R_2_gradient + R_3_gradient
            aesthetic_loss = x_aesthetic_loss + y_aesthetic_loss + z_aesthetic_loss + R_0_aesthetic_loss + R_1_aesthetic_loss + R_2_aesthetic_loss + R_3_aesthetic_loss
            diff_loss = x_diff_loss + y_diff_loss + z_diff_loss + R_0_diff_loss + R_1_diff_loss + R_2_diff_loss + R_3_diff_loss

            return loss.item(), aesthetic_loss.item(), diff_loss

    def train(self, epochs = 10):
        self.plot_trajectory(image_name = 'old_trajectory.png')
        print('-' * 50)
        print('Start training, epochs = ' + str(epochs))
        total_score = 0

        print('Calculating initial aesthetic score...')
        for step in tqdm((range(len(self.T_smooth)))):
            view_point = ViewpointCamera(R_matrix = self.R_smooth[step], T_matrix = self.T_smooth[step], image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
            view_point.prepare_camera()
            image = render(view_point, self.gaussians, self.pipeline, self.background)["render"]
            total_score = total_score + self.get_score(image).item()
        print('Initial aesthetic score: ' + str(total_score/len(self.T_smooth)))
        
        print('Start training...')
        for epoch in range(epochs):
            print('Epoch ' + str(epoch + 1) + ' training...')
            total_score = 0
            total_loss = 0
            total_aesthetic_loss = 0
            total_diff_loss = 0
            with tqdm(range(len(self.T_smooth)), unit = 'Step', desc = 'Train') as tqdm_loader:
                for step in tqdm_loader:
                    loss, aesthetic_loss, diff_loss =  self.train_once(step)

                    total_loss = total_loss + loss
                    total_aesthetic_loss = total_aesthetic_loss + aesthetic_loss
                    total_diff_loss = total_diff_loss + diff_loss

                    # self.render_once(step, '/disk2/twhuang/test_image/flower/test')
                    tqdm_loader.set_postfix(avg_loss = total_loss / (step + 1), avg_aesthetic_loss = total_aesthetic_loss / (step + 1), avg_diff_loss = total_diff_loss/ (step + 1))

            self.plot_trajectory(image_name = 'trajectory' + str(epoch) + '.png')

            print('Calculating ' + str(epoch + 1) + ' aesthetic score...')

            for step in tqdm((range(len(self.T_smooth)))):
                view_point = ViewpointCamera(R_matrix = self.R_smooth[step], T_matrix = self.T_smooth[step], image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
                view_point.prepare_camera()
                image = render(view_point, self.gaussians, self.pipeline, self.background)["render"]
                torchvision.utils.save_image(image, os.path.join(str(cfg.image_path), str(step + 1) + '.png'))
                total_score = total_score + self.get_score(image).item()
            print(str(epoch + 1) + ' aesthetic score: ' + str(total_score/len(self.T_smooth)))
        
        self.plot_trajectory(image_name = 'new_trajectory.png')
        make_video()

    def criterion(self, view_point_plus, view_point_decay, step, eps):
        aesthetic_loss = (self.get_score(render(view_point_plus, self.gaussians, self.pipeline, self.background)["render"]) - self.get_score(render(view_point_decay, self.gaussians, self.pipeline, self.background)["render"]))/(2 * eps)
        
        if step == 0:
            translation_loss = 0
            rotation_loss = 0
        else:
            translation_diff_plus = np.linalg.norm(view_point_plus.T - self.T_smooth[step - 1], axis = 0)
            translation_diff_decay = np.linalg.norm(view_point_decay.T - self.T_smooth[step - 1], axis = 0)
            translation_loss = (translation_diff_decay - translation_diff_plus)/(2 * eps)
            
            rotation_diff_plus = np.degrees((R.from_quat(view_point_plus.R) * R.from_quat(self.R_smooth[step - 1]).inv()).magnitude())
            rotation_diff_decay = np.degrees((R.from_quat(view_point_decay.R) * R.from_quat(self.R_smooth[step - 1]).inv()).magnitude())
            rotation_loss = (rotation_diff_decay - rotation_diff_plus)/(2 * eps)
        
        diff_loss = 10 * (translation_loss + rotation_loss)
        loss = aesthetic_loss + diff_loss

        return loss, aesthetic_loss, diff_loss
            
    def render_once(self, index, path = None):
        with torch.no_grad():
            view_point = ViewpointCamera(R_matrix = self.R_smooth[index], T_matrix = self.T_smooth[index], image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
            view_point.prepare_camera()
            image = render(view_point, self.gaussians, self.pipeline, self.background)["render"]
            if not path:
                torchvision.utils.save_image(image, os.path.join('./', 'image_' + str(index + 1) + '.png'))
            else:
                torchvision.utils.save_image(image, os.path.join(str(path), 'image_' + str(index + 1) + '.png'))
    
    def plot_trajectory(self, path = None, fig_size = (48, 48), image_name = 'image', plot_gaussian = False, make_gif = True):
        rotation_matrices = R.from_quat(self.R_smooth).as_matrix()
        arrow_directions_0 = rotation_matrices[:, :, 0]
        arrow_directions_1 = rotation_matrices[:, :, 1]
        arrow_directions_2 = rotation_matrices[:, :, 2]
        fig = plt.figure(figsize = fig_size)
        ax = fig.add_subplot(111, projection='3d')

        if plot_gaussian:
            indices = []
            xyz_points = np.array(self.gaussians.get_xyz.cpu())
            # print(xyz_points)
            for i in tqdm(range(len(xyz_points))):
                if i % 4 != 0:
                    continue
                flag = True
                xyz = xyz_points[i]
                if xyz[0] > 2 or xyz[0] < -6:
                    flag = False
                if xyz[2] > 0:
                    flag = False
                if xyz[1] > 2 or xyz[1] < -2:
                    flag = False
                # if xyz[1] > 0 or xyz[1] < -1:
                #     flag = False

                if flag:
                    indices.append(i)

            indices = np.array(indices)
            # print(indices)
            # indices = np.arange(0, len(xyz_points), 100)
            xyz_points = xyz_points[indices]
            colors = SH2RGB(self.gaussians._features_dc)
            
            colors = np.array(torch.clamp(colors * 255, 0, 255).int().cpu())
            colors = colors[indices]
            ax.scatter(xyz_points[:, 0], xyz_points[:, 1], xyz_points[:, 2], c = colors / 255.0, marker='o', s = 1)
           
        ax.plot(T_world[:, 0], T_world[:, 1], T_world[:, 2], label='Smoothed Translation')
        ax.scatter(T_world[:, 0], T_world[:, 1], T_world[:, 2], c='r', marker='o')

        for i in range(len(self.T_smooth)):
            # if self.T_smooth[i, 1] <= -0.3:
            #     ax.quiver(self.T_smooth[i, 0], self.T_smooth[i, 1], self.T_smooth[i, 2], 
            #             arrow_directions_2[i, 0], arrow_directions_2[i, 1], arrow_directions_2[i, 2], length=0.015, normalize=True, color='yellow')
            # else:
            ax.quiver(self.T_smooth[i, 0], self.T_smooth[i, 1], self.T_smooth[i, 2], 
                    arrow_directions_0[i, 0], arrow_directions_0[i, 1], arrow_directions_0[i, 2], length=0.015, normalize=True, color='g')
            ax.quiver(self.T_smooth[i, 0], self.T_smooth[i, 1], self.T_smooth[i, 2], 
                      arrow_directions_1[i, 0], arrow_directions_1[i, 1], arrow_directions_1[i, 2], length=0.015, normalize=True, color='r')
            ax.quiver(self.T_smooth[i, 0], self.T_smooth[i, 1], self.T_smooth[i, 2], 
                      arrow_directions_2[i, 0], arrow_directions_2[i, 1], arrow_directions_2[i, 2], length=0.015, normalize=True, color='b')
            
        if self.T_original is not None and self.R_original is not None:
            rotation_matrices_original = self.R_original
            arrow_directions_original = rotation_matrices_original[:, :, 2]
            ax.scatter(self.T_original[:, 0], self.T_original[:, 1], self.T_original[:, 2], c='pink', marker='o')
            for i in range(len(self.T_original)):
                ax.quiver(self.T_original[i, 0], self.T_original[i, 1], self.T_original[i, 2], 
                        arrow_directions_original[i, 0], arrow_directions_original[i, 1], arrow_directions_original[i, 2], length=0.08, normalize=True, color='purple')
        
        ax.set_ylim(ax.get_ylim()[::-1])
    
        # ax.set_box_aspect([1, 1, 1])
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.legend()
        if make_gif:
            ani = FuncAnimation(fig, lambda i: ax.view_init(elev=30, azim=i), frames=np.arange(0, 360, 1), interval=10)

        if not path:
            plt.savefig(os.path.join('./', image_name + '.png'))
            if make_gif:
                ani.save(os.path.join('./', image_name + '.gif'), writer='imagemagick', fps=30)
        else:
            plt.savefig(os.path.join(path, image_name + '.png'))
            if make_gif:
                ani.save(os.path.join(path, image_name + '.gif'), writer='imagemagick', fps=30)

def SH2RGB(sh, C0 = 0.28209479177387814):
    return sh * C0 + 0.5

if __name__ == "__main__":
    with torch.no_grad():
        jsonFile = open('/home/twhuang/experiment/Base/utils/transforms_train.json','r')
        viewpoint_file = json.load(jsonFile)
        parser = ArgumentParser(description="Testing script parameters")
        model = ModelParams(parser, sentinel=True)
        pipeline = PipelineParams(parser)
        parser.add_argument("--iteration", default=-1, type=int)
        parser.add_argument("--skip_train", action="store_true")
        parser.add_argument("--skip_test", action="store_true")
        parser.add_argument("--quiet", action="store_true")
        args = get_combined_args(parser)
        print("Rendering " + args.model_path)
        safe_state(args.quiet)
        
        cfg = Config()
        if not os.path.exists(cfg.image_path):
            os.makedirs(cfg.image_path)

        samp_model = torch.load('/disk2/twhuang/SAMP_Dataset/model/sampnet_model.pkl').to(cfg.device)
        dataset = model.extract(args)
        gaussians = GaussianModel(dataset.sh_degree)
        
        scene = Scene(dataset, gaussians, load_iteration = args.iteration, shuffle=False)
        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype = torch.float32, device = cfg.device)
        pipeline = pipeline.extract(args)

        with open('/disk2/twhuang/test_image/pose.json', 'r') as file:
            data = json.load(file)

        poses = data['pose']

        # random.shuffle(poses)

        R_list = [pose['R'] for pose in poses]
        T_list = [pose['T'] for pose in poses]

        # R_list = []
        # T_list = []
        # for index, pose in enumerate(poses):
        #     if index == 8 or index == 6 or index == 3:
        #         R_list.append(pose['R'])
        #         T_list.append(pose['T'])

        # with torch.no_grad():
        #     for i in range(len(R_list)):
        #         viewpoint_camera = ViewpointCamera(R = np.array(R_list[i]), T = np.array(T_list[i]), image_width = cfg.image_width_coarse, image_height = cfg.image_height_coarse)
        #         viewpoint_camera.prepare_camera()
        #         model.viewpointCamera = viewpoint_camera
        #         image = render(model.viewpointCamera, gaussians, pipeline, background)["render"]
        #         torchvision.utils.save_image(image, os.path.join('./', str(i) + '.png'))
       
        # R_list = [R_matrix]
        # T_list = [T_matrix]

        R_list = np.array(R_list)
        quaternions = R.from_matrix(R_list).as_quat()
        T_list = np.array(T_list)

        T_world = []
        R_world = []
        for i in range(len(T_list)):
            view = ViewpointCamera(quaternions[i], T_list[i])
            view.prepare_camera()
            T_world.append(np.array(view.camera_center.cpu()))
            R_world.append(np.array(view.world_view_transform.inverse()[:3, :3].cpu()))
        T_world = np.array(T_world)
        R_world = np.array(R_world)
        # print(T_world)

        t = np.arange(len(T_world))
        tck, u = splprep([T_world[:,0], T_world[:,1], T_world[:,2]], u=t, s=0.1, k=3)
        u_new = np.linspace(0, len(T_world) - 1, 300)
        T_smooth = splev(u_new, tck)

        quaternions = R.from_matrix(R_world).as_quat()
        tck, u = splprep([quaternions[:,0], quaternions[:,1], quaternions[:,2], quaternions[:,3]], u=t, s=0.1, k=3)
        quaternions_smooth = splev(u_new, tck)
        R_smooth = np.array(quaternions_smooth).T
        T_smooth = np.array(T_smooth).T

        xyz_points = np.array(gaussians.get_xyz.cpu())
        colors = SH2RGB(gaussians._features_dc)
        colors = np.array(torch.clamp(colors * 255, 0, 255).int().cpu())
        # print(xyz_points)
        # np.save('/disk2/twhuang/Github/R_array.npy', R_smooth, allow_pickle = True, fix_imports = True)
        # np.save('/disk2/twhuang/Github/T_array.npy', T_smooth, allow_pickle = True, fix_imports = True)
        # np.save('/disk2/twhuang/Github/xyz_array.npy', xyz_points, allow_pickle = True, fix_imports = True)
        # np.save('/disk2/twhuang/Github/colors_array.npy', colors, allow_pickle = True, fix_imports = True)
        # R_matrix = R.from_matrix(np.array([[ 0.43653706,  0.10943519, -0.89300578],
        #         [ 0.2397012,   0.94255093,  0.23268237],
        #         [ 0.86716707, -0.31562903,  0.38522667]])).as_quat()
        # T_matrix = np.array([ 0.07904965, -0.85014549,  3.46808705])

        # view = ViewpointCamera()

        trajectory_model = TrajectoryModel(pipeline, background, samp_model, cfg, gaussians, T_smooth, R_smooth, T_world, R_world)
        # trajectory_model.render(R_matrix, T_matrix)
        trajectory_model.train_batch()