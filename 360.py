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
from PIL import Image
import numpy as np
from sklearn.decomposition import PCA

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
        [torch.cos(th), 0, torch.sin(th)],
        [0, 1, 0],
        [-torch.sin(th), 0, torch.cos(th)]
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

def make_video(folder_path = '/disk2/twhuang/test_image/flower/', data = 'trajectory/', video_name = 'output_video_1_1.mp4'):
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

def show_curve(data, file_name = 'learning_curve.png', title = 'Learning Curve', x = 'step', y = 'score'):
    plt.figure()
    plt.title(title)
    for i in data:
        plt.plot(data[i], label = i)
    plt.xlabel(x)
    plt.ylabel(y)
    plt.legend()
    plt.savefig(file_name)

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
        R_matrix = torch.tensor(self.R, dtype=torch.float32)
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
        # R_matrix = torch.tensor(R.from_quat(self.R).as_matrix(), dtype=torch.float32)
        self.world_view_transform[:3, :3] = self.R
        self.world_view_transform[3, :3] = self.T
        self.world_view_transform = self.world_view_transform.inverse()
        self.projection_matrix = torch.tensor(getProjectionMatrix(znear = self.znear, zfar = self.zfar, fovX = self.FoVx, fovY = self.FoVy), dtype=torch.float32).transpose(0, 1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

def SH2RGB(sh, C0 = 0.28209479177387814):
    return sh * C0 + 0.5

def get_energy(node, last_node, aesthetic_score_weight = 1, first_diff_weight = 1):
    aesthetic_score = node['score'] + last_node['energe']
    diff = node['T_world'] - last_node['T_world']
    first_diff = np.linalg.norm(diff)
    energy = aesthetic_score_weight * aesthetic_score - first_diff_weight * first_diff

    return energy, aesthetic_score, first_diff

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

        R_list = [pose['R'] for pose in poses]
        T_list = [pose['T'] for pose in poses]

        R_list = np.array(R_list)
        T_list = np.array(T_list)

        parallel_angel_unit = 2
        vertical_angel_unit = 2

        parallel_angel_list = [angel for angel in range(0, 181, parallel_angel_unit)]
        vertical_angel_list = [angel for angel in range(0, 361, vertical_angel_unit)]

        T_initial = np.array(T_list[9])
        R_initial = np.array(R_list[9])

        T_origon = np.array([0.1437455,  0.34177192, 0.0674049])

        # T_list = []
        # T_list_first = []
        parallel_tree = {}
        for parallel_angel in parallel_angel_list:
            tree_node = {}
            parallel_tree[str(parallel_angel)] = tree_node

        root_node = {}
        root_node['parellel_angel'] = 0
        root_node['vertical_angel'] = 0
        T_matrix = np.array(T_origon)
        R_matrix = np.array(R_initial)
        T_matrix = T_matrix + 3 * np.array([
            np.cos(np.radians(0)) * np.sin(np.radians(0)), 
            np.sin(np.radians(0)) * np.sin(np.radians(0)), 
            np.cos(np.radians(0))
        ])

        view = ViewpointCamera(R_matrix, T_matrix, image_width = cfg.image_width, image_height = cfg.image_height)
        view.prepare_camera()
        T_world = np.array(view.camera_center.cpu())
        R_world = np.array(view.world_view_transform.inverse()[:3, :3].cpu())

        vertical_angle_rad = np.radians(0)
        parallel_angle_rad = np.radians(0)
        R_world = np.array(rot_psi(np.sin(vertical_angle_rad) * parallel_angle_rad)) @ np.array(rot_theta(-np.cos(vertical_angle_rad) * parallel_angle_rad)) @ R_world
        
        root_node['T_world'] = T_world
        root_node['R_world'] = R_world
        view = ViewpointCamera(R_world, T_world, image_width = cfg.image_width, image_height = cfg.image_height)
        view.prepare_camera_from_world()
        image = render(view, gaussians, pipeline, background)["render"]
        root_node['score'] = get_score(image.unsqueeze(0), samp_model, cfg).cpu().item()
        root_node['best_path'] = ['0_0']
        root_node['energe'] = root_node['score']
        torchvision.utils.save_image(image, '/disk2/twhuang/test_image/flower/test/0_0.png')
        parallel_tree['0']['0'] = root_node
        
        second_parallel_angel = parallel_angel_list[1]
        second_parallel_tree = {}
        for vertical_angel in vertical_angel_list:
            vertical_node = {}
            vertical_node['parellel_angel'] = second_parallel_angel
            vertical_node['vertical_angel'] = vertical_angel
            T_matrix = np.array(T_origon)
            R_matrix = np.array(R_initial)
            vertical_angle_rad = np.radians(vertical_angel)
            parallel_angle_rad = np.radians(second_parallel_angel)
            T_matrix = T_matrix + 3 * np.array([
                np.cos(np.radians(vertical_angel)) * np.sin(np.radians(second_parallel_angel)), 
                np.sin(np.radians(vertical_angel)) * np.sin(np.radians(second_parallel_angel)), 
                np.cos(np.radians(second_parallel_angel))
            ])
            
            view = ViewpointCamera(R_matrix, T_matrix, image_width = cfg.image_width, image_height = cfg.image_height)
            view.prepare_camera()
            T_world = np.array(view.camera_center.cpu())
            R_world = np.array(view.world_view_transform.inverse()[:3, :3].cpu())

            if 0 <= second_parallel_angel <= 90 or 270 <= second_parallel_angel <= 360:
                R_world = np.array(rot_psi(np.sin(vertical_angle_rad) * parallel_angle_rad)) @ np.array(rot_theta(-np.cos(vertical_angle_rad) * parallel_angle_rad)) @ R_world
            else:
                R_world = np.array(rot_psi(np.sin(vertical_angle_rad) * (180 - parallel_angle_rad))) @ np.array(rot_theta(np.cos(vertical_angle_rad) * (180 - parallel_angle_rad))) @ R_world
                # R_world = np.array(rot_psi(np.sin(vertical_angle_rad) * parallel_angle_rad)) @ np.array(rot_theta(-np.cos(vertical_angle_rad) * parallel_angle_rad)) @ np.array(rot_phi(np.pi)) @ R_world

            vertical_node['T_world'] = T_world
            vertical_node['R_world'] = R_world
            
            view = ViewpointCamera(R_world, T_world, image_width = cfg.image_width, image_height = cfg.image_height)
            view.prepare_camera_from_world()
            image = render(view, gaussians, pipeline, background)["render"]
            vertical_node['score'] = get_score(image.unsqueeze(0), samp_model, cfg).cpu().item()
            vertical_node['best_path'] = root_node['best_path'][:]
            vertical_node['best_path'].append(str(second_parallel_angel) + '_' + str(vertical_angel))
            vertical_node['energe'] = root_node['energe'] + vertical_node['score']
            torchvision.utils.save_image(image, '/disk2/twhuang/test_image/flower/test/' + str(second_parallel_angel) + '_' + str(vertical_angel) + '.png')
            second_parallel_tree[str(vertical_angel)] = vertical_node
        
        parallel_tree[str(second_parallel_angel)] = second_parallel_tree

        aesthetic_score_list = []
        diff_list = []
        # T_path = []
        
        for index in tqdm(range(2, len(parallel_angel_list) - 1)):
            parallel_node = {}
            parallel_angel = parallel_angel_list[index]
            for vertical_angel in vertical_angel_list:
                vertical_node = {}
                vertical_node['parellel_angel'] = parallel_angel
                vertical_node['vertical_angel'] = vertical_angel
                T_matrix = np.array(T_origon)
                R_matrix = np.array(R_initial)
                vertical_angle_rad = np.radians(vertical_angel)
                parallel_angle_rad = np.radians(parallel_angel)
                T_matrix = T_matrix + 3 * np.array([
                    np.cos(np.radians(vertical_angel)) * np.sin(np.radians(parallel_angel)), 
                    np.sin(np.radians(vertical_angel)) * np.sin(np.radians(parallel_angel)), 
                    np.cos(np.radians(parallel_angel))
                ])
                
                view = ViewpointCamera(R_matrix, T_matrix, image_width = cfg.image_width, image_height = cfg.image_height)
                view.prepare_camera()
                T_world = np.array(view.camera_center.cpu())
                # T_path.append(T_world)
                R_world = np.array(view.world_view_transform.inverse()[:3, :3].cpu())

                if 0 <= parallel_angel <= 90 or 270 <= parallel_angel <= 360:
                    R_world = np.array(rot_psi(np.sin(vertical_angle_rad) * parallel_angle_rad)) @ np.array(rot_theta(-np.cos(vertical_angle_rad) * parallel_angle_rad)) @ R_world
                else:
                    R_world = np.array(rot_psi(np.sin(vertical_angle_rad) * (np.radians(180) - parallel_angle_rad))) @ np.array(rot_theta(-np.cos(vertical_angle_rad) * parallel_angle_rad)) @ R_world

                vertical_node['T_world'] = T_world
                vertical_node['R_world'] = R_world
                
                view = ViewpointCamera(R_world, T_world, image_width = cfg.image_width, image_height = cfg.image_height)
                view.prepare_camera_from_world()
                image = render(view, gaussians, pipeline, background)["render"]
                vertical_node['score'] = get_score(image.unsqueeze(0), samp_model, cfg).cpu().item()

                best_energe, best_aesthetic_score_, best_first_diff_ = get_energy(vertical_node, parallel_tree[str(parallel_angel_list[(index - 1)])][str(vertical_angel)], cfg.aesthetic_score_weight, cfg.first_diff_weight)
                best_path = parallel_tree[str(parallel_angel_list[(index - 1)])][str(vertical_angel)]['best_path'][:] 

                if get_energy(vertical_node, parallel_tree[str(parallel_angel_list[(index - 1)])][str(((vertical_angel - vertical_angel_unit) + 360) % 360)], cfg.aesthetic_score_weight, cfg.first_diff_weight)[0] > best_energe:
                    best_energe, best_aesthetic_score_, best_first_diff_ = get_energy(vertical_node, parallel_tree[str(parallel_angel_list[(index - 1)])][str(((vertical_angel - vertical_angel_unit) + 360) % 360)], cfg.aesthetic_score_weight, cfg.first_diff_weight)
                    # best_energe = vertical_node['score'] + parallel_tree[str(parallel_angel_list[(index - 1)])][str(((vertical_angel - vertical_angel_unit) + 360) % 360)]['energe']
                    best_path = parallel_tree[str(parallel_angel_list[(index - 1)])][str(((vertical_angel - vertical_angel_unit) + 360) % 360)]['best_path'][:] 

                if get_energy(vertical_node, parallel_tree[str(parallel_angel_list[(index - 1)])][str(((vertical_angel + vertical_angel_unit) + 360) % 360)], cfg.aesthetic_score_weight, cfg.first_diff_weight)[0] > best_energe:
                    best_energe, best_aesthetic_score_, best_first_diff_ = get_energy(vertical_node, parallel_tree[str(parallel_angel_list[(index - 1)])][str(((vertical_angel + vertical_angel_unit) + 360) % 360)], cfg.aesthetic_score_weight, cfg.first_diff_weight)
                    # best_energe = vertical_node['score'] + parallel_tree[str(parallel_angel_list[(index - 1)])][str(((vertical_angel + vertical_angel_unit) + 360) % 360)]['energe']
                    best_path = parallel_tree[str(parallel_angel_list[(index - 1)])][str(((vertical_angel + vertical_angel_unit) + 360) % 360)]['best_path'][:] 
                
                best_path.append(str(parallel_angel) + '_' + str(vertical_angel))
                vertical_node['best_path'] = best_path
                vertical_node['energe'] = best_energe
                parallel_node[str(vertical_angel)] = vertical_node
            
            parallel_tree[str(parallel_angel)] = parallel_node

        final_parallel_node = {}
        final_parallel_node['parellel_angel'] = 180
        final_parallel_node['vertical_angel'] = 0
        final_parallel_angel = 180
        vertical_angle_rad = np.radians(vertical_angel)
        parallel_angle_rad = np.radians(final_parallel_angel)
        T_matrix = np.array(T_origon)
        R_matrix = np.array(R_initial)
        T_matrix = T_matrix + 3 * np.array([
            np.cos(np.radians(vertical_angel)) * np.sin(np.radians(final_parallel_angel)), 
            np.sin(np.radians(vertical_angel)) * np.sin(np.radians(final_parallel_angel)), 
            np.cos(np.radians(final_parallel_angel))
        ])
        
        view = ViewpointCamera(R_matrix, T_matrix, image_width = cfg.image_width, image_height = cfg.image_height)
        view.prepare_camera()
        T_world = np.array(view.camera_center.cpu())
        R_world = np.array(view.world_view_transform.inverse()[:3, :3].cpu())
       # R_world = np.array(rot_psi(np.sin(vertical_angle_rad) * parallel_angle_rad)) @ np.array(rot_theta(-np.cos(vertical_angle_rad) * parallel_angle_rad)) @ R_world
        R_world = np.array(rot_psi(np.sin(vertical_angle_rad) * (np.radians(180) - parallel_angle_rad))) @ np.array(rot_theta(-np.cos(vertical_angle_rad) * parallel_angle_rad)) @ R_world
        final_parallel_node['T_world'] = T_world
        final_parallel_node['R_world'] = R_world

        view = ViewpointCamera(R_world, T_world, image_width = cfg.image_width, image_height = cfg.image_height)
        view.prepare_camera_from_world()
        image = render(view, gaussians, pipeline, background)["render"]
        final_parallel_node['score'] = get_score(image.unsqueeze(0), samp_model, cfg).cpu().item()

        best_energe = 0
        best_path = []
        for vertical_angel in vertical_angel_list:
            if get_energy(final_parallel_node, parallel_tree[str(final_parallel_angel - parallel_angel_unit)][str(vertical_angel)], cfg.aesthetic_score_weight, cfg.first_diff_weight)[0]:
                best_path = parallel_tree[str(final_parallel_angel - parallel_angel_unit)][str(vertical_angel)]['best_path']
                best_energe, best_aesthetic_score_, best_first_diff_ = get_energy(final_parallel_node, parallel_tree[str(final_parallel_angel - parallel_angel_unit)][str(vertical_angel)], cfg.aesthetic_score_weight, cfg.first_diff_weight)
            # if final_parallel_node['score'] + parallel_tree[str(final_parallel_angel - parallel_angel_unit)][str(vertical_angel)]['energe']:
            #     best_path = parallel_tree[str(final_parallel_angel - parallel_angel_unit)][str(vertical_angel)]['best_path']
            #     best_energe = parallel_tree[str(final_parallel_angel - parallel_angel_unit)][str(vertical_angel)]['energe']
        best_path.append('180_0')
        parallel_tree['180']['0'] = final_parallel_node

        print(best_path)

        T_path = []
        R_path = []
        aesthetic_score_list = []
        total_aesthetic_score = 0
        avg_aesthetic_score = 0
        for index, path in enumerate(best_path):
            parallel_vertical = path.split('_')
            T_path.append(parallel_tree[parallel_vertical[0]][parallel_vertical[1]]['T_world'])
            R_path.append(parallel_tree[parallel_vertical[0]][parallel_vertical[1]]['R_world'])
            T_world = parallel_tree[parallel_vertical[0]][parallel_vertical[1]]['T_world']
            R_world = parallel_tree[parallel_vertical[0]][parallel_vertical[1]]['R_world']
            aesthetic_score_list.append(parallel_tree[parallel_vertical[0]][parallel_vertical[1]]['score'])
            total_aesthetic_score = total_aesthetic_score + parallel_tree[parallel_vertical[0]][parallel_vertical[1]]['score']
            avg_aesthetic_score = total_aesthetic_score/(index + 1)
            view = ViewpointCamera(R_world, T_world, image_width = cfg.image_width, image_height = cfg.image_height)
            view.prepare_camera_from_world()
            image = render(view, gaussians, pipeline, background)["render"]
            torchvision.utils.save_image(image, '/disk2/twhuang/test_image/flower/360/' + str(index) + '.png')

        data = {'aesthetic_score': aesthetic_score_list}
        show_curve(data, file_name = 'aesthetic_score_1_025_avg=' + str(avg_aesthetic_score) + '.png')
    
        # make_video()

        T_path = np.array(T_path)
        fig = plt.figure(figsize = (24, 24))
        ax = fig.add_subplot(111, projection = '3d')
        ax.scatter(T_path[:, 0], T_path[:, 1], T_path[:, 2], label = 'Smoothed Translation')
        # ax.scatter(T_list[:, 0], T_list[:, 1], T_list[:, 2], label = 'Smoothed Translation')
        indices = []
        xyz_points = np.array(gaussians.get_xyz.cpu())
        # print(xyz_points)
        for i in tqdm(range(len(xyz_points))):
            if i % 10 != 0:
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
        colors = SH2RGB(gaussians._features_dc)

        # mean_centered = xyz_points - np.mean(xyz_points, axis=0)

        # pca = PCA(n_components=3)
        # pca.fit(mean_centered)

        # principal_axes = pca.components_
        # print(principal_axes)
        
        colors = np.array(torch.clamp(colors * 255, 0, 255).int().cpu())
        colors = colors[indices]
        ax.scatter(xyz_points[:, 0], xyz_points[:, 1], xyz_points[:, 2], c = colors / 255.0, marker='o', s = 1)
        ax.set_xlim([-5, 5])
        ax.set_ylim([-5, 5])
        ax.set_zlim([-5, 5])

        ax.set_box_aspect([1, 1, 1])
        ani = FuncAnimation(fig, lambda i: ax.view_init(elev = 30, azim = i), frames = np.arange(0, 360, 1), interval = 10)
        plt.savefig(os.path.join('./', 'test.png'))
        ani.save(os.path.join('./', 'test.gif'), writer='imagemagick', fps=30)


        t = np.arange(len(T_path))
        tck, u = splprep([T_path[:,0], T_path[:,1], T_path[:,2]], u=t, s=1, k=3)
        u_new = np.linspace(0, len(T_path) - 1, 300)
        T_smooth = splev(u_new, tck)

        quaternions = R.from_matrix(R_path).as_quat()
        tck, u = splprep([quaternions[:,0], quaternions[:,1], quaternions[:,2], quaternions[:,3]], u=t, s=0.1, k=3)
        quaternions_smooth = splev(u_new, tck)
        R_smooth = np.array(quaternions_smooth).T
        T_smooth = np.array(T_smooth).T

        for index, path in enumerate(T_smooth):
            T_matrix = T_smooth[index]
            R_matrix = torch.tensor(R.from_quat(R_smooth[index]).as_matrix(), dtype=torch.float32)
            view = ViewpointCamera(R_matrix, T_matrix, image_width = cfg.image_width, image_height = cfg.image_height)
            view.prepare_camera_from_world()
            image = render(view, gaussians, pipeline, background)["render"]
            torchvision.utils.save_image(image, '/disk2/twhuang/test_image/flower/trajectory/' + str(index) + '.png')

        make_video()