import torch
import sys, os
import torchvision.transforms as transforms
import torch.utils.data as data
from PIL import Image
import numpy as np
import json
import random
from tqdm import tqdm
import glob


CLASS_MAPPING = {
    # 示例 (来自 0006544.json):
    '未戴安全帽': 0,
    '未戴安全带': 1,
    '登高无人扶梯': 2,
    '机房设备上放置杂物': 3,
    '金属工具未做好绝缘保护': 4,
    '有限空间作业无人监护': 5,
    '未设置安全警示标志及围栏': 6,
    '非施工人员靠近基站': 7,
    '抽烟': 8,
    '正确佩戴安全帽': 9,
    '正确佩戴安全带': 10,
    '登高作业有人员扶梯': 11,
    '机房设备上无杂物': 12,
    '金属工具已绝缘保护': 13,
    '有限空间作业有专人监护': 14,
    '已设置安全警示标志与围栏': 15,
    '无无关人员靠近基站': 16,
    '无抽烟行为': 17
}

TOTAL_CLASSES = 18 # 示例中用了3个类


class CustomJsonDataset(data.Dataset):
    """
    用于 "一个图像, 一个JSON" 格式的自定义数据集类。
    """
    def __init__(self, image_dir, anno_path, input_transform=None, 
                    labels_path=None,
                    used_category=-1): # used_category 在此新版本中未使用

        # 注意：anno_path 现在被用作 "annotation_directory" (标注目录)
        self.image_dir = image_dir
        self.anno_dir = anno_path 
        self.input_transform = input_transform
        self.labels_path = labels_path
	
        self.labels = []
        self.image_files = [] # 用于存储图片文件名

        # 检查 TOTAL_CLASSES 是否被正确设置
        if TOTAL_CLASSES != len(CLASS_MAPPING):
            raise ValueError(f"TOTAL_CLASSES ({TOTAL_CLASSES}) 与 CLASS_MAPPING ({len(CLASS_MAPPING)}) 中的类别数不匹配!")

        if os.path.exists(self.labels_path):
            print(f"正在从缓存加载标签: {self.labels_path}")
            cached_data = np.load(self.labels_path, allow_pickle=True).item()
            self.labels = cached_data['labels']
            self.image_files = cached_data['image_files']
            
            # 检查缓存的标签维度是否与 TOTAL_CLASSES 匹配
            if self.labels.shape[1] != TOTAL_CLASSES:
                 print(f"警告：缓存的标签维度 ({self.labels.shape[1]}) 与 TOTAL_CLASSES ({TOTAL_CLASSES}) 不匹配。")
                 print("正在重新解析JSON文件...")
                 self.labels = []
                 self.image_files = []
                 self._parse_json_files() # 调用解析函数
            
        else:
            print(f"未找到缓存 {self.labels_path}，正在解析JSON文件...")
            self._parse_json_files() # 调用解析函数
        
        print(f"数据集加载完毕：共 {len(self.image_files)} 张图片。")

    def _parse_json_files(self):
        """ 内部函数，用于解析所有JSON文件 """
        # 查找所有图片（你可以修改为你需要的格式，如 .png）
        image_search_path = os.path.join(self.image_dir, '*.jpg')
        
        json_files_found = 0
        for img_path in tqdm(glob.glob(image_search_path)):
            img_filename = os.path.basename(img_path)
            json_filename = os.path.splitext(img_filename)[0] + '.json'
            json_path = os.path.join(self.anno_dir, json_filename)

            if not os.path.exists(json_path):
                # print(f"警告：找不到对应的JSON {json_path}")
                continue
            
            json_files_found += 1
            self.image_files.append(img_filename)
            
            # 解析单个JSON文件以获取标签
            categories_set = self.getCategoryList(json_path)
            label_vector = self.getLabelVector(categories_set)
            self.labels.append(label_vector)
        
        if json_files_found == 0:
             raise FileNotFoundError(f"在 {self.anno_dir} 中没有找到任何对应的 .json 文件。请检查路径。")

        # 保存到缓存
        self.save_datalabels(self.labels_path)


    def __getitem__(self, index):
        # 1. 加载图片
        img_filename = self.image_files[index]
        img_path = os.path.join(self.image_dir, img_filename)
        try:
            input_img = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"错误：无法加载图片 {img_path}: {e}")
            # 返回一个占位符图像和空标签
            input_img = Image.new('RGB', (224, 224), (0, 0, 0)) 
            return self.input_transform(input_img) if self.input_transform else input_img, np.zeros(TOTAL_CLASSES)
        
        # 2. 应用变换
        if self.input_transform:
            input_img = self.input_transform(input_img)
            
        # 3. 获取预加载的标签
        label_vector = self.labels[index]
        
        return input_img, label_vector


    def getCategoryList(self, json_path):
        """
        从单个JSON文件中解析所有唯一的标签字符串。
        """
        categories = set()
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 遍历JSON中的 'shapes' 列表
            for shape in data.get('shapes', []):
                label_name = shape.get('label')
                if label_name:
                    categories.add(label_name)
        except Exception as e:
            print(f"错误：解析JSON失败 {json_path}: {e}")
            
        return categories # 返回一个包含"未戴安全带", "正确佩戴安全帽"等的集合

    def getLabelVector(self, categories_set):
        """
        根据 CLASS_MAPPING 将标签集合转换为 0/1 向量。
        """
        label_vector = np.zeros(TOTAL_CLASSES)
        
        for category_name in categories_set:
            if category_name in CLASS_MAPPING:
                # 如果标签在我们的映射中，则将其索引位置设为1
                index = CLASS_MAPPING[category_name]
                label_vector[index] = 1.0
            # else:
                # 如果 category_name 不在 CLASS_MAPPING 中 (如 "人员")
                # 它将被自动忽略
                
        return label_vector

    def __len__(self):
        return len(self.image_files)

    def save_datalabels(self, outpath):
        """
            将标签和图像文件列表保存到磁盘，以便下次快速加载。
        """
        os.makedirs(os.path.dirname(outpath), exist_ok=True)
        cached_data = {
            'labels': np.array(self.labels),
            'image_files': self.image_files
        }
        np.save(outpath, cached_data)