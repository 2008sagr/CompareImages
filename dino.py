import torch
import torchvision.transforms as T
from PIL import Image
import numpy as np
import warnings
warnings.filterwarnings('ignore')

class DINOv2Comparator:
    def __init__(self, model_name='dinov2_vitb14'):
        """
        Инициализация модели DINOv2
        
        Доступные модели:
        - 'dinov2_vitb14' (базовый, 768D) - лучший баланс
        - 'dinov2_vitl14' (большой, 1024D) - точнее, но медленнее
        - 'dinov2_vitg14' (гигантский, 1536D) - максимальная точность
        """
        print(f"Загрузка модели {model_name}...")
        self.model = torch.hub.load('facebookresearch/dinov2', model_name)
        self.model.eval()
        
        # Трансформации для DINOv2
        self.transform = T.Compose([
            T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        print(f"Модель загружена на {self.device}")
    
    def get_embedding(self, image_path):
        # Получение векторного представления изображения
        try:
            # Загрузка и преобразование изображения
            img = Image.open(image_path).convert('RGB')
            img_tensor = self.transform(img).unsqueeze(0).to(self.device)
            
            # Получение эмбеддинга
            with torch.no_grad():
                embedding = self.model(img_tensor)
            
            # Нормализация вектора (важно для косинусного сходства)
            embedding = embedding.squeeze().cpu().numpy()
            embedding = embedding / np.linalg.norm(embedding)
            return embedding
            
        except Exception as e:
            print(f"Ошибка при обработке {image_path}: {e}")
            return None
    
    def cosine_similarity(self, vec1, vec2):
        #Вычисление косинусного сходства
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
    
    def compare_images(self, image_paths, threshold=0.75):
       
        print(f"\n{'='*50}")
        print(f"Сравнение {len(image_paths)} изображений")
        print(f"Порог схожести: {threshold}")
        print('='*50)
        
        # Получаем эмбеддинги для всех изображений
        embeddings = []
        valid_paths = []
        
        for path in image_paths:
            emb = self.get_embedding(path)
            if emb is not None:
                embeddings.append(emb)
                valid_paths.append(path)
            else:
                print(f"Пропущено: {path}")
        
        if len(embeddings) < 2:
            print("Недостаточно изображений для сравнения")
            return None
        
        # Вычисляем попарные схожести
        similarities = {}
        all_similarities = []
        
        for i in range(len(embeddings)):
            for j in range(i+1, len(embeddings)):
                sim = self.cosine_similarity(embeddings[i], embeddings[j])
                similarities[f"{i+1}-{j+1}"] = sim
                all_similarities.append(sim)
                
                # Получаем имена файлов для читаемого вывода
                name_i = valid_paths[i].split('/')[-1]
                name_j = valid_paths[j].split('/')[-1]
                print(f"{name_i} ↔ {name_j}: {sim:.4f}")
        
        # Анализируем результаты
        mean_similarity = np.mean(all_similarities)
        min_similarity = np.min(all_similarities)
        
        print(f"Средняя схожесть: {mean_similarity:.4f}")
        print(f"Минимальная схожесть: {min_similarity:.4f}")
        
        # Принимаем решение
        is_same_object = min_similarity > threshold
        
        print(f"\n{'='*50}")
        if is_same_object:
            print(f"Это ОДИН И ТОТ ЖЕ объект")
        else:
            print(f"Это РАЗНЫЕ объекты")
        print('='*50)
        
        return {
            'is_same': is_same_object,
            'mean_similarity': mean_similarity,
            'min_similarity': min_similarity,
            'all_similarities': similarities,
            'embeddings': embeddings
        }

# Использование
if __name__ == "__main__":

    comparator = DINOv2Comparator(model_name='dinov2_vitb14')
    
    # Пути к изображениям
    image_paths = [
        'img3/image2.jpg',
        'img3/image3.jpg', 
        'img3/image1.jpg'
    ]
    
    # Сравнение изображений
    result = comparator.compare_images(image_paths, threshold=0.75)