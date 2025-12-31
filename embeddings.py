"""
Модуль для работы с эмбеддингами и векторным хранилищем FAISS.

Здесь мы создаем векторные представления текстов используя Yandex Cloud API
и сохраняем их в FAISS для быстрого семантического поиска.
"""

import faiss
import numpy as np
import pickle
from typing import List, Tuple, Optional
from pathlib import Path
import os
import requests


class EmbeddingStore:
    """
    Класс для работы с векторным хранилищем FAISS.
    
    Использует Yandex Cloud API для создания эмбеддингов
    и FAISS для их хранения и поиска.
    """
    
    def __init__(
        self, 
        collection_name: Optional[str] = None,
        persist_directory: Optional[str] = None,
        embedding_model: Optional[str] = None,
        api_key: Optional[str] = None,
        folder_id: Optional[str] = None
    ):
        """
        Инициализация хранилища эмбеддингов.
        
        Args:
            collection_name: Имя коллекции (используется в имени файлов)
            persist_directory: Директория для сохранения данных FAISS
            embedding_model: Название модели Yandex для эмбеддингов (по умолчанию text-search-doc)
            api_key: API ключ Yandex Cloud (если None, берется из переменной окружения)
            folder_id: ID каталога Yandex Cloud (если None, берется из переменной окружения)
        """
        # Получаем параметры из переменных окружения или аргументов
        self.collection_name = collection_name or os.getenv("COLLECTION_NAME", "documents")
        self.persist_directory = Path(persist_directory or os.getenv("FAISS_PERSIST_DIR", "./faiss_storage"))
        self.embedding_model = embedding_model or os.getenv("YANDEX_EMBEDDING_MODEL", "text-search-doc")
        
        print(f"Инициализация FAISS хранилища в директории: {self.persist_directory}")
        
        # Инициализируем параметры для Yandex Cloud API
        self.api_key = api_key or os.getenv("YANDEX_API_KEY")
        self.folder_id = folder_id or os.getenv("YANDEX_FOLDER_ID")
        self.persist_directory.mkdir(exist_ok=True)
        
        if not self.api_key:
            raise ValueError("Не найден YANDEX_API_KEY в переменных окружения!")
        if not self.folder_id:
            raise ValueError("Не найден YANDEX_FOLDER_ID в переменных окружения!")
        
        # URL для API Yandex Cloud эмбеддингов
        self.api_url = "https://llm.api.cloud.yandex.net/foundationModels/v1/textEmbedding"
        
        # Пути к файлам FAISS
        self.index_path = self.persist_directory / f"{collection_name}.index"
        self.metadata_path = self.persist_directory / f"{collection_name}_metadata.pkl"
        
        print(f"Модель эмбеддингов: {embedding_model} (Yandex Cloud API)")
        
        # Загружаем существующий индекс или создаем новый
        if self.index_path.exists() and self.metadata_path.exists():
            print(f"Загрузка существующего FAISS индекса из {self.index_path}...")
            self.index = faiss.read_index(str(self.index_path))
            with open(self.metadata_path, 'rb') as f:
                metadata_dict = pickle.load(f)
            self.documents = metadata_dict.get('documents', [])
            self.metadatas = metadata_dict.get('metadatas', [])
            print(f"✓ FAISS индекс загружен. Документов в коллекции: {len(self.documents)}")
        else:
            print("Создание нового FAISS индекса...")
            # Создадим индекс позже, когда узнаем размерность эмбеддингов
            self.index = None
            self.documents = []
            self.metadatas = []
            print(f"✓ Новый FAISS индекс готов к использованию")
    
    def _create_chunks(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """
        Разбивает текст на чанки (фрагменты) с перекрытием.
        
        Перекрытие важно, чтобы не потерять контекст на границах чанков.
        
        Args:
            text: Исходный текст
            chunk_size: Размер чанка в символах
            overlap: Размер перекрытия между чанками
            
        Returns:
            Список чанков текста
        """
        chunks = []
        start = 0
        
        while start < len(text):
            # Вычисляем конец текущего чанка
            end = start + chunk_size
            
            # Добавляем чанк в список
            chunk = text[start:end].strip()
            if chunk:  # Пропускаем пустые чанки
                chunks.append(chunk)
            
            # Сдвигаемся вперед с учетом перекрытия
            start = end - overlap
        
        return chunks
    
    def _create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Создает эмбеддинги для списка текстов используя Yandex Cloud API.
        
        Args:
            texts: Список текстов для создания эмбеддингов
            
        Returns:
            Список векторов эмбеддингов
        """
        try:
            embeddings = []
            
            # Yandex Cloud API обрабатывает тексты по одному
            # Формируем modelUri для модели эмбеддингов
            model_uri = f"emb://{self.folder_id}/{self.embedding_model}"
            
            headers = {
                "Authorization": f"Api-Key {self.api_key}",
                "Content-Type": "application/json"
            }
            
            # Обрабатываем каждый текст отдельно
            for text in texts:
                payload = {
                    "modelUri": model_uri,
                    "text": text
                }
                
                response = requests.post(
                    self.api_url,
                    headers=headers,
                    json=payload,
                    timeout=30
                )
                
                if response.status_code != 200:
                    error_msg = f"Ошибка API Yandex Cloud: {response.status_code} - {response.text}"
                    print(f"❌ {error_msg}")
                    raise Exception(error_msg)
                
                result = response.json()
                # Извлекаем вектор эмбеддинга из ответа
                embedding = result.get("embedding", [])
                if not embedding:
                    raise Exception(f"Пустой эмбеддинг в ответе API: {result}")
                
                embeddings.append(embedding)
            
            return embeddings
            
        except Exception as e:
            print(f"❌ Ошибка при создании эмбеддингов: {str(e)}")
            raise
    
    def add_documents(self, documents: List[Tuple[str, str]]) -> None:
        """
        Добавляет документы в векторное хранилище.
        
        Каждый документ разбивается на чанки, для каждого чанка создается
        эмбеддинг через Yandex Cloud API, и все сохраняется в FAISS.
        
        Args:
            documents: Список кортежей (название_документа, текст_документа)
        """
        all_chunks = []
        all_metadatas = []
        
        chunk_id = len(self.documents)  # Начинаем нумерацию с текущего количества
        
        print(f"\nДобавление {len(documents)} документов в FAISS...")
        
        for doc_name, doc_text in documents:
            # Разбиваем документ на чанки
            chunks = self._create_chunks(doc_text)
            
            print(f"  • {doc_name}: {len(chunks)} чанков")
            
            for chunk in chunks:
                all_chunks.append(chunk)
                all_metadatas.append({
                    "source": doc_name,
                    "chunk_id": chunk_id,
                    "chunk_length": len(chunk)
                })
                chunk_id += 1
        
        # Создаем эмбеддинги через Yandex Cloud API
        print(f"\nСоздание эмбеддингов для {len(all_chunks)} чанков через Yandex Cloud API...")
        print(f"(Модель: {self.embedding_model})")
        
        # Yandex Cloud API обрабатывает тексты по одному
        # Для безопасности обрабатываем батчами
        batch_size = 10  # Обрабатываем по 10 текстов за раз
        all_embeddings = []
        
        for i in range(0, len(all_chunks), batch_size):
            batch = all_chunks[i:i + batch_size]
            print(f"  Обработка чанков {i+1}-{min(i+batch_size, len(all_chunks))} из {len(all_chunks)}...")
            
            batch_embeddings = self._create_embeddings(batch)
            all_embeddings.extend(batch_embeddings)
        
        # Преобразуем эмбеддинги в numpy массив
        if not all_embeddings:
            print("⚠ Нет эмбеддингов для сохранения")
            return
        
        embeddings_array = np.array(all_embeddings).astype('float32')
        dimension = embeddings_array.shape[1]
        
        # Создаем или обновляем FAISS индекс
        if self.index is None:
            print(f"\nСоздание нового FAISS индекса (размерность: {dimension})...")
            self.index = faiss.IndexFlatL2(dimension)
            # Добавляем существующие эмбеддинги, если они есть
            if len(self.documents) > 0:
                # Нужно пересоздать индекс со всеми эмбеддингами
                # Для простоты, если индекс пуст, создаем новый
                pass
        
        # Добавляем новые эмбеддинги в индекс
        print("Добавление эмбеддингов в FAISS индекс...")
        self.index.add(embeddings_array)
        
        # Обновляем документы и метаданные
        self.documents.extend(all_chunks)
        self.metadatas.extend(all_metadatas)
        
        # Сохраняем индекс и метаданные
        print("Сохранение FAISS индекса и метаданных...")
        faiss.write_index(self.index, str(self.index_path))
        
        metadata_dict = {
            'documents': self.documents,
            'metadatas': self.metadatas
        }
        with open(self.metadata_path, 'wb') as f:
            pickle.dump(metadata_dict, f)
        
        print(f"✓ Добавлено {len(all_chunks)} чанков. Всего в базе: {len(self.documents)}")
    
    def search(
        self, 
        query: str, 
        top_k: int = 3,
        source_filter: Optional[str] = None
    ) -> List[Tuple[str, str, float]]:
        """
        Выполняет семантический поиск по векторному хранилищу.
        
        Находит top_k наиболее релевантных чанков для запроса.
        
        Args:
            query: Поисковый запрос пользователя
            top_k: Количество результатов для возврата
            source_filter: Фильтр по источнику (если указан, возвращаются только чанки из этого источника)
            
        Returns:
            Список кортежей (текст_чанка, источник, расстояние)
            Расстояние: чем меньше, тем более релевантен результат
        """
        # Проверяем, есть ли документы
        if not self.index or len(self.documents) == 0:
            print("⚠ Предупреждение: индекс пуст, нет документов для поиска")
            return []
        
        # Создаем эмбеддинг для запроса через Yandex Cloud API
        query_embeddings = self._create_embeddings([query])
        query_embedding = query_embeddings[0]
        query_vector = np.array([query_embedding]).astype('float32')
        
        # Выполняем поиск в FAISS (берем больше результатов, если нужна фильтрация)
        search_k = top_k * 3 if source_filter else top_k  # Берем больше, если фильтруем
        k = min(search_k, len(self.documents))
        distances, indices = self.index.search(query_vector, k)
        
        # Форматируем результаты с учетом фильтра
        formatted_results = []
        
        for i, idx in enumerate(indices[0]):
            if idx < len(self.documents):  # Проверяем валидность индекса
                chunk_text = self.documents[idx]
                source = self.metadatas[idx]['source']
                distance = float(distances[0][i])
                
                # Применяем фильтр по источнику, если указан
                if source_filter and source_filter.lower() not in source.lower():
                    continue
                
                formatted_results.append((chunk_text, source, distance))
                
                # Останавливаемся, когда набрали нужное количество
                if len(formatted_results) >= top_k:
                    break
        
        return formatted_results
    
    def clear_collection(self) -> None:
        """
        Очищает коллекцию (удаляет все документы).
        """
        # Удаляем файлы индекса и метаданных
        if self.index_path.exists():
            self.index_path.unlink()
        if self.metadata_path.exists():
            self.metadata_path.unlink()
        
        # Сбрасываем состояние
        self.index = None
        self.documents = []
        self.metadatas = []
        
        print("✓ Коллекция очищена")
    
    def count(self) -> int:
        """
        Возвращает количество документов в коллекции.
        """
        return len(self.documents)


def get_sample_documents() -> List[Tuple[str, str]]:
    """
    Возвращает примеры документов для демонстрации RAG.
    
    В реальном проекте документы загружались бы из файлов или базы данных.
    
    Returns:
        Список кортежей (название, текст)
    """
    documents = [
        (
            "Python Основы",
            """
            Python - это высокоуровневый язык программирования общего назначения. 
            Он был создан Гвидо ван Россумом и впервые выпущен в 1991 году.
            
            Python известен своей простотой и читаемостью кода. Философия языка 
            подчеркивает важность читаемости кода и позволяет программистам 
            выражать концепции в меньшем количестве строк кода, чем это было бы 
            возможно в других языках.
            
            Основные возможности Python включают:
            - Динамическую типизацию
            - Автоматическое управление памятью
            - Обширную стандартную библиотеку
            - Поддержку множественных парадигм программирования
            
            Python широко используется в веб-разработке, анализе данных, 
            машинном обучении, автоматизации и научных вычислениях.
            """
        ),
        (
            "Машинное обучение и AI",
            """
            Машинное обучение (Machine Learning) - это подраздел искусственного 
            интеллекта, который изучает алгоритмы и статистические модели, 
            позволяющие компьютерам выполнять задачи без явного программирования.
            
            Основные типы машинного обучения:
            
            1. Обучение с учителем (Supervised Learning)
            В этом подходе модель обучается на размеченных данных, где каждый 
            пример имеет известный правильный ответ. Примеры: классификация 
            изображений, предсказание цен на недвижимость.
            
            2. Обучение без учителя (Unsupervised Learning)
            Модель ищет закономерности в неразмеченных данных. Примеры: 
            кластеризация клиентов, обнаружение аномалий.
            
            3. Обучение с подкреплением (Reinforcement Learning)
            Агент обучается принимать решения, взаимодействуя со средой и 
            получая награды или штрафы.
            
            RAG (Retrieval-Augmented Generation) - это техника, которая улучшает 
            качество ответов языковых моделей, дополняя их внешними знаниями из 
            базы данных. Это позволяет модели давать более точные и актуальные 
            ответы, основанные на конкретных документах.
            """
        ),
        (
            "Векторные базы данных",
            """
            Векторные базы данных - это специализированные системы хранения данных, 
            оптимизированные для хранения и поиска векторных эмбеддингов.
            
            Что такое эмбеддинги?
            Эмбеддинги - это векторные представления данных (текста, изображений, 
            аудио) в многомерном пространстве. Семантически похожие объекты 
            располагаются близко друг к другу в этом пространстве.
            
            FAISS (Facebook AI Similarity Search) - это библиотека для эффективного 
            поиска похожих векторов, разработанная Facebook AI Research.
            
            Преимущества FAISS:
            - Высокая производительность поиска
            - Поддержка различных метрик расстояния (L2, косинусное расстояние)
            - Эффективная работа с большими объемами данных
            - Простота использования и интеграции
            - Оптимизация для CPU и GPU
            
            Векторные базы данных критически важны для RAG-систем, так как они 
            позволяют быстро находить релевантные документы на основе семантического 
            сходства запроса с содержимым базы данных.
            
            Yandex Cloud предоставляет мощные модели для создания эмбеддингов, такие как 
            text-search-doc и text-search-query. Эти модели создают 
            высококачественные векторные представления текста, которые отлично 
            работают для семантического поиска в различных языках, включая русский.
            """
        )
    ]
    
    return documents
