"""
Модуль для реализации RAG (Retrieval-Augmented Generation).

RAG объединяет поиск релевантной информации (Retrieval) с генерацией ответа (Generation)
для создания более точных и информативных ответов на вопросы пользователя.
"""

from typing import List, Tuple, Optional
from openai import OpenAI
import os


class RAGAssistant:
    """
    Класс RAG-ассистента, который использует векторный поиск и LLM для ответов.
    
    Процесс работы:
    1. Получает запрос пользователя
    2. Ищет релевантные документы в векторной базе
    3. Формирует контекст из найденных документов
    4. Отправляет запрос + контекст в LLM
    5. Возвращает сгенерированный ответ
    """
    
    def __init__(
        self, 
        embedding_store,
        api_key: Optional[str] = None,
        folder_id: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None
    ):
        """
        Инициализация RAG-ассистента.
        
        Args:
            embedding_store: Экземпляр EmbeddingStore для поиска документов
            api_key: API ключ Yandex Cloud (если None, берется из переменной окружения)
            folder_id: ID каталога Yandex Cloud (если None, берется из переменной окружения)
            model: Название модели Yandex GPT для генерации ответов
            temperature: Параметр "креативности" модели (0.0 - детерминированный, 1.0 - креативный)
        """
        self.embedding_store = embedding_store
        
        # Получаем параметры из переменных окружения или аргументов
        self.model = model or os.getenv("MODEL_NAME", "yandexgpt-lite/latest")
        self.temperature = temperature if temperature is not None else float(os.getenv("TEMPERATURE", "0.7"))
        
        # Получаем API ключ и folder_id
        yandex_api_key = api_key or os.getenv("YANDEX_API_KEY")
        yandex_folder_id = folder_id or os.getenv("YANDEX_FOLDER_ID")
        
        if not yandex_api_key:
            raise ValueError("Не найден YANDEX_API_KEY в переменных окружения!")
        if not yandex_folder_id:
            raise ValueError("Не найден YANDEX_FOLDER_ID в переменных окружения!")
        
        # Инициализируем клиент OpenAI для работы с Yandex GPT
        # Yandex GPT совместим с OpenAI API, но требует специальный base_url и project
        self.client = OpenAI(
            api_key=yandex_api_key,
            base_url="https://llm.api.cloud.yandex.net/v1",
            project=yandex_folder_id
        )
        
        print(f"✓ RAG-ассистент инициализирован (модель: {model}, Yandex GPT)")
    
    def _format_context(self, search_results: List[Tuple[str, str, float]]) -> str:
        """
        Форматирует результаты поиска в контекст для LLM.
        
        Args:
            search_results: Список результатов поиска (текст, источник, расстояние)
            
        Returns:
            Отформатированный текст контекста
        """
        if not search_results:
            return "Релевантных документов не найдено."
        
        context_parts = []
        
        for i, (chunk_text, source, distance) in enumerate(search_results, 1):
            context_parts.append(
                f"[Документ {i} - {source}]\n{chunk_text}\n"
            )
        
        return "\n".join(context_parts)
    
    def _create_prompt(self, query: str, context: str) -> str:
        """
        Создает промпт для LLM, включающий контекст и запрос пользователя.
        
        Args:
            query: Запрос пользователя
            context: Контекст из найденных документов
            
        Returns:
            Сформированный промпт
        """
        prompt = f"""Ты - полезный AI-ассистент. Используй следующую информацию из базы знаний, чтобы ответить на вопрос пользователя.

ВАЖНО: 
- Отвечай на основе предоставленного контекста
- Если в контексте нет информации для ответа, честно скажи об этом
- Отвечай на русском языке
- Будь конкретным и информативным

=== КОНТЕКСТ ИЗ БАЗЫ ЗНАНИЙ ===
{context}

=== ВОПРОС ПОЛЬЗОВАТЕЛЯ ===
{query}

=== ОТВЕТ ===
"""
        return prompt
    
    def generate_response(
        self, 
        query: str, 
        top_k: Optional[int] = None,
        verbose: bool = True,
        source_filter: Optional[str] = None
    ) -> Tuple[str, List[Tuple[str, str, float]]]:
        """
        Генерирует ответ на запрос пользователя используя RAG.
        
        Это основной метод, который:
        1. Ищет релевантные документы
        2. Формирует контекст
        3. Отправляет запрос в LLM
        4. Возвращает ответ
        
        Args:
            query: Запрос пользователя
            top_k: Количество документов для поиска
            verbose: Выводить ли детальную информацию о процессе
            
        Returns:
            Кортеж (ответ_llm, список_найденных_документов)
        """
        # Получаем TOP_K из переменных окружения, если не указан
        if top_k is None:
            top_k = int(os.getenv("TOP_K", "3"))
        
        # Шаг 1: Поиск релевантных документов в векторной базе
        if verbose:
            filter_info = f", фильтр: {source_filter}" if source_filter else ""
            print(f"\n🔍 Поиск релевантных документов (top_k={top_k}{filter_info})...")
        
        search_results = self.embedding_store.search(query, top_k=top_k, source_filter=source_filter)
        
        if verbose and search_results:
            print(f"\n📚 Найдено {len(search_results)} релевантных фрагментов:")
            for i, (chunk, source, distance) in enumerate(search_results, 1):
                print(f"  {i}. [{source}] (similarity: {1 - distance:.3f})")
                print(f"     {chunk[:100]}...")
        
        # Шаг 2: Форматируем контекст из найденных документов
        context = self._format_context(search_results)
        
        # Шаг 3: Создаем промпт с контекстом и запросом
        prompt = self._create_prompt(query, context)
        
        # Шаг 4: Отправляем запрос в LLM
        if verbose:
            print(f"\n🤖 Генерация ответа с помощью {self.model}...")
        
        try:
            # Формируем model URI для Yandex GPT
            yandex_folder_id = os.getenv("YANDEX_FOLDER_ID")
            model_uri = f"gpt://{yandex_folder_id}/{self.model}"
            
            response = self.client.chat.completions.create(
                model=model_uri,
                messages=[
                    {
                        "role": "system",
                        "content": "Ты - полезный AI-ассистент, который отвечает на вопросы на основе предоставленного контекста."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=self.temperature,
                max_tokens=500
            )
            
            # Извлекаем текст ответа
            answer = response.choices[0].message.content.strip()
            
            return answer, search_results
            
        except Exception as e:
            error_message = f"Ошибка при генерации ответа: {str(e)}"
            print(f"❌ {error_message}")
            return error_message, search_results
    
    def simple_response(self, query: str) -> str:
        """
        Упрощенная версия generate_response, возвращающая только текст ответа.
        
        Args:
            query: Запрос пользователя
            
        Returns:
            Ответ LLM
        """
        answer, _ = self.generate_response(query, verbose=False)
        return answer

