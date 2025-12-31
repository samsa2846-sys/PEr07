"""
Главный файл для запуска RAG-ассистента.

Это точка входа в приложение. Здесь происходит:
1. Загрузка конфигурации
2. Инициализация всех компонентов (кеш, векторная база, RAG)
3. Добавление примеров документов (при первом запуске)
4. Интерактивный цикл общения с пользователем
"""

import os
import time
from dotenv import load_dotenv
from embeddings import EmbeddingStore, get_sample_documents
from rag import RAGAssistant
from cache import ResponseCache


def initialize_system():
    """
    Инициализирует все компоненты RAG-системы.
    
    Returns:
        Кортеж (embedding_store, rag_assistant, cache)
    """
    print("=" * 70)
    print("🚀 ИНИЦИАЛИЗАЦИЯ RAG-АССИСТЕНТА")
    print("=" * 70)
    
    # Загружаем переменные окружения из .env файла
    load_dotenv()
    
    # Проверяем наличие API ключа Yandex Cloud
    api_key = os.getenv("YANDEX_API_KEY")
    folder_id = os.getenv("YANDEX_FOLDER_ID")
    embedding_model = os.getenv("YANDEX_EMBEDDING_MODEL", "text-search-doc")
    
    if not api_key:
        print("⚠️  ВНИМАНИЕ: Не найден YANDEX_API_KEY в переменных окружения!")
        print("   Создайте файл .env и добавьте туда: YANDEX_API_KEY=your_key_here")
        print("   Или установите переменную окружения в системе.")
        print()
    
    if not folder_id:
        print("⚠️  ВНИМАНИЕ: Не найден YANDEX_FOLDER_ID в переменных окружения!")
        print("   Создайте файл .env и добавьте туда: YANDEX_FOLDER_ID=your_folder_id")
        print("   Или установите переменную окружения в системе.")
        print()
    
    # Получаем параметры из переменных окружения
    cache_file = os.getenv("CACHE_FILE", "cache.json")
    collection_name = os.getenv("COLLECTION_NAME", "rag_documents")
    persist_directory = os.getenv("FAISS_PERSIST_DIR", "./faiss_storage")
    model_name = os.getenv("MODEL_NAME", "yandexgpt-lite/latest")
    temperature = float(os.getenv("TEMPERATURE", "0.7"))
    
    # 1. Инициализируем кеш для хранения ответов
    print("\n[1/3] Инициализация кеша...")
    cache = ResponseCache(cache_file=cache_file)
    
    # 2. Инициализируем векторное хранилище FAISS
    print("\n[2/3] Инициализация векторного хранилища...")
    embedding_store = EmbeddingStore(
        collection_name=collection_name,
        persist_directory=persist_directory,
        embedding_model=embedding_model,  # Модель Yandex для эмбеддингов
        api_key=api_key,
        folder_id=folder_id
    )
    
    # Проверяем, нужно ли добавить примеры документов
    if embedding_store.count() == 0:
        print("\n📝 База данных пуста. Добавляем примеры документов...")
        sample_docs = get_sample_documents()
        embedding_store.add_documents(sample_docs)
    else:
        print(f"✓ В базе уже есть {embedding_store.count()} документов")
    
    # 3. Инициализируем RAG-ассистента
    print("\n[3/3] Инициализация RAG-ассистента...")
    rag_assistant = RAGAssistant(
        embedding_store=embedding_store,
        api_key=api_key,
        folder_id=folder_id,
        model=model_name,
        temperature=temperature
    )
    
    print("\n" + "=" * 70)
    print("✅ СИСТЕМА ГОТОВА К РАБОТЕ")
    print("=" * 70)
    
    return embedding_store, rag_assistant, cache


def answer_question(query: str, rag_assistant: RAGAssistant, cache: ResponseCache, measure_time: bool = False) -> tuple:
    """
    Отвечает на вопрос пользователя с использованием кеша и RAG.
    
    Логика работы:
    1. Проверяем кеш - если ответ есть, возвращаем его
    2. Если ответа нет, выполняем RAG (поиск + генерация)
    3. Сохраняем новый ответ в кеш
    4. Возвращаем ответ
    
    Args:
        query: Вопрос пользователя
        rag_assistant: Экземпляр RAG-ассистента
        cache: Экземпляр кеша
        measure_time: Если True, возвращает также время выполнения
        
    Returns:
        Если measure_time=False: Ответ на вопрос (str)
        Если measure_time=True: Кортеж (ответ, время_в_секундах)
    """
    start_time = time.time() if measure_time else None
    
    print("\n" + "=" * 70)
    print(f"❓ ВОПРОС: {query}")
    print("=" * 70)
    
    # Шаг 1: Проверяем кеш
    print("\n[Шаг 1] Проверка кеша...")
    cached_answer = cache.get(query)
    
    if cached_answer:
        # Ответ найден в кеше - возвращаем его
        elapsed_time = time.time() - start_time if measure_time else None
        print("\n💾 Ответ из кеша:")
        print("-" * 70)
        print(cached_answer)
        print("-" * 70)
        if measure_time:
            print(f"\n⏱️  Время ответа: {elapsed_time:.2f} секунд")
            return cached_answer, elapsed_time
        return cached_answer
    
    # Шаг 2: Ответа нет в кеше - выполняем RAG
    print("\n[Шаг 2] Выполнение RAG (поиск + генерация)...")
    
    try:
        # Получаем TOP_K из переменных окружения или используем значение по умолчанию
        top_k = int(os.getenv("TOP_K", "3"))
        
        answer, search_results = rag_assistant.generate_response(
            query=query,
            top_k=top_k,
            verbose=True
        )
        
        # Шаг 3: Сохраняем ответ в кеш
        print("\n[Шаг 3] Сохранение ответа в кеш...")
        cache.set(query, answer)
        
        elapsed_time = time.time() - start_time if measure_time else None
        
        # Выводим финальный ответ
        print("\n💡 ОТВЕТ:")
        print("-" * 70)
        print(answer)
        print("-" * 70)
        
        if measure_time:
            print(f"\n⏱️  Время ответа: {elapsed_time:.2f} секунд")
            return answer, elapsed_time
        
        return answer
        
    except Exception as e:
        error_msg = f"Ошибка при обработке запроса: {str(e)}"
        elapsed_time = time.time() - start_time if measure_time else None
        print(f"\n❌ {error_msg}")
        if measure_time:
            return error_msg, elapsed_time
        return error_msg


def interactive_mode(rag_assistant: RAGAssistant, cache: ResponseCache):
    """
    Интерактивный режим общения с ассистентом.
    
    Пользователь может задавать вопросы в цикле до тех пор,
    пока не введет команду выхода.
    """
    print("\n" + "=" * 70)
    print("💬 ИНТЕРАКТИВНЫЙ РЕЖИМ")
    print("=" * 70)
    print("\nВы можете задавать вопросы ассистенту.")
    print("Для выхода введите: exit, quit, выход или q")
    print("\nДоступные команды:")
    print("  • cache - показать информацию о кеше")
    print("  • clear_cache - очистить кеш")
    print("  • stats - показать статистику системы")
    print()
    
    while True:
        try:
            # Получаем ввод от пользователя
            user_input = input("\n👤 Вы: ").strip()
            
            # Проверяем команды выхода
            if user_input.lower() in ['exit', 'quit', 'выход', 'q', '']:
                print("\n👋 До свидания!")
                break
            
            # Обрабатываем специальные команды
            if user_input.lower() == 'cache':
                print(f"\n📊 Кеш содержит {cache.size()} записей")
                continue
            
            if user_input.lower() == 'clear_cache':
                cache.clear()
                print("\n✓ Кеш очищен")
                continue
            
            if user_input.lower() == 'stats':
                print(f"\n📊 СТАТИСТИКА СИСТЕМЫ:")
                print(f"  • Документов в FAISS: {rag_assistant.embedding_store.count()}")
                print(f"  • Записей в кеше: {cache.size()}")
                print(f"  • Модель LLM: {rag_assistant.model}")
                continue
            
            # Обрабатываем вопрос пользователя
            answer_question(user_input, rag_assistant, cache, measure_time=False)
            
        except KeyboardInterrupt:
            print("\n\n👋 Прервано пользователем. До свидания!")
            break
        except Exception as e:
            print(f"\n❌ Ошибка: {str(e)}")


def test_mode(rag_assistant: RAGAssistant, cache: ResponseCache):
    """
    Тестовый режим для этапа 2: задает 3 вопроса и замеряет время первого ответа каждого.
    """
    print("\n" + "=" * 70)
    print("🧪 ТЕСТОВЫЙ РЕЖИМ - ЭТАП 2")
    print("=" * 70)
    print("\nБудет задано 3 вопроса с измерением времени ответа.\n")
    
    # Список тестовых вопросов
    test_questions = [
        "Привет, что ты умеешь?",
        "Что такое RAG?",
        "Что такое ИИ?"
    ]
    
    results = []
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n\n{'#' * 70}")
        print(f"ТЕСТ {i} из {len(test_questions)}")
        print(f"{'#' * 70}")
        
        # Замеряем время ответа
        answer, elapsed_time = answer_question(question, rag_assistant, cache, measure_time=True)
        
        results.append({
            'question': question,
            'answer': answer,
            'time': elapsed_time
        })
        
        # Пауза между вопросами (кроме последнего)
        if i < len(test_questions):
            print("\n" + "-" * 70)
            input("[Нажмите Enter для следующего вопроса...]")
    
    # Выводим итоговую статистику
    print("\n\n" + "=" * 70)
    print("📊 ИТОГОВАЯ СТАТИСТИКА")
    print("=" * 70)
    
    for i, result in enumerate(results, 1):
        print(f"\n{i}. Вопрос: {result['question']}")
        print(f"   Время ответа: {result['time']:.2f} секунд")
    
    total_time = sum(r['time'] for r in results)
    avg_time = total_time / len(results)
    
    print(f"\n{'=' * 70}")
    print(f"Общее время: {total_time:.2f} секунд")
    print(f"Среднее время: {avg_time:.2f} секунд")
    print("=" * 70)
    
    return results


def demo_mode(rag_assistant: RAGAssistant, cache: ResponseCache):
    """
    Демонстрационный режим с заранее заготовленными вопросами.
    
    Показывает работу системы на примерах, включая использование кеша.
    """
    print("\n" + "=" * 70)
    print("🎬 ДЕМОНСТРАЦИОННЫЙ РЕЖИМ")
    print("=" * 70)
    print("\nСейчас будет продемонстрирована работа RAG-ассистента")
    print("на нескольких примерах вопросов.\n")
    
    # Список демо-вопросов
    demo_questions = [
        "Что такое Python и для чего он используется?",
        "Расскажи про RAG и как он работает",
        "Что такое векторные базы данных?",
        "Что такое Python и для чего он используется?"  # Повторный вопрос для демонстрации кеша
    ]
    
    for i, question in enumerate(demo_questions, 1):
        print(f"\n\n{'#' * 70}")
        print(f"ВОПРОС {i} из {len(demo_questions)}")
        print(f"{'#' * 70}")
        
        answer_question(question, rag_assistant, cache, measure_time=False)
        
        # Пауза между вопросами (кроме последнего)
        if i < len(demo_questions):
            input("\n[Нажмите Enter для следующего вопроса...]")
    
    print("\n\n" + "=" * 70)
    print("✅ ДЕМОНСТРАЦИЯ ЗАВЕРШЕНА")
    print("=" * 70)


def main():
    """
    Главная функция приложения.
    """
    try:
        # Инициализируем систему
        embedding_store, rag_assistant, cache = initialize_system()
        
        # Выбор режима работы
        print("\n" + "=" * 70)
        print("ВЫБОР РЕЖИМА РАБОТЫ")
        print("=" * 70)
        print("\n1. Интерактивный режим - задавайте свои вопросы")
        print("2. Демонстрационный режим - готовые примеры вопросов")
        print("3. Тестовый режим (Этап 2) - 3 вопроса с замером времени")
        print()
        
        mode = input("Выберите режим (1, 2 или 3, по умолчанию 1): ").strip()
        
        if mode == '2':
            demo_mode(rag_assistant, cache)
            
            # Предложить перейти в интерактивный режим
            print("\n" + "=" * 70)
            continue_interactive = input("\nПерейти в интерактивный режим? (y/n): ").strip().lower()
            if continue_interactive in ['y', 'yes', 'д', 'да', '']:
                interactive_mode(rag_assistant, cache)
        elif mode == '3':
            test_mode(rag_assistant, cache)
            
            # Предложить перейти в интерактивный режим
            print("\n" + "=" * 70)
            continue_interactive = input("\nПерейти в интерактивный режим? (y/n): ").strip().lower()
            if continue_interactive in ['y', 'yes', 'д', 'да', '']:
                interactive_mode(rag_assistant, cache)
        else:
            interactive_mode(rag_assistant, cache)
        
    except Exception as e:
        print(f"\n❌ Критическая ошибка: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

