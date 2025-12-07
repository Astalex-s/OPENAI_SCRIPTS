#!/usr/bin/env python3
"""
Скрипт для выполнения запросов к OpenAI API
"""

import os
import sys
import json
from openai import OpenAI
from dotenv import load_dotenv

# Импорт ошибок OpenAI (может быть недоступен в старых версиях)
try:
    from openai import APITimeoutError, APIConnectionError, BadRequestError
except ImportError:
    # Fallback для старых версий SDK
    APITimeoutError = Exception
    APIConnectionError = Exception
    BadRequestError = Exception

# Загрузка переменных окружения из .env файла
load_dotenv()

# Путь к файлу с промптами
PROMPTS_FILE = "prompts.json"

# Доступные модели OpenAI
AVAILABLE_MODELS = {
    "1": "gpt-3.5-turbo",
    "2": "gpt-5-mini-2025-08-07",
    "3": "o4-mini-2025-04-16"
}

# Конфигурация поддержки параметров для каждой модели
MODEL_CONFIG = {
    "gpt-3.5-turbo": {
        "supports_temperature": True,
        "supports_max_tokens": True,
        "uses_max_completion_tokens": False  # Старая модель использует max_tokens
    },
    "gpt-5-mini-2025-08-07": {
        "supports_temperature": True,
        "supports_max_tokens": True,
        "uses_max_completion_tokens": True  # Новая модель использует max_completion_tokens
    },
    "o4-mini-2025-04-16": {
        "supports_temperature": True,
        "temperature_default_only": True,  # Поддерживает только значение по умолчанию (1.0)
        "supports_max_tokens": True,
        "uses_max_completion_tokens": True  # Новая модель использует max_completion_tokens
    }
}


def load_prompts():
    """Загрузка промптов из JSON файла"""
    try:
        if os.path.exists(PROMPTS_FILE):
            with open(PROMPTS_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return data.get("prompts", [])
        else:
            return []
    except Exception as e:
        print(f"⚠ Предупреждение: Не удалось загрузить промпты из {PROMPTS_FILE}: {e}")
        return []


def select_prompt(prompts):
    """Выбор промпта из списка"""
    if not prompts:
        return None
    
    print("\n" + "=" * 60)
    print("ДОСТУПНЫЕ ПРОМПТЫ:")
    print("=" * 60)
    for prompt in prompts:
        print(f"  {prompt['id']}. {prompt['name']}")
        print(f"     Контекст: {prompt.get('context', 'Не указан')}")
    print("=" * 60)
    
    while True:
        try:
            choice = input(f"\nВыберите промпт (1-{len(prompts)}) или нажмите Enter для ручного ввода: ").strip()
            if not choice:
                return None
            
            prompt_id = int(choice)
            selected_prompt = next((p for p in prompts if p['id'] == prompt_id), None)
            
            if selected_prompt:
                return selected_prompt
            else:
                print(f"⚠ Ошибка: промпт с номером {prompt_id} не найден")
        except ValueError:
            print("⚠ Ошибка: введите корректный номер промпта")


def get_user_input():
    """Получение параметров от пользователя через интерактивный ввод"""
    print("=== OpenAI API Request Script ===\n")
    
    # Выбор модели
    print("Доступные модели:")
    for key, model in AVAILABLE_MODELS.items():
        print(f"  {key}. {model}")
    
    while True:
        model_choice = input("\nВыберите модель (1-3, по умолчанию 1): ").strip() or "1"
        if model_choice in AVAILABLE_MODELS:
            selected_model = AVAILABLE_MODELS[model_choice]
            break
        else:
            print("Ошибка: выберите номер модели из списка (1-3)")
    
    print(f"\nВыбрана модель: {selected_model}\n")
    
    # Получение конфигурации модели
    model_config = MODEL_CONFIG.get(selected_model, {
        "supports_temperature": True,
        "temperature_default_only": False,
        "supports_max_tokens": True,
        "uses_max_completion_tokens": False
    })
    
    # Вывод информации о доступных параметрах для выбранной модели
    print("=" * 60)
    print("ИНФОРМАЦИЯ О ПАРАМЕТРАХ ДЛЯ ВЫБРАННОЙ МОДЕЛИ:")
    print("=" * 60)
    
    # Информация о температуре
    if model_config["supports_temperature"]:
        if model_config.get("temperature_default_only", False):
            print("✓ Температура: ПОДДЕРЖИВАЕТСЯ")
            print("  ⚠ ОГРАНИЧЕНИЕ: Только значение по умолчанию (1.0)")
            print("  → Будет автоматически установлена в 1.0")
        else:
            print("✓ Температура: ПОДДЕРЖИВАЕТСЯ")
            print("  → Допустимый диапазон: 0.0 - 1.0")
            print("  → Значение по умолчанию: 1.0")
    else:
        print("✗ Температура: НЕ ПОДДЕРЖИВАЕТСЯ")
    
    # Информация о токенах
    if model_config["supports_max_tokens"]:
        if model_config.get("uses_max_completion_tokens", False):
            print("✓ Максимальное количество токенов: ПОДДЕРЖИВАЕТСЯ")
            print("  → Параметр: max_completion_tokens")
            print("  → Допустимые значения: положительное целое число")
            print("  → Значение по умолчанию: 1000")
        else:
            print("✓ Максимальное количество токенов: ПОДДЕРЖИВАЕТСЯ")
            print("  → Параметр: max_tokens")
            print("  → Допустимые значения: положительное целое число")
            print("  → Значение по умолчанию: 1000")
    else:
        print("✗ Максимальное количество токенов: НЕ ПОДДЕРЖИВАЕТСЯ")
    
    print("✓ System message: ПОДДЕРЖИВАЕТСЯ (опционально)")
    print("=" * 60)
    print()
    
    # Загрузка и выбор промпта
    prompts = load_prompts()
    selected_prompt = None
    user_message = None
    system_message = None
    
    if prompts:
        selected_prompt = select_prompt(prompts)
    
    if selected_prompt:
        # Использование выбранного промпта
        print(f"\n✓ Выбран промпт: {selected_prompt['name']}")
        print(f"  Контекст: {selected_prompt.get('context', 'Не указан')}")
        print(f"  Формат ответа: {selected_prompt.get('format', 'Не указан')}")
        
        # Использование role как system_message
        system_message = selected_prompt.get('role', '')
        
        # Формирование user_message из question и test_input
        question = selected_prompt.get('question', '')
        test_input = selected_prompt.get('test_input', '')
        
        if test_input:
            user_message = f"{question}\n\nВходные данные:\n{test_input}"
        else:
            user_message = question
        
        # Предложение использовать test_input или ввести свои данные
        if test_input:
            use_test = input("\nИспользовать тестовые входные данные из промпта? (y/n, по умолчанию y): ").strip().lower() or "y"
            if use_test != "y":
                custom_input = input("Введите свои входные данные: ").strip()
                if custom_input:
                    user_message = f"{question}\n\nВходные данные:\n{custom_input}"
        
        print(f"\n--- Сформированный запрос ---")
        if system_message:
            print(f"System message: {system_message[:100]}..." if len(system_message) > 100 else f"System message: {system_message}")
        print(f"User message: {user_message[:200]}..." if len(user_message) > 200 else f"User message: {user_message}")
        print()
    else:
        # Ручной ввод запроса
        user_message = input("Введите запрос для модели: ").strip()
        if not user_message:
            print("Ошибка: запрос не может быть пустым!")
            sys.exit(1)
    
    # Температура (только если модель поддерживает)
    temperature = None
    if model_config["supports_temperature"]:
        # Если модель поддерживает только значение по умолчанию, используем 1.0 без запроса
        if model_config.get("temperature_default_only", False):
            temperature = 1.0
            print("\n[Автоматически установлена температура: 1.0 (единственное поддерживаемое значение)]")
        else:
            # Для моделей с полной поддержкой температуры запрашиваем значение
            print("\n--- Параметр: Температура ---")
            print("Допустимый диапазон: 0.0 - 1.0")
            print("Значение по умолчанию: 1.0")
            while True:
                try:
                    temperature = float(input("Введите температуру: ").strip() or "1.0")
                    if 0.0 <= temperature <= 1.0:
                        break
                    else:
                        print("⚠ Ошибка: температура должна быть в диапазоне от 0.0 до 1.0")
                except ValueError:
                    print("⚠ Ошибка: введите корректное число")
    
    # Max tokens / Max completion tokens (только если модель поддерживает)
    max_tokens = None
    max_completion_tokens = None
    if model_config["supports_max_tokens"]:
        if model_config["uses_max_completion_tokens"]:
            # Для новых моделей используем max_completion_tokens
            print("\n--- Параметр: max_completion_tokens ---")
            print("Допустимые значения: положительное целое число")
            print("Значение по умолчанию: 1000")
            while True:
                try:
                    max_completion_tokens_input = input("Введите max_completion_tokens: ").strip()
                    max_completion_tokens = int(max_completion_tokens_input) if max_completion_tokens_input else 1000
                    if max_completion_tokens > 0:
                        break
                    else:
                        print("⚠ Ошибка: max_completion_tokens должен быть положительным числом")
                except ValueError:
                    print("⚠ Ошибка: введите корректное целое число")
        else:
            # Для старых моделей используем max_tokens
            print("\n--- Параметр: max_tokens ---")
            print("Допустимые значения: положительное целое число")
            print("Значение по умолчанию: 1000")
            while True:
                try:
                    max_tokens_input = input("Введите max_tokens: ").strip()
                    max_tokens = int(max_tokens_input) if max_tokens_input else 1000
                    if max_tokens > 0:
                        break
                    else:
                        print("⚠ Ошибка: max_tokens должен быть положительным числом")
                except ValueError:
                    print("⚠ Ошибка: введите корректное целое число")
    
    # System message (опционально) - только если не установлен из промпта
    if not system_message:
        print("\n--- Параметр: System message (опционально) ---")
        print("Можно указать системное сообщение для настройки поведения модели")
        print("Нажмите Enter, чтобы пропустить")
        system_message_input = input("Введите system_message: ").strip()
        if system_message_input:
            system_message = system_message_input
        else:
            system_message = None
    else:
        print(f"\n[System message установлен из выбранного промпта]")
    
    return selected_model, user_message, temperature, max_tokens, max_completion_tokens, system_message


def make_openai_request(model, messages, temperature=None, max_tokens=None, max_completion_tokens=None, client=None):
    """Выполнение запроса к OpenAI API с поддержкой истории сообщений"""
    
    # Инициализация клиента OpenAI (если не передан)
    if client is None:
        # Получение API ключа из переменной окружения или .env файла
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("Ошибка: не найден OPENAI_API_KEY!")
            print("Создайте файл .env в корне проекта и добавьте:")
            print("OPENAI_API_KEY=your-api-key-here")
            print("\nИли установите переменную окружения:")
            print("export OPENAI_API_KEY='your-api-key'")
            sys.exit(1)
        
        # Инициализация клиента OpenAI с увеличенным таймаутом
        # Таймаут по умолчанию: 60 секунд для подключения, 600 секунд для запроса
        client = OpenAI(
            api_key=api_key,
            timeout=600.0  # 10 минут таймаут для длинных запросов
        )
    
    # Получение конфигурации модели
    model_config = MODEL_CONFIG.get(model, {
        "supports_temperature": True,
        "temperature_default_only": False,
        "supports_max_tokens": True,
        "uses_max_completion_tokens": False
    })
    
    # Формирование параметров запроса в зависимости от поддержки модели
    request_params = {
        "model": model,
        "messages": messages
    }
    
    # Добавляем параметры только если модель их поддерживает и они указаны
    if model_config["supports_temperature"] and temperature is not None:
        # Если модель поддерживает только значение по умолчанию, не передаем параметр
        # (модель автоматически использует значение по умолчанию 1.0)
        if model_config.get("temperature_default_only", False):
            # Не передаем параметр temperature для таких моделей
            pass
        else:
            # Для моделей с полной поддержкой температуры передаем указанное значение
            request_params["temperature"] = temperature
    
    # Используем правильный параметр в зависимости от модели
    if model_config["supports_max_tokens"]:
        if model_config["uses_max_completion_tokens"]:
            # Для новых моделей используем max_completion_tokens
            if max_completion_tokens is not None:
                request_params["max_completion_tokens"] = max_completion_tokens
        else:
            # Для старых моделей используем max_tokens
            if max_tokens is not None:
                request_params["max_tokens"] = max_tokens
    
    print("\nОтправка запроса к OpenAI...")
    print(f"Параметры запроса: {list(request_params.keys())}")
    print(f"Сообщений в истории: {len(messages)}")
    
    try:
        # Выполнение запроса с явным указанием таймаута
        response = client.chat.completions.create(
            timeout=600.0,  # 10 минут таймаут
            **request_params
        )
        
        # Получение ответа
        result = response.choices[0].message.content
        
        # Добавляем ответ ассистента в историю сообщений
        messages.append({"role": "assistant", "content": result})
        
        return result, messages
    
    except APITimeoutError as e:
        print(f"\nОшибка: Превышено время ожидания запроса (таймаут)")
        print(f"Детали: {e}")
        print("\nРекомендации:")
        print("- Уменьшите max_tokens/max_completion_tokens")
        print("- Упростите запрос")
        print("- Проверьте интернет-соединение")
        sys.exit(1)
    
    except APIConnectionError as e:
        print(f"\nОшибка: Проблема с подключением к API")
        print(f"Детали: {e}")
        print("\nРекомендации:")
        print("- Проверьте интернет-соединение")
        print("- Проверьте доступность API OpenAI")
        sys.exit(1)
    
    except BadRequestError as e:
        error_message = str(e)
        # Проверка на ошибку неподдерживаемого значения температуры
        if "temperature" in error_message.lower() and "unsupported" in error_message.lower():
            print(f"\nОшибка: Модель не поддерживает указанное значение температуры")
            print(f"Детали: {e}")
            print("\nРекомендации:")
            print("- Эта модель поддерживает только температуру по умолчанию (1.0)")
            print("- Параметр temperature будет автоматически установлен в значение по умолчанию")
            # Повторяем запрос без температуры или с температурой 1.0
            if "temperature" in request_params:
                del request_params["temperature"]
            try:
                response = client.chat.completions.create(
                    timeout=600.0,
                    **request_params
                )
                result = response.choices[0].message.content
                # Добавляем ответ ассистента в историю сообщений
                messages.append({"role": "assistant", "content": result})
                return result, messages
            except Exception as retry_error:
                print(f"\nОшибка при повторном запросе: {retry_error}")
                sys.exit(1)
        else:
            print(f"\nОшибка запроса (BadRequestError): {e}")
            sys.exit(1)
    
    except Exception as e:
        error_type = type(e).__name__
        error_message = str(e)
        
        # Проверка на таймаут по тексту ошибки (на случай если APITimeoutError недоступен)
        if "timeout" in error_message.lower() or "timed out" in error_message.lower():
            print(f"\nОшибка: Превышено время ожидания запроса (таймаут)")
            print(f"Детали: {e}")
            print("\nРекомендации:")
            print("- Уменьшите max_tokens/max_completion_tokens")
            print("- Упростите запрос")
            print("- Проверьте интернет-соединение")
        else:
            print(f"\nОшибка при выполнении запроса ({error_type}): {e}")
        
        sys.exit(1)


def main():
    """Главная функция с поддержкой последовательных запросов"""
    # Получение параметров от пользователя
    model, user_message, temperature, max_tokens, max_completion_tokens, system_message = get_user_input()
    
    # Инициализация клиента OpenAI один раз
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Ошибка: не найден OPENAI_API_KEY!")
        print("Создайте файл .env в корне проекта и добавьте:")
        print("OPENAI_API_KEY=your-api-key-here")
        print("\nИли установите переменную окружения:")
        print("export OPENAI_API_KEY='your-api-key'")
        sys.exit(1)
    
    client = OpenAI(
        api_key=api_key,
        timeout=600.0
    )
    
    # Формирование начальной истории сообщений
    messages = []
    if system_message:
        messages.append({"role": "system", "content": system_message})
    messages.append({"role": "user", "content": user_message})
    
    # Цикл диалога
    conversation_count = 0
    while True:
        conversation_count += 1
        
        # Выполнение запроса
        try:
            result, messages = make_openai_request(
                model, 
                messages, 
                temperature, 
                max_tokens, 
                max_completion_tokens, 
                client
            )
        except Exception as e:
            print(f"\nОшибка при выполнении запроса: {e}")
            break
        
        # Вывод результата
        print("\n" + "="*50)
        print(f"ОТВЕТ #{conversation_count}:")
        print("="*50)
        print(result)
        print("="*50)
        
        # Предложение продолжить диалог
        print("\n" + "-"*50)
        print("Что дальше?")
        print("-"*50)
        print("1. Задать еще один вопрос (продолжить диалог)")
        print("2. Завершить диалог")
        
        while True:
            choice = input("\nВыберите действие (1-2, по умолчанию 1): ").strip() or "1"
            if choice in ["1", "2"]:
                break
            else:
                print("⚠ Ошибка: выберите 1 или 2")
        
        if choice == "2":
            print("\n✓ Диалог завершен.")
            print(f"Всего было выполнено запросов: {conversation_count}")
            
            # Предложение повторить запуск с теми же параметрами
            print("\n" + "-"*50)
            print("Повторить запуск с теми же параметрами?")
            print("-"*50)
            print("1. Да, повторить с теми же параметрами")
            print("2. Нет, завершить работу")
            
            while True:
                restart_choice = input("\nВыберите действие (1-2, по умолчанию 2): ").strip() or "2"
                if restart_choice in ["1", "2"]:
                    break
                else:
                    print("⚠ Ошибка: выберите 1 или 2")
            
            if restart_choice == "1":
                # Повторный запуск с теми же параметрами
                print("\n" + "="*60)
                print("ПОВТОРНЫЙ ЗАПУСК С ТЕМИ ЖЕ ПАРАМЕТРАМИ")
                print("="*60)
                print(f"Модель: {model}")
                if system_message:
                    print(f"System message: {system_message[:100]}..." if len(system_message) > 100 else f"System message: {system_message}")
                print(f"Температура: {temperature if temperature else 'не установлена'}")
                print(f"Max tokens: {max_tokens if max_tokens else 'не установлено'}")
                print(f"Max completion tokens: {max_completion_tokens if max_completion_tokens else 'не установлено'}")
                print("="*60)
                
                # Сброс истории сообщений и счетчика
                messages = []
                conversation_count = 0
                
                # Восстановление начального сообщения
                if system_message:
                    messages.append({"role": "system", "content": system_message})
                
                # Запрос нового начального вопроса
                print("\nВведите новый начальный вопрос для повторного запуска:")
                new_user_message = input("Вопрос: ").strip()
                if not new_user_message:
                    print("⚠ Вопрос не может быть пустым! Завершение работы.")
                    break
                
                messages.append({"role": "user", "content": new_user_message})
                continue  # Продолжаем цикл с новым вопросом
            else:
                break  # Завершаем работу
        
        # Запрос следующего вопроса
        print("\n" + "-"*50)
        print("СЛЕДУЮЩИЙ ВОПРОС:")
        print("-"*50)
        print("(Контекст предыдущих сообщений будет сохранен)")
        next_question = input("\nВведите ваш вопрос: ").strip()
        
        if not next_question:
            print("⚠ Вопрос не может быть пустым!")
            continue
        
        # Добавляем новый вопрос пользователя в историю
        messages.append({"role": "user", "content": next_question})


if __name__ == "__main__":
    main()

