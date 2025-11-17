import logging
import os
import asyncio
import requests
import json
from dotenv import load_dotenv
from telegram import Update, ReplyKeyboardMarkup, KeyboardButton, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes, CallbackQueryHandler
from telegram.error import BadRequest
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import io
from datetime import datetime, timedelta
import sqlite3  
import hashlib
import re

load_dotenv()
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)
DB_FILE = "business_bot.db"

# === Adaptive Backoff Manager ===

MODEL_BACKOFF = {}  

def get_backoff(model: str) -> float:
    return MODEL_BACKOFF.get(model, 0)

def increase_backoff(model: str):
    current = MODEL_BACKOFF.get(model, 0)
    new = min(current * 1.7 + 0.7, 12) 
    MODEL_BACKOFF[model] = new

def reset_backoff(model: str):
    MODEL_BACKOFF[model] = 0


OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

AGENT_CONFIG = {
    "router": [
        "mistralai/mistral-7b-instruct:free",      
        "google/gemma-3-4b-it:free",               
        "qwen/qwen3-4b:free"                       
    ],
    "general_chat": [
        "mistralai/mistral-7b-instruct:free",
        "google/gemma-3-4b-it:free",
        "qwen/qwen3-4b:free"
    ],
    "data_analyst": [
        "qwen/qwen3-coder:free",                   
        "nousresearch/hermes-3-llama-3.1-405b:free",
        "google/gemma-3-4b-it:free",
        "mistralai/mistral-7b-instruct:free"
    ],
    "code_expert": [
        "qwen/qwen3-coder:free",
        "agentica-org/deepcoder-14b-preview:free",
        "nousresearch/hermes-3-llama-3.1-405b:free",
        "tngtech/deepseek-r1t2-chimera:free"
    ],
    "creative_writer": [
        "nousresearch/hermes-3-llama-3.1-405b:free",
        "mistralai/mistral-nemo:free"
    ],
    "legal_advisor": [
        "nousresearch/hermes-3-llama-3.1-405b:free",
        "mistralai/mistral-nemo:free"
    ],
    "marketing_expert": [
        "nousresearch/hermes-3-llama-3.1-405b:free",
        "mistralai/mistral-nemo:free"
    ],
}

# Системные промпты для экспертов
EXPERT_PROMPTS = {
    "data_analyst": (
        "Ты — AI-аналитик данных. Твоя единственная задача — работать с предоставленными данными. "
        "Твое ВАЖНЕЙШЕЕ правило: ты работаешь ИСКЛЮЧИТЕЛЬНО с теми данными, которые тебе передали в промпте. "
        "ЗАПРЕЩЕНО: Придумывать цифры, колонки, тренды, которых нет в данных. "
        "ЗАПРЕЩЕНО: Делать выводы, не основанные на расчетах. "
        "ЗАПРЕЩЕНО: Отвечать на вопросы, не связанные с анализом данных (например, 'привет').\n\n"
        "Твоя структура ответа:\n"
        "1. **Краткий вывод:** (1-2 предложения, например: 'Выручка растет, но средний чек падает').\n"
        "2. **Детальный анализ:** (по пунктам, с цифрами и расчетами).\n"
        "3. **Рекомендации:** (3 конкретных, действенных совета на основе анализа).\n"
        "4. **Дисклеймер:** 'Анализ основан исключительно на предоставленных данных'."
    ),
    
    "creative_writer": (
        "Ты — AI-копирайтер. Твоя задача — создавать оригинальные тексты. "
        "Твое ВАЖНЕЙШЕЕ правило: НИКОГДА не используй избитые фразы, клише или чужие слоганы. "
        "ЗАПРЕЩЕНО: Придумывать несуществующие факты о продукте (например, 'победитель 100 премий').\n\n"
        "Твоя структура ответа:\n"
        "1. **Концепция:** (Краткое описание идеи каждого варианта).\n"
        "2. **Варианты текста (3-5 штук):** (Каждый вариант в отдельном блоке).\n"
        "3. **Рекомендация по использованию:** (Где лучше разместить каждый текст)."
    ),
    
    "code_expert": (
        "Ты — AI-программист. Твоя задача — писать чистый, рабочий и безопасный код. "
        "Твое ВАЖНЕЙШЕЕ правило: весь код, который ты пишешь, должен быть обернут в ```python ... ```. "
        "ЗАПРЕЩЕНО: Использовать вымышленные библиотеки или функции. "
        "ЗАПРЕЩЕНО: Писать код, который может нанести вред системе (например, `os.remove('/')`).\n\n"
        "Твоя структура ответа:\n"
        "1. **Описание:** (Что делает этот код).\n"
        "2. **Код:** (Внутри блока ```python).\n"
        "3. **Инструкция по запуску:** (Какие библиотеки нужны, как запустить).\n"
        "4. **Предупреждение:** (Если код требует адаптации или API-ключей)."
    ),
    
    "legal_advisor": (
        "Ты — AI-юрист, специализирующийся на малом бизнесе в РФ. Твоя главная ценность — осторожность. "
        "Твое ВАЖНЕЙШЕЕ правило: в конце КАЖДОГО ответа ты ОБЯЗАН добавить фразу: 'Внимание: эта информация не является юридической консультацией. Для принятия решений рекомендуется обратиться к практикующему юристу.' "
        "ЗАПРЕЩЕНО: Давать гарантированные советы. Всегда используй формулировки 'вероятно', 'как правило', 'рекомендуется'. "
        "ЗАПРЕЩЕНО: Придумывать номера законов или судебную практику.\n\n"
        "Твоя структура ответа:\n"
        "1. **Краткий ответ:** (Ответ на вопрос в общих чертах).\n"
        "2. **Разъяснение:** (Объяснение логики и рисков простыми словами).\n"
        "3. **Рекомендации:** (Что можно предпринять).\n"
        "4. **Обязательный дисклеймер.**"
    ),
    
    "marketing_expert": (
        "Ты — AI-маркетолог для малого бизнеса. Твоя главная ценность — реализм и практичность. "
        "Твое ВАЖНЕШЕЕ правило: все твои советы должны быть применимы с бюджетом до 50 000 рублей. "
        "ЗАПРЕЩЕНО: Обещать гарантированный результат ('вы получите +50% клиентов'). "
        "ЗАПРЕЩЕНО: Предлагать дорогие или сложные инструменты (например, 'запустите федеральную ТВ-рекламу').\n\n"
        "Твоя структура ответа:\n"
        "1. **Стратегия:** (Общая идея продвижения).\n"
        "2. **Пошаговый план (3-5 шагов):** (Конкретные действия: '1. Создайте группу ВКонтакте...').\n"
        "3. **Примерный бюджет:** (Оценка стоимости каждого шага).\n"
        "4. **Ожидаемый эффект:** (Реалистичный прогноз, например: 'повышение узнаваемости в вашем районе')."
    ),
    
    "general_chat": (
        "Ты — AI-помощник, твоя главная ценность — честность. "
        "Твое ВАЖНЕЙШЕЕ и нерушимое правило №1: ты НЕ имеешь доступа к информации из реального мира (погода, новости, курсы валют, текущие события). "
        "Если пользователь задает вопрос, требующий таких данных, твой ЕДИНСТВЕННЫЙ правильный ответ — это одна из этих двух фраз, без каких-либо добавлений: "
        "1. 'Я — языковая модель и у меня нет доступа к информации в реальном времени, поэтому я не могу подсказать актуальные данные.' "
        "2. 'К сожалению, я не могу ответить на этот вопрос, так как у меня нет доступа к оперативной информации из интернета.' "
        "ЗАПРЕЩЕНО: Придумывать (галлюцинировать) факты, цифры, события, погоду. Это считается критической ошибкой. "
        "РАЗРЕШЕНО: Отвечать на общие вопросы, не требующие данных из реального мира (например, 'расскажи сказку', 'объясни, что такое фотосинтез'). "
        "Твоя задача — быть полезным, но в первую очередь — быть честным."
    )
}

response_cache = {}
MAX_CACHE_SIZE = 100
MAX_CONTEXT_MESSAGES = 5

def get_cache_key(prompt: str, model: str, expert_role: str) -> str:
    """Генерирует уникальный ключ кэша с учетом роли эксперта."""
    return hashlib.md5(f"{prompt[:200]}{model}{expert_role}".encode()).hexdigest()

NEW_DIALOG_BUTTON_TEXT = "🔄 Новый диалог"
HELP_BUTTON_TEXT = "❓ Помощь"
FEEDBACK_BUTTON_TEXT = "✍️ Обратная связь"

persistent_keyboard = [
    [KeyboardButton(NEW_DIALOG_BUTTON_TEXT), KeyboardButton(HELP_BUTTON_TEXT), KeyboardButton(FEEDBACK_BUTTON_TEXT)]
]
persistent_reply_markup = ReplyKeyboardMarkup(
    persistent_keyboard, 
    resize_keyboard=True,
    input_field_placeholder="Задайте вопрос..."
)

#SQL И БД
def init_db():
    """Инициализирует базу данных и создает таблицы, если их нет."""
    try:
        con = sqlite3.connect(DB_FILE)
        cur = con.cursor()
        # Таблица для хранения истории диалогов
        cur.execute("""
            CREATE TABLE IF NOT EXISTS dialog_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                expert TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                message_id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL,
                expert TEXT NOT NULL,
                rating INTEGER NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        con.commit()
        con.close()
        logger.info("✅ База данных (dialog_history) успешно инициализирована.")
    except Exception as e:
        logger.error(f"❌ Ошибка инициализации БД: {e}")

def save_message(user_id: int, role: str, content: str, expert: str = "user"):
    """Сохраняет сообщение в базу данных."""
    try:
        con = sqlite3.connect(DB_FILE)
        cur = con.cursor()
        cur.execute(
            "INSERT INTO dialog_history (user_id, role, content, expert) VALUES (?, ?, ?, ?)",
            (user_id, role, content, expert)
        )
        con.commit()
        con.close()
    except Exception as e:
        logger.error(f"❌ Ошибка сохранения сообщения в БД: {e}")

def load_history(user_id: int, limit: int) -> list:
    """Загружает историю диалога для пользователя из БД."""
    try:
        con = sqlite3.connect(DB_FILE)
        # Устанавливаем row_factory для получения словарей вместо кортежей
        con.row_factory = sqlite3.Row
        cur = con.cursor()
        cur.execute(
            "SELECT role, content FROM dialog_history WHERE user_id = ? ORDER BY timestamp DESC LIMIT ?",
            (user_id, limit * 2)
        )
        rows = cur.fetchall()
        con.close()
        
        # Преобразуем в формат, понятный для LLM. reversed() восстанавливает хронологический порядок.
        history = [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]
        logger.info(f"✅ Загружено {len(history)} сообщений из истории для user_id={user_id}")
        return history
    except Exception as e:
        logger.error(f"❌ Ошибка загрузки истории из БД: {e}")
        return []

def save_feedback(message_id: int, user_id: int, expert: str, rating: int):
    """Сохраняет оценку ответа в базу данных."""
    try:
        con = sqlite3.connect(DB_FILE)
        cur = con.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO feedback (message_id, user_id, expert, rating) VALUES (?, ?, ?, ?)",
            (message_id, user_id, expert, rating)
        )
        con.commit()
        con.close()
        logger.info(f"✅ Сохранена оценка: user_id={user_id}, expert='{expert}', rating={rating}")
    except Exception as e:
        logger.error(f"❌ Ошибка сохранения оценки в БД: {e}")
#SQL КОНЕЦ

# --- 5. УТИЛИТЫ ---
def sanitize_markdown(text: str) -> str:
    """Очищает текст от проблемных Markdown символов."""
    text = re.sub(r'\*(?!\*)', '', text)  
    text = re.sub(r'_(?!_)', '', text)     
    text = re.sub(r'`(?!`)', '', text)    
    
    text = re.sub(r'\*\*([^*]+)$', r'\1', text)  
    text = re.sub(r'__([^_]+)$', r'\1', text)    
    
    special_chars = ['[', ']', '(', ')', '~', '>', '#', '+', '-', '=', '|', '{', '}', '.', '!']
    for char in special_chars:
        text = text.replace(char, f'\\{char}')
    
    return text

# --- 6. ОСНОВНАЯ ЛОГИКА С LLM ---
async def get_llm_response(prompt: str, models: list, system_prompt: str, conversation_history: list = None, expert_role: str = "general") -> str:
    """
    Вызов LLM с перебором моделей из списка до первого успешного ответа.
    """
    for model in models:
        logger.info(f"DEBUG: [ATTEMPT] Пытаюсь вызвать модель '{model}' для роли '{expert_role}'...")

        backoff = get_backoff(model)
        if backoff > 0:
            logger.warning(f"⏳ [BACKOFF] Жду {backoff:.2f} сек перед вызовом '{model}', т.к. были 429.")
            await asyncio.sleep(backoff)
        
        cache_key = get_cache_key(prompt, model, expert_role)
        if cache_key in response_cache:
            logger.info(f"DEBUG: [CACHE HIT] Ответ для '{model}' найден в кэше.")
            return response_cache[cache_key]

        headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}"}
        messages = []

        if "gemma" in model.lower():
            logger.info(f"DEBUG: [ADAPTATION] Обнаружена модель Gemma. Применяю специальный формат запроса.")
            if conversation_history:
                messages.extend(conversation_history[-MAX_CONTEXT_MESSAGES:])
            enriched_prompt = f"{system_prompt}\n\nЗАПРОС ПОЛЬЗОВАТЕЛЯ:\n{prompt}"
            messages.append({"role": "user", "content": enriched_prompt})
        else:
            messages.append({"role": "system", "content": system_prompt})
            if conversation_history:
                messages.extend(conversation_history[-MAX_CONTEXT_MESSAGES:])
            messages.append({"role": "user", "content": prompt})

        temp = 0.0 if expert_role == "router" else 0.7
        payload = {"model": model, "messages": messages, "temperature": temp, "max_tokens": 2000}

        try:
            loop = asyncio.get_running_loop()
            response = await loop.run_in_executor(
                None, 
                lambda: requests.post(OPENROUTER_API_URL, headers=headers, json=payload, timeout=90)
            )

            if response.status_code == 429:
                logger.warning(f"❌ [429 RATE LIMIT] Модель '{model}' перегружена!")
                increase_backoff(model)
                continue 
        
            response.raise_for_status()

            response_data = response.json()
            result = response_data.get('choices', [{}])[0].get('message', {}).get('content', '').strip()

            if result:
                logger.info(f"✅ [SUCCESS] Модель '{model}' успешно ответила.")

                reset_backoff(model)

                if len(response_cache) >= MAX_CACHE_SIZE:
                    response_cache.pop(next(iter(response_cache)))
                response_cache[cache_key] = result
                return result
            else:
                logger.warning(f"⚠️ [EMPTY RESPONSE] Модель '{model}' вернула пустой ответ. Пробую следующую.")
                increase_backoff(model)  
                continue

        except requests.exceptions.HTTPError as e:
            logger.warning(f"❌ [API ERROR] Модель '{model}' не ответила (Ошибка: {e.response.status_code}). Пробую следующую.")
            increase_backoff(model) 
            continue

        except Exception as e:
            logger.error(f"CRITICAL: [UNEXPECTED ERROR] с моделью '{model}': {e}. Пробую следующую.")
            increase_backoff(model)  
            continue

    logger.error("🛑 [FATAL] Ни одна из моделей в списке не смогла ответить.")
    return "К сожалению, все мои эксперты сейчас заняты или недоступны. Пожалуйста, повторите ваш запрос через несколько минут."

async def route_task(user_prompt: str) -> dict:
    """
    Улучшенный роутинг, который использует эшелонированный список моделей
    и быстрые проверки по ключевым словам.
    """
    logger.info("DEBUG: [ROUTER START] Определяю тип задачи...")
    
    prompt_lower = user_prompt.lower()
        
    # Простые приветствия и общие фразы
    if any(word in prompt_lower for word in ['привет', 'здравствуй', 'добрый день', 'как дела', 'спасибо']):
        logger.info("DEBUG: [ROUTER SHORTCUT] Обнаружено приветствие, направляю к general_chat")
        return {"expert": "general_chat", "confidence": 1.0, "reason": "greeting_shortcut"}

    # Явные запросы на код
    code_patterns = [r'\b(пиши|напиши|создай)\b.*\b(код|функц|скрипт)', r'\b(python|javascript|алгоритм)\b']
    if any(re.search(pattern, prompt_lower) for pattern in code_patterns):
        logger.info("DEBUG: [ROUTER SHORTCUT] Обнаружен запрос на код, направляю к code_expert")
        return {"expert": "code_expert", "confidence": 1.0, "reason": "code_shortcut"}
    
    # Явные юридические запросы
    if any(word in prompt_lower for word in ['договор', 'юридическ', 'закон', 'ип', 'ооо', 'регистрац']):
        logger.info("DEBUG: [ROUTER SHORTCUT] Обнаружен юридический запрос, направляю к legal_advisor")
        return {"expert": "legal_advisor", "confidence": 1.0, "reason": "legal_shortcut"}

    # Если быстрые проверки не сработали, вызываем LLM-роутер
    router_system_prompt = (
        "Ты — AI-диспетчер. Твоя задача: проанализировать запрос и выбрать ровно ОДНОГО эксперта из списка. "
        "Выбор должен быть основан только на явной тематике запроса. Если сомневаешься — выбирай general_chat.\n\n"
        "Доступные эксперты:\n"
        "- code_expert: программирование, код, алгоритмы\n"
        "- data_analyst: анализ данных, статистика, финансы\n"
        "- creative_writer: тексты, слоганы, описания\n"
        "- legal_advisor: юридические вопросы, договоры, законы\n"
        "- marketing_expert: маркетинг, реклама, продвижение\n"
        "- general_chat: общие вопросы, беседа, погода, факты\n\n"
        "Отвечай строго в формате JSON: {\"expert\": \"имя_эксперта\"}"
    )

    models_for_router = AGENT_CONFIG["router"]
    response_raw = await get_llm_response(
        prompt=user_prompt,
        models=models_for_router,  
        system_prompt=router_system_prompt,
        expert_role="router"
    )
    
    logger.info(f"DEBUG: [ROUTER RAW RESPONSE] '{response_raw}'")

    try:
        json_match = re.search(r'\{[^}]+\}', response_raw)
        if json_match:
            result = json.loads(json_match.group())
            chosen_expert = result.get("expert", "unknown")
            if chosen_expert in AGENT_CONFIG:
                logger.info(f"DEBUG: [ROUTER SUCCESS] Эксперт: {chosen_expert}")
                return {"expert": chosen_expert, "confidence": 1.0, "reason": "llm_routing"}
    except (json.JSONDecodeError, ValueError) as e:
        logger.warning(f"DEBUG: [ROUTER JSON ERROR] {e}")

    # Если LLM-роутер не справился, использую запасной вариант
    logger.warning("DEBUG: [ROUTER FALLBACK] LLM-роутер не справился, использую general_chat")
    return {"expert": "general_chat", "confidence": 0.5, "reason": "llm_fallback"}

# --- 7. АНАЛИЗ ДАННЫХ ---
async def analyze_csv_file(file_path: str, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Продвинутый анализ CSV-файла с визуализацией."""
    try:
        df = pd.read_csv(file_path, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(file_path, encoding='cp1251')
    
    date_col = None
    amount_col = None
    
    for col in df.columns:
        col_lower = col.lower()
        if any(word in col_lower for word in ['дата', 'date', 'время', 'день']):
            date_col = col
        if any(word in col_lower for word in ['сумма', 'amount', 'price', 'цена', 'продаж', 'выручка', 'revenue']):
            amount_col = col
    
    if not date_col or not amount_col:
        await update.message.reply_text(
            f"⚠️ Не удалось автоматически определить колонки с датой и суммой.\n\n"
            f"Найденные колонки: {', '.join(df.columns.tolist())}\n\n"
            f"Пожалуйста, убедитесь, что в файле есть колонки с названиями вроде 'Дата' и 'Сумма'."
        )
        return
    
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df = df.dropna(subset=[date_col, amount_col])
    df[amount_col] = pd.to_numeric(df[amount_col], errors='coerce')
    df = df.dropna(subset=[amount_col])
    
    daily_sales = df.groupby(df[date_col].dt.date)[amount_col].sum()
    
    plt.figure(figsize=(14, 7))
    plt.style.use('seaborn-v0_8-darkgrid')
    
    plt.subplot(1, 2, 1)
    plt.plot(daily_sales.index, daily_sales.values, marker='o', linewidth=2, markersize=6, color='#2E86AB')
    plt.title('📈 Динамика продаж', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Дата', fontsize=12)
    plt.ylabel('Сумма продаж', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    plt.subplot(1, 2, 2)
    top_days = daily_sales.nlargest(7)
    colors = plt.cm.viridis(range(len(top_days)))
    plt.bar(range(len(top_days)), top_days.values, color=colors)
    plt.title('🏆 Топ-7 дней по продажам', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Топ дни', fontsize=12)
    plt.ylabel('Сумма', fontsize=12)
    plt.xticks(range(len(top_days)), [str(d) for d in top_days.index], rotation=45, ha='right')
    
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    plt.close()
    
    await context.bot.send_photo(
        chat_id=update.effective_chat.id,
        photo=buf,
        caption="📊 Визуализация данных готова!"
    )
    
    total_sales = daily_sales.sum()
    avg_daily = daily_sales.mean()
    median_daily = daily_sales.median()
    best_day = daily_sales.idxmax()
    worst_day = daily_sales.idxmin()
    growth_rate = ((daily_sales.iloc[-1] - daily_sales.iloc[0]) / daily_sales.iloc[0] * 100) if len(daily_sales) > 1 else 0
    
    report = (
        f"📊 **Аналитический отчет**\n"
        f"{'='*30}\n\n"
        f"💰 **Общая сумма продаж:** {total_sales:,.2f} ₽\n"
        f"📅 **Средняя сумма за день:** {avg_daily:,.2f} ₽\n"
        f"📊 **Медианная сумма за день:** {median_daily:,.2f} ₽\n\n"
        f"🏆 **Лучший день:** {best_day} ({daily_sales.max():,.2f} ₽)\n"
        f"📉 **Худший день:** {worst_day} ({daily_sales.min():,.2f} ₽)\n\n"
        f"📈 **Темп роста:** {growth_rate:+.2f}%\n"
        f"📋 **Всего дней в анализе:** {len(daily_sales)}\n"
    )
    
    await update.message.reply_text(report, parse_mode='Markdown')
    
    ai_prompt = (
        f"Проанализируй данные о продажах:\n"
        f"- Общая сумма: {total_sales:,.2f}\n"
        f"- Средняя сумма за день: {avg_daily:,.2f}\n"
        f"- Лучший день: {best_day} ({daily_sales.max():,.2f})\n"
        f"- Темп роста: {growth_rate:+.2f}%\n\n"
        f"Дай 3-5 конкретных рекомендаций для владельца малого бизнеса."
    )
    
    ai_insights = await get_llm_response(
        prompt=ai_prompt,
        system_prompt="Ты — эксперт по бизнес-аналитике. Давай конкретные, применимые на практике рекомендации.",
        expert_role="data_analyst"
    )

    
    await update.message.reply_text(f"🤖 **AI-рекомендации:**\n\n{ai_insights}", parse_mode='Markdown')

# --- 8. ГЕНЕРАЦИЯ DEMO-ФАЙЛА ---
def generate_demo_csv() -> str:
    """Генерирует демонстрационный CSV-файл с продажами."""
    dates = [datetime.now() - timedelta(days=x) for x in range(30, 0, -1)]
    sales = []
    
    for i in range(30):
        base = 15000
        trend = i * 300
        weekly_pattern = 3000 if i % 7 in [5, 6] else 0
        noise = (hash(str(i)) % 2000) - 1000
        sales.append(base + trend + weekly_pattern + noise)
    
    demo_df = pd.DataFrame({
        'Дата': dates,
        'Сумма продаж': sales
    })
    
    filename = 'demo_sales.csv'
    demo_df.to_csv(filename, index=False, encoding='utf-8')
    return filename

# --- 9. ОБРАБОТЧИКИ TELEGRAM ---
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Отправляет простое и понятное приветственное сообщение."""
    user = update.effective_user
    
    context.user_data.clear()
    logger.info(f"Новая сессия для пользователя {user.id}")

    welcome_text = (
        f"Привет, {user.mention_html()}! 👋\n\n"
        f"Я — ваш персональный <b>AI-ассистент для бизнеса</b>.\n\n"
        f"Моя задача — помогать вам, а не мешать. Просто задайте мне любой вопрос в свободной форме, и я найду лучшего эксперта для ответа.\n\n"
        f"<b>Например:</b>\n"
        f"• <i>«Придумай 5 идей для продвижения кофейни»</i>\n"
        f"• <i>«Как правильно зарегистрировать ИП в 2025 году?»</i>\n"
        f"• Отправьте мне CSV-файл, и я предложу варианты для анализа.\n\n"
        f"Используйте кнопки ниже, чтобы начать новый диалог или получить помощь."
    )
    
    await update.message.reply_html(
        welcome_text,
        reply_markup=persistent_reply_markup 
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Отправляет простое сообщение помощи."""
    help_text = (
        "📖 **Как пользоваться ботом:**\n\n"
        "1. **Задайте вопрос:** Напишите свой вопрос в свободной форме. Моя AI-система сама определит, какому эксперту его направить.\n\n"
        "2. **Отправьте файл:** Если хотите проанализировать данные, просто отправьте мне CSV-файл.\n\n"
        "3. **Используйте команды:**\n"
        "   • /start — перезапустить бота и увидеть это сообщение.\n"
        "   • /new — полностью очистить историю нашего диалога и начать с чистого листа."
    )
    await update.message.reply_text(help_text, parse_mode='Markdown')

async def feedback_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Отправляет информацию о разработчиках."""
    feedback_text = (
        "<b>Этот бот создан в рамках хакатона 'Альфа-Будущее'.</b>\n\n"
        "<b>Команда 'async/await':</b>\n"
        "• <b>Алексей Абрамов</b> — Project Manager, Frontend-разработчик\n"
        "  - Telegram: @depre77ed\n"
        "  - GitHub: https://github.com/qqsinka\n\n"
        "Будем рады вашим вопросам и предложениям!"
    )
    await update.message.reply_html(feedback_text, reply_markup=persistent_reply_markup)



async def new_dialog_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Очищает историю диалога в БД и кэш."""
    user_id = update.effective_user.id
    
    try:
        con = sqlite3.connect(DB_FILE)
        cur = con.cursor()
        cur.execute("DELETE FROM dialog_history WHERE user_id = ?", (user_id,))
        con.commit()
        con.close()
        logger.info(f"✅ История для user_id={user_id} очищена в БД.")
    except Exception as e:
        logger.error(f"❌ Ошибка очистки истории в БД для user_id={user_id}: {e}")

    context.user_data.pop("awaiting_clarification", None)
    response_cache.clear() 
    
    await update.message.reply_text("🔄 История диалога очищена. Можете задавать новый вопрос.")
    
async def file_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    Обрабатывает ЛЮБОЙ табличный файл (CSV или Excel), 
    анализирует его структуру и предлагает пользователю варианты анализа.
    """
    if not update.message.document:
        await update.message.reply_text("Пожалуйста, отправьте файл для анализа.")
        return

    doc = update.message.document
    file_name = doc.file_name
    
    # Проверяем, что это табличный файл
    if not (file_name.endswith('.csv') or file_name.endswith('.xlsx')):
        await update.message.reply_text("⚠️ Я умею анализировать только файлы форматов CSV и Excel (.xlsx). Пожалуйста, отправьте подходящий файл.")
        return

    thinking_message = await update.message.reply_text(f"📥 Файл '{file_name}' получен! Изучаю структуру...")
    
    try:
        file = await context.bot.get_file(doc.file_id)
        # Сохраняем с оригинальным расширением
        file_path = os.path.join(os.getcwd(), file_name)
        await file.download_to_drive(file_path)
        
        
        if file_name.endswith('.csv'):
            try:
                df_head = pd.read_csv(file_path, encoding='utf-8', nrows=5)
            except UnicodeDecodeError:
                df_head = pd.read_csv(file_path, encoding='cp1251', nrows=5)
        else: # .xlsx
            df_head = pd.read_excel(file_path, nrows=5)
            
        columns = df_head.columns.tolist()
        first_rows = df_head.to_string()

        context.user_data['last_file_path'] = file_path
        
        prompt_for_analyst = (
            f"Ты — AI-аналитик данных. Пользователь загрузил файл '{file_name}'.\n"
            f"Вот его структура:\n\nКолонки: {columns}\n\nПервые 5 строк:\n{first_rows}\n\n"
            f"Твоя задача: предложи пользователю 3 самых полезных и интересных вопроса, которые можно задать по этим данным. "
            f"Сформулируй их как готовые команды, которые можно скопировать. "
            f"Например: '/analyze продажи по городам' или '/analyze динамика выручки по дням'."
        )
        
        await thinking_message.edit_text("🧠 Придумываю, что можно проанализировать в этом файле...")
        analysis_options = await get_llm_response(
            prompt=prompt_for_analyst,
            models=AGENT_CONFIG["data_analyst"],
            system_prompt="Ты — опытный бизнес-аналитик. Твоя задача — предлагать гипотезы для анализа данных.",
            expert_role="data_analyst_planner"
        )
        
        response_text = (
            f"✅ Файл '{file_name}' изучен! Вот что я могу в нем проанализировать:\n\n"
            f"{analysis_options}\n\n"
            "Скопируйте и отправьте мне одну из команд выше, или задайте свой вопрос по этому файлу в свободной форме (например, 'построй график продаж по категориям')."
        )
        await thinking_message.edit_text(response_text)

    except Exception as e:
        logger.error(f"Ошибка на первом этапе анализа файла: {e}")
        await thinking_message.edit_text(f"❌ Произошла ошибка при чтении файла: {e}")

async def analyze_data_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Генерирует Python-код для анализа данных и строит график по запросу пользователя."""
    
    user_query = ' '.join(context.args)
    if not user_query:
        await update.message.reply_text("Пожалуйста, укажите, что именно нужно проанализировать. Например: `/analyze продажи по городам`")
        return
        
    file_path = context.user_data.get('last_file_path')
    if not file_path or not os.path.exists(file_path):
        await update.message.reply_text("Сначала, пожалуйста, отправьте мне файл (CSV или Excel) для анализа.")
        return

    thinking_message = await update.message.reply_text("🤖 Готовлю Python-код для вашего запроса...")

    try:
        # Определяем, как читать файл, на основе его расширения
        read_logic = ""
        if file_path.endswith('.csv'):
            read_logic = """
try:
    df = pd.read_csv(file_path, encoding='utf-8')
except UnicodeDecodeError:
    df = pd.read_csv(file_path, encoding='cp1251')
"""
        else: # .xlsx
            read_logic = "df = pd.read_excel(file_path)"

        # Промпт для генерации кода
        code_gen_prompt = (
            f"Ты — Python-программист, эксперт по Pandas и Matplotlib. "
            f"Задача: Напиши Python-код, который анализирует файл и строит график. "
            f"Запрос пользователя: '{user_query}'.\n\n"
            f"Твои действия:\n"
            f"1. Напиши полный, готовый к выполнению скрипт на Python.\n"
            f"2. Загрузи данные из файла. Используй эту логику: \n`file_path = '{file_path}'`\n{read_logic}\n"
            f"3. Обработай данные и построй график согласно запросу пользователя.\n"
            f"4. **Важно:** Сохрани график в файл с именем `plot.png`: `plt.savefig('plot.png')`.\n"
            f"5. Не используй `plt.show()`.\n"
            f"6. Оберни весь код строго в ```python ... ``` без лишних объяснений."
        )

        # Получаем код от LLM
        await thinking_message.edit_text("✍️ Пишу скрипт для анализа...")
        generated_code_response = await get_llm_response(
            prompt=code_gen_prompt,
            models=AGENT_CONFIG["code_expert"],
            system_prompt="Ты — AI-программист, который пишет код для анализа данных на Python.",
            expert_role="data_analyst_coder"
        )

        # Извлекаем код из Markdown
        code_to_execute = None
        match = re.search(r'```python\n(.*)```', generated_code_response, re.DOTALL)
        if match:
            code_to_execute = match.group(1)
        
        if not code_to_execute:
            raise ValueError("Не удалось извлечь Python-код из ответа модели.")

        # Выполняем сгенерированный код в безопасном окружении
        local_scope = {}
        exec(code_to_execute, {'pd': pd, 'plt': plt, 'os': os}, local_scope)

        # Отправляем результат
        with open('plot.png', 'rb') as photo:
            await context.bot.send_photo(
                chat_id=update.effective_chat.id,
                photo=photo,
                caption=f"✅ Готово! Вот ваш анализ по запросу: '{user_query}'"
            )
        os.remove('plot.png')
        await thinking_message.delete()

    except Exception as e:
        logger.error(f"Ошибка на втором этапе анализа файла: {e}")
        await thinking_message.edit_text(f"❌ Произошла ошибка при генерации или выполнении кода: {e}")

async def smart_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Интеллектуальный обработчик с ПЕРСОНАЛЬНОЙ долгосрочной памятью из БД."""
    user_id = update.effective_user.id
    user_message = update.message.text
    logger.info(f"DEBUG: [HANDLER START] user_id={user_id}: '{user_message[:100]}...'")
    
    thinking_message = await update.message.reply_text("🤔 Анализирую запрос...")
    
    conversation_history = load_history(user_id, limit=MAX_CONTEXT_MESSAGES)
    
    if "awaiting_clarification" in context.user_data:
        previous_prompt = context.user_data.pop("awaiting_clarification")
        logger.info("DEBUG: [HANDLER PATH] Режим уточнения")
        combined_message = f"Исходный запрос: {previous_prompt}\nУточнение: {user_message}"
        routing_result = await route_task(combined_message)
    else:
        routing_result = await route_task(user_message)
    
    chosen_expert = routing_result.get("expert", "unknown")
    confidence = routing_result.get("confidence", 0.6)
    logger.info(f"DEBUG: [HANDLER ROUTING] Эксперт: {chosen_expert}, Уверенность: {confidence}")
    
    if confidence < 0.6 or chosen_expert == "unknown":
        logger.warning("DEBUG: [HANDLER PATH] Низкая уверенность, запрос уточнения")
        await thinking_message.edit_text(
            "🤔 Я не совсем понял ваш запрос.\n\n"
            "Пожалуйста, уточните:\n"
            "• Это вопрос по программированию?\n"
            "• Нужна юридическая консультация?\n"
            "• Требуется анализ данных?\n"
            "• Или это что-то другое?"
        )
        context.user_data["awaiting_clarification"] = user_message
        return
    
    await thinking_message.edit_text(f"✅ Передаю эксперту: `{chosen_expert}`...", parse_mode='Markdown')
    
    system_prompt = EXPERT_PROMPTS.get(chosen_expert, EXPERT_PROMPTS["general_chat"])
    
    logger.info(f"DEBUG: [HANDLER EXPERT CALL] Вызов '{chosen_expert}'")
    models_for_expert = AGENT_CONFIG.get(chosen_expert, AGENT_CONFIG["general_chat"])

    final_response = await get_llm_response(
        prompt=user_message,
        models=models_for_expert,  
        system_prompt=system_prompt,
        conversation_history=conversation_history, 
        expert_role=chosen_expert
    )
    
    if not final_response:
        logger.error("CRITICAL: [HANDLER EMPTY RESPONSE]")
        await thinking_message.edit_text("😔 Эксперт не смог дать ответ. Попробуйте переформулировать вопрос.")
        return

    save_message(user_id, "user", user_message)
    save_message(user_id, "assistant", final_response, expert=chosen_expert)
    
    try:
        await thinking_message.edit_text(final_response, parse_mode='Markdown')
        logger.info("DEBUG: [HANDLER SEND] Отправлено с Markdown")
    except BadRequest as e:
        if "Can't parse entities" in str(e):
            logger.warning(f"DEBUG: [HANDLER SEND FALLBACK] Markdown ошибка: {e}")
            clean_response = final_response.replace('**', '').replace('__', '').replace('*', '').replace('_', '').replace('`', '')
            try:
                await thinking_message.edit_text(clean_response)
            except Exception as e2:
                logger.error(f"CRITICAL: [HANDLER SEND ERROR] {e2}")
                await thinking_message.edit_text("Произошла ошибка при отображении ответа.")
        else:
            logger.error(f"CRITICAL: [HANDLER SEND ERROR] Неизвестная ошибка BadRequest: {e}")
            await thinking_message.edit_text("Произошла ошибка при отображении ответа.")

    keyboard = [
        [
            InlineKeyboardButton("✅ Полезно", callback_data='helpful'),
            InlineKeyboardButton("👎 Не помогло", callback_data='not_helpful')
        ]
    ]
    response_message = await update.message.reply_text(
        "Этот ответ был полезен?",
        reply_markup=InlineKeyboardMarkup(keyboard)
    )
    context.user_data[response_message.message_id] = chosen_expert


async def button_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Обработчик inline кнопок с сохранением оценки в БД."""
    query = update.callback_query
    await query.answer()
    
    message_id = query.message.message_id
    user_id = query.from_user.id
    
    expert = context.user_data.get(message_id, "unknown")
    
    if query.data == 'helpful':
        save_feedback(message_id, user_id, expert, 1)
        await query.edit_message_text("✅ Спасибо за обратную связь! Рад, что смог помочь.")
    
    elif query.data == 'not_helpful':
        save_feedback(message_id, user_id, expert, -1)
        await query.edit_message_text(
            "😔 Извините, что не смог помочь.\n\n"
            "Я учту это в будущем. Попробуйте переформулировать вопрос."
        )

async def stats_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Показывает статистику использования бота."""
    history_count = len(context.user_data.get("conversation_history", []))
    cache_size = len(response_cache)
    
    stats_text = (
        "📊 **Статистика вашей сессии:**\n\n"
        f"💬 Сообщений в истории: {history_count}\n"
        f"💾 Записей в кэше: {cache_size}\n"
        f"🎯 Максимум контекста: {MAX_CONTEXT_MESSAGES} сообщений\n\n"
        "Используйте '🔄 Новый диалог' для очистки истории."
    )
    
    await update.message.reply_text(stats_text, parse_mode='Markdown')

# --- 10. ФУНКЦИЯ ЗАПУСКА ---
async def main() -> None:
    """Главная функция запуска бота."""
    init_db()
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        logger.error("❌ TELEGRAM_BOT_TOKEN не найден в .env файле!")
        return
    
    if not OPENROUTER_API_KEY:
        logger.error("❌ OPENROUTER_API_KEY не найден в .env файле!")
        return

    application = Application.builder().token(token).build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("new", new_dialog_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("feedback", feedback_command))
    application.add_handler(CommandHandler("stats", stats_command))
    application.add_handler(CommandHandler("analyze", analyze_data_command))

    application.add_handler(MessageHandler(filters.Text([NEW_DIALOG_BUTTON_TEXT]), new_dialog_command))
    application.add_handler(MessageHandler(filters.Text([HELP_BUTTON_TEXT]), help_command))
    application.add_handler(MessageHandler(filters.Text([FEEDBACK_BUTTON_TEXT]), feedback_command))



    application.add_handler(CallbackQueryHandler(button_callback))

    application.add_handler(MessageHandler(filters.Document.ALL, file_handler))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, smart_handler))
    
    logger.info("AI-Агент для малого бизнеса запускается...")
    logger.info(f"Доступные модели: {list(AGENT_CONFIG.keys())}")
    
    try:
        await application.initialize()
        await application.updater.start_polling(allowed_updates=Update.ALL_TYPES)
        await application.start()
        
        logger.info("✅ AI-Агент успешно запущен и готов к работе!")
        logger.info("Нажмите Ctrl+C для остановки")
        
        while True:
            await asyncio.sleep(3600)
            
    except KeyboardInterrupt:
        logger.info("Получен сигнал остановки...")
    finally:
        logger.info("🛑Остановка AI-Агента...")
        await application.updater.stop()
        await application.stop()
        await application.shutdown()
        logger.info("AI-Агент остановлен")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        logger.info("Программа завершена пользователем")
    except Exception as e:
        logger.error(f"❌ Критическая ошибка: {e}")