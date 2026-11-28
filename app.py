import ast
import json
import math
import os
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
from flask import (
    Flask, request, render_template_string,
    jsonify, send_file, redirect, url_for
)
 
# 1. НАСТРОЙКИ И ЗАГРУЗКА ДАТАСЕТА

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_FILE = DATA_DIR / "books_enriched.csv"

DATA_URL = (
    "https://raw.githubusercontent.com/"
    "malcolmosh/goodbooks-10k/master/books_enriched.csv"
)

DATA_DIR.mkdir(exist_ok=True)

# Минимальный набор обязательных столбцов.
REQUIRED_COLUMNS = {"title", "authors", "genres"}

def download_dataset():
    """Проверяет наличие датасета и скачивает его при необходимости."""

    if DATA_FILE.exists():
        try:
            test = pd.read_csv(DATA_FILE, nrows=5)

            if REQUIRED_COLUMNS.issubset(test.columns):
                print("[OK] Датасет уже скачан.")
                return
            else:
                print("[INFO] Файл датасета повреждён или имеет другую структуру.")
        except Exception:
            print("[INFO] Не удалось прочитать существующий датасет.")

    print("[INFO] Скачивание датасета Goodbooks-10k Extended...")

    try:
        response = requests.get(
            DATA_URL,
            timeout=120,
            stream=True
        )
        response.raise_for_status()

        temporary_file = DATA_FILE.with_suffix(".tmp")

        with open(temporary_file, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)

        # Проверяем загруженный CSV перед сохранением.
        test = pd.read_csv(temporary_file, nrows=5)

        if not REQUIRED_COLUMNS.issubset(test.columns):
            temporary_file.unlink(missing_ok=True)
            raise ValueError("Структура скачанного датасета не соответствует ожидаемой.")

        temporary_file.replace(DATA_FILE)

        print("[OK] Датасет успешно скачан.")

    except Exception as error:
        print("[ERROR] Не удалось скачать датасет:", error)
        raise RuntimeError(
            "Не удалось загрузить базу книг. "
            "Проверь подключение к интернету и запусти программу повторно."
        )

# 2. ЗАГРУЗКА И ОБРАБОТКА БАЗЫ ЗНАНИЙ 

def parse_genres(value):
    """Преобразует жанры из CSV в обычный список."""

    if pd.isna(value):
        return []

    if isinstance(value, list):
        return value

    try:
        result = ast.literal_eval(str(value))

        if isinstance(result, list):
            return [str(item).strip() for item in result]

    except (ValueError, SyntaxError):
        pass

    return [
        item.strip()
        for item in str(value).split(",")
        if item.strip()
    ]

def safe_number(value, default=0):
    try:
        number = float(value)

        if math.isnan(number) or math.isinf(number):
            return default

        return number

    except (ValueError, TypeError):
        return default

def load_books():
    """Загружает и подготавливает сведения о книгах."""

    print("[INFO] Загрузка базы знаний...")

    df = pd.read_csv(DATA_FILE, low_memory=False)

    df["genres_list"] = df["genres"].apply(parse_genres)

    # Удаляем записи без названия.
    df = df.dropna(subset=["title"])

    books = []

    for _, row in df.iterrows():

        title = str(row.get("title", "")).strip()

        if not title:
            continue

        authors = str(row.get("authors", "Неизвестен"))

        if authors == "nan":
            authors = "Неизвестен"

        genres = row["genres_list"]

        year = safe_number(
            row.get("original_publication_year", 0)
        )

        pages = safe_number(row.get("pages", 0))
        rating = safe_number(
            row.get("average_rating", 0)
        )

        ratings_count = safe_number(
            row.get("ratings_count", 0)
        )

        description = str(
            row.get("description", "")
        )

        if description == "nan":
            description = "Описание отсутствует."

        cover = str(row.get("image_url", ""))

        if cover == "nan":
            cover = ""

        books.append({
            "title": title,
            "authors": authors,
            "year": int(year) if year else None,
            "pages": int(pages) if pages else None,
            "rating": round(rating, 2),
            "ratings_count": int(ratings_count),
            "genres": genres,
            "description": description,
            "cover": cover
        })

    print(f"[OK] Загружено книг: {len(books)}")

    return books

# Проверяем датасет и загружаем книги.
download_dataset()
BOOKS = load_books()
 
# 3. ПОДГОТОВКА СПИСКА ЖАНРОВ 

def normalize_genre(genre):
    """Приводит название жанра к удобному для сравнения виду."""

    return (
        str(genre)
        .lower()
        .replace("-", " ")
        .replace("_", " ")
        .strip()
    )

genre_counts = {}

for book in BOOKS:
    for genre in book["genres"]:
        normalized = normalize_genre(genre)

        if normalized:
            genre_counts[normalized] = (
                genre_counts.get(normalized, 0) + 1
            )

# Показываем наиболее распространённые жанры.
ALL_GENRES = sorted(
    genre_counts,
    key=lambda x: genre_counts[x],
    reverse=True
)[:50]
 
# 4. МАШИНА ВЫВОДА 

def evaluate_book(book, selected_genres, preferred_author="",
                  min_year=0, max_year=0, min_pages=0, max_pages=0):
    """
    Оценивает соответствие книги интересам пользователя.

    Правила:
    1. Совпадение жанров — до 70 баллов.
    2. Пользовательский рейтинг — до 20 баллов.
    3. Популярность книги — до 10 баллов.
    """

    book_genres = {
        normalize_genre(g)
        for g in book["genres"]
    }

    selected = {
        normalize_genre(g)
        for g in selected_genres
    }

    matched = selected.intersection(book_genres)

    if not matched:
        return None

    # Проверка автора.
    if preferred_author:
        if preferred_author.lower() not in book["authors"].lower():
            return None

    # Проверка года.
    year = book["year"] or 0

    if min_year and year and year < min_year:
        return None

    if max_year and year and year > max_year:
        return None

    # Проверка объёма.
    pages = book["pages"] or 0

    if min_pages and pages and pages < min_pages:
        return None

    if max_pages and pages and pages > max_pages:
        return None

    # Правило 1: соответствие жанрам.
    genre_score = (
        len(matched) / len(selected) * 70
        if selected else 0
    )

    # Правило 2: пользовательский рейтинг.
    rating_score = book["rating"] / 5 * 20

    # Правило 3: популярность.
    popularity = min(
        math.log10(book["ratings_count"] + 1) / 6,
        1
    )

    popularity_score = popularity * 10

    total_score = min(
        round(genre_score + rating_score + popularity_score),
        100
    )

    if total_score >= 70:
        degree = "Высокое"
    elif total_score >= 40:
        degree = "Среднее"
    else:
        degree = "Низкое"

    missing = selected - book_genres

    explanation = []

    explanation.append(
        "Совпавшие интересы: " +
        ", ".join(sorted(matched))
    )

    if missing:
        explanation.append(
            "Не совпали: " + ", ".join(sorted(missing))
        )

    explanation.append(
        f"Рейтинг книги: {book['rating']} из 5."
    )
    return {
        **book,
        "percent": total_score,
        "degree": degree,
        "matched": sorted(matched),
        "missing": sorted(missing),
        "explanation": " ".join(explanation)
    }

def recommend_books(selected_genres, author="", min_year=0, max_year=0, min_pages=0, max_pages=0):

    results = []

    for book in BOOKS:

        result = evaluate_book(
            book,
            selected_genres,
            author,
            min_year,
            max_year,
            min_pages,
            max_pages
        )

        if result:
            results.append(result)

    results.sort(
        key=lambda x: (
            x["percent"],
            x["rating"],
            x["ratings_count"]
        ),
        reverse=True
    )

    return results

# 5. HTML И CSS 

PAGE = """
<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>BookExpert — подбор книг</title>

<style>

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    background: #f3f5f9;
    color: #263247;
    font-family: Arial, sans-serif;
}

header {
    background: #243b64;
    color: white;
    padding: 22px 7%;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 15px;
}

.logo {
    font-size: 24px;
    font-weight: bold;
}

nav a {
    color: white;
    text-decoration: none;
    margin-left: 22px;
    font-size: 15px;
}

nav a:hover {
    text-decoration: underline;
}

.container {
    max-width: 1250px;
    margin: 35px auto;
    padding: 0 20px;
}

.card {
    background: white;
    padding: 28px;
    border-radius: 14px;
    box-shadow: 0 4px 18px rgba(0,0,0,0.06);
    margin-bottom: 25px;
}

h1 {
    margin-top: 0;
    font-size: 28px;
}

h2 {
    font-size: 21px;
    margin-top: 0;
}

.subtitle {
    color: #718096;
    margin-bottom: 25px;
}

label {
    display: block;
    font-weight: bold;
    margin: 18px 0 9px;
}

input[type="text"],
input[type="number"],
select {
    width: 100%;
    padding: 12px;
    border: 1px solid #d5dce7;
    border-radius: 7px;
    font-size: 15px;
    background: white;
}

.genre-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 10px;
    margin-top: 12px;
}

.genre-option {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 10px;
    background: #f5f7fb;
    border-radius: 7px;
    font-weight: normal;
    margin: 0;
}

.genre-option input {
    accent-color: #2879d0;
    width: 17px;
    height: 17px;
}

.filters {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 15px;
}

button, .button {
    display: inline-block;
    border: none;
    border-radius: 7px;
    padding: 13px 23px;
    background: #2879d0;
    color: white;
    font-size: 15px;
    cursor: pointer;
    text-decoration: none;
    margin-top: 22px;
}

button:hover, .button:hover {
    background: #1c60ad;
}

.secondary {
    background: #e5e9f0;
    color: #334155;
}

.secondary:hover {
    background: #d5dce7;
}

.book-list {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
    gap: 20px;
}

.book {
    background: white;
    border-radius: 12px;
    padding: 17px;
    box-shadow: 0 3px 14px rgba(0,0,0,0.05);
    display: flex;
    gap: 15px;
}

.book img {
    width: 105px;
    height: 155px;
    object-fit: cover;
    border-radius: 5px;
    background: #e5e9f0;
}

.book-info {
    min-width: 0;
}

.book-info h3 {
    margin: 0 0 8px;
    font-size: 17px;
}

.author {
    color: #718096;
    font-size: 14px;
}

.meta {
    font-size: 13px;
    color: #64748b;
    margin: 9px 0;
}

.score {
    font-size: 22px;
    font-weight: bold;
    color: #2879d0;
    margin-top: 10px;
}
.degree {
    display: inline-block;
    padding: 5px 9px;
    border-radius: 5px;
    font-size: 12px;
    font-weight: bold;
}

.high {
    color: #18794e;
    background: #d9f5e7;
}

.medium {
    color: #a45b00;
    background: #fff0d5;
}

.low {
    color: #b42318;
    background: #fee4e2;
}

.explanation {
    font-size: 13px;
    color: #596579;
    line-height: 1.5;
    margin-top: 10px;
}

.description {
    color: #64748b;
    line-height: 1.5;
    font-size: 14px;
    margin-top: 10px;
}

table {
    width: 100%;
    border-collapse: collapse;
    background: white;
}

th, td {
    padding: 13px;
    border-bottom: 1px solid #e5e9f0;
    text-align: left;
}

th {
    background: #edf1f7;
}

.notice {
    padding: 17px;
    background: #edf5ff;
    color: #24558a;
    border-radius: 8px;
    margin-bottom: 20px;
}

.empty {
    text-align: center;
    padding: 45px;
    color: #718096;
    background: white;
    border-radius: 10px;
}

footer {
    text-align: center;
    color: #8792a5;
    padding: 30px;
    font-size: 13px;
}

@media(max-width: 600px) {
    header {
        padding: 18px;
    }

    nav a {
        margin-left: 0;
        margin-right: 12px;
    }

    .card {
        padding: 18px;
    }

    .book {
        flex-direction: column;
    }
}

@media print {
    header, footer, .no-print {
        display: none;
    }

    body {
        background: white;
    }

    .book {
        break-inside: avoid;
    }
}

</style>
</head>

<body>

<header>
    <div class="logo">BookExpert</div>

    <nav>
        <a href="/">Подбор книг</a>
        <a href="/knowledge">База знаний</a>
    </nav>
</header>

<div class="container">

{% if page == "home" %}

<div class="card">

    <h1>Подбор книг по интересам</h1>

    <div class="subtitle">
        Экспертная система анализирует ваши предпочтения
        и формирует список подходящих книг.
    </div>

    {% if error %}
    <div class="empty">{{ error }}</div>
    {% endif %}

    <form method="POST" action="/recommend">

        <label>Выберите интересующие жанры:</label>

        <div class="genre-grid">

        {% for genre in genres %}

            <label class="genre-option">
                <input type="checkbox"
                       name="genres"
                       value="{{ genre }}"
                       {% if genre in selected %}checked{% endif %}>
                {{ genre }}
            </label>

        {% endfor %}

        </div>

        <label>Предпочитаемый автор (необязательно):</label>

        <input type="text"
               name="author"
               value="{{ form_data.author if form_data else '' }}"
               placeholder="Например, J. K. Rowling">

        <label>Дополнительные параметры:</label>

        <div class="filters">

            <div>
                <label>Год от:</label>
                <input type="number" name="min_year" min="0"
                       value="{{ form_data.min_year if form_data else '' }}"
                       placeholder="Например, 1950">
            </div>

            <div>
                <label>Год до:</label>
                <input type="number" name="max_year" min="0"
                       value="{{ form_data.max_year if form_data else '' }}"
                       placeholder="Например, 2020">
            </div>

            <div>
                <label>Минимум страниц:</label>
                <input type="number" name="min_pages" min="0"
                       value="{{ form_data.min_pages if form_data else '' }}"
                       placeholder="Не задано">
            </div>

            <div>
                <label>Максимум страниц:</label>
                <input type="number" name="max_pages" min="0"
                       value="{{ form_data.max_pages if form_data else '' }}"
                       placeholder="Не задано">
            </div>

        </div>

        <button type="submit">Подобрать книги</button>

        <a href="/" class="button secondary">Очистить</a>

    </form>

</div>

<div class="notice">
    В базе знаний содержится {{ total_books }} книг.
    Для подбора выберите один или несколько жанров.
</div>

{% elif page == "results" %}

<div class="card">

    <h1>Результаты подбора</h1>

    <p class="subtitle">
        Найдено подходящих книг: {{ results|length }}.
        Результаты отсортированы по степени соответствия.
    </p>

    <div class="notice">
        Выбранные интересы: {{ selected|join(", ") }}
    </div>
    <div class="no-print">
        <button onclick="window.print()">Печать результатов</button>

        <form method="POST" action="/export" style="display:inline;">
            <input type="hidden" name="payload"
                   value="{{ export_data|e }}">
            <button type="submit" class="secondary">
                Экспорт JSON
            </button>
        </form>
    </div>

</div>

{% if results %}

<div class="book-list">

{% for book in results %}

<div class="book">

    {% if book.cover %}
        <img src="{{ book.cover }}" alt="Обложка книги"
             onerror="this.style.display='none'">
    {% else %}
        <div style="width:105px;height:155px;background:#e5e9f0;"></div>
    {% endif %}

    <div class="book-info">

        <h3>{{ book.title }}</h3>

        <div class="author">{{ book.authors }}</div>

        <div class="meta">
            {% if book.year %}Год: {{ book.year }}{% endif %}
            {% if book.pages %} · {{ book.pages }} стр.{% endif %}
        </div>

        <div class="meta">
            Рейтинг: {{ book.rating }} / 5
        </div>

        <div class="score">{{ book.percent }}%</div>

        <span class="degree
            {% if book.degree == 'Высокое' %}high
            {% elif book.degree == 'Среднее' %}medium
            {% else %}low{% endif %}">
            {{ book.degree }} соответствие
        </span>

        <div class="explanation">
            {{ book.explanation }}
        </div>

        <div class="description">
            {{ book.description[:350] }}
        </div>

    </div>

</div>

{% endfor %}

</div>

{% else %}

<div class="empty">
    По заданным параметрам книги не найдены.
    Попробуйте выбрать другие жанры или изменить фильтры.
</div>

{% endif %}

<div class="card">
    <a href="/" class="button">Вернуться к подбору</a>
</div>

{% elif page == "knowledge" %}

<div class="card">

    <h1>База знаний</h1>

    <p class="subtitle">
        Сведения о книгах, используемые экспертной системой.
    </p>

    <div class="notice">
        Всего записей в базе знаний: {{ total_books }}.
        {% if query %} Найдено по запросу: {{ books|length }}.{% endif %}
    </div>

    <form method="GET" action="/knowledge">

        <label>Поиск книги или автора:</label>

        <input type="text" name="q"
               value="{{ query }}"
               placeholder="Введите название или автора">

        <button type="submit">Найти</button>

    </form>

</div>

<div class="card" style="overflow-x:auto;">

<table>

<thead>
<tr>
    <th>Название</th>
    <th>Автор</th>
    <th>Год</th>
    <th>Жанры</th>
    <th>Рейтинг</th>
</tr>
</thead>

<tbody>

{% for book in books %}

<tr>
    <td>{{ book.title }}</td>
    <td>{{ book.authors }}</td>
    <td>{{ book.year or "—" }}</td>
    <td>{{ book.genres[:4]|join(", ") }}</td>
    <td>{{ book.rating }}</td>
</tr>
{% else %}
<tr>
    <td colspan="5">По запросу ничего не найдено.</td>
</tr>
{% endfor %}

</tbody>
</table>

</div>

{% endif %}

</div>

<footer>
    BookExpert — экспертная система подбора книг
    по интересам пользователя.
</footer>

</body>
</html>
"""
 
# 6. ГЛАВНАЯ СТРАНИЦА
 
@app.route("/")
def index():

    return render_template_string(
        PAGE,
        page="home",
        genres=ALL_GENRES,
        selected=[],
        total_books=len(BOOKS),
        error=None,
        form_data=None
    )
 
# 7. ПОДБОР КНИГ

@app.route("/recommend", methods=["POST"])
def recommend():

    selected = request.form.getlist("genres")

    author = request.form.get("author", "").strip()

    min_year = int(safe_number(request.form.get("min_year"), 0))
    max_year = int(safe_number(request.form.get("max_year"), 0))

    min_pages = int(safe_number(request.form.get("min_pages"), 0))
    max_pages = int(safe_number(request.form.get("max_pages"), 0))

    if not selected:

        return render_template_string(
            PAGE,
            page="home",
            genres=ALL_GENRES,
            selected=[],
            total_books=len(BOOKS),
            error="Выберите хотя бы один жанр для подбора книг.",
            form_data={
                "author": author,
                "min_year": request.form.get("min_year", ""),
                "max_year": request.form.get("max_year", ""),
                "min_pages": request.form.get("min_pages", ""),
                "max_pages": request.form.get("max_pages", "")
            }
        )

    if min_year and max_year and min_year > max_year:
        min_year, max_year = max_year, min_year

    if min_pages and max_pages and min_pages > max_pages:
        min_pages, max_pages = max_pages, min_pages

    results = recommend_books(
        selected,
        author,
        min_year,
        max_year,
        min_pages,
        max_pages
    )

    # Перед экспортом удаляем потенциально большие поля.
    export_data = json.dumps(
        [
            {
                "title": b["title"],
                "author": b["authors"],
                "year": b["year"],
                "pages": b["pages"],
                "genres": b["genres"],
                "rating": b["rating"],
                "percent": b["percent"],
                "degree": b["degree"],
                "explanation": b["explanation"]
            }

            for b in results
        ],
        ensure_ascii=False
    )

    return render_template_string(
        PAGE,
        page="results",
        results=results[:50],
        selected=selected,
        export_data=export_data
    )
 
# 8. ПРОСМОТР БАЗЫ ЗНАНИЙ

@app.route("/knowledge")
def knowledge():

    query = request.args.get("q", "").lower().strip()

    filtered = BOOKS

    if query:
        filtered = [
            b for b in BOOKS
            if query in b["title"].lower()
            or query in b["authors"].lower()
        ]

    return render_template_string(
        PAGE,
        page="knowledge",
        books=filtered[:100],
        total_books=len(BOOKS),
        query=query
    )

# 9. ЭКСПОРТ РЕЗУЛЬТАТОВ В JSON
 
@app.route("/export", methods=["POST"])
def export():

    payload = request.form.get("payload", "[]")

    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        data = []

    content = json.dumps(
        data,
        ensure_ascii=False,
        indent=4
    )

    file = BytesIO(content.encode("utf-8"))

    return send_file(
        file,
        mimetype="application/json",
        as_attachment=True,
        download_name="book_recommendations.json"
    )
 
# 10. REST API
 
@app.route("/api/recommend", methods=["POST"])
def api_recommend():
    data = request.get_json(silent=True) or {}

    selected = data.get("genres", [])

    if not isinstance(selected, list) or not selected:
        return jsonify({
            "error": "Необходимо передать список жанров."
        }), 400

    results = recommend_books(
        selected,
        data.get("author", ""),
        safe_number(data.get("min_year")),
        safe_number(data.get("max_year")),
        safe_number(data.get("min_pages")),
        safe_number(data.get("max_pages"))
    )
    return jsonify({
        "count": len(results),
        "results": [
            {
                "title": b["title"],
                "author": b["authors"],
                "year": b["year"],
                "percent": b["percent"],
                "degree": b["degree"],
                "matched_interests": b["matched"],
                "explanation": b["explanation"]
            }
            for b in results[:50]
        ]
    })
 
# 11. ЗАПУСК ПРИЛОЖЕНИЯ
 
if __name__ == "__main__":

    print(" BOOKEXPERT — ЭКСПЕРТНАЯ СИСТЕМА")
    print("Книг в базе знаний:", len(BOOKS))
    print("Доступно жанров:", len(ALL_GENRES))
    print("Адрес приложения: http://127.0.0.1:5000")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )