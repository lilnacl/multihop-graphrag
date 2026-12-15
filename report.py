"""Rebuild the illustrated research note from results/*.csv."""

from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from assets import OUT
from charts import AMBER, NAVY, TEAL, draw, matplotlib, read

W, H = 595, 842
M = 43
R = W - M
GRAY = "#50667A"
LINE = "#DAE3EB"
MINT = "#E2F5EF"
LIGHT = "#F0F4F8"
for font, suffix in [("D", ""), ("B", "-Bold")]:
    pdfmetrics.registerFont(
        TTFont(
            font,
            str(
                Path(matplotlib.get_data_path())
                / "fonts"
                / "ttf"
                / f"DejaVuSans{suffix}.ttf"
            ),
        )
    )


def box(x, y, w, h, color, r=6):
    c.setFillColor(HexColor(color))
    c.roundRect(x, H - y - h, w, h, r, fill=1, stroke=0)


def text(x, y, s, size=10, color=NAVY, bold=False, right=False):
    c.setFont("B" if bold else "D", size)
    c.setFillColor(HexColor(color))
    (c.drawRightString if right else c.drawString)(x, H - y, str(s))


def line(x, y, x2, y2, color=LINE, lw=1):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(lw)
    c.line(x, H - y, x2, H - y2)


def para(y, s, x=M, w=509, size=10.4, color=GRAY):
    for row in simpleSplit(s, "D", size, w):
        text(x, y, row, size, color)
        y += size * 1.52
    return y


def head(n, section, title):
    text(M, 39, "MULTIHOP    /    GRAPH RAG", 9, TEAL, True)
    text(R, 39, section.upper(), 9, GRAY, True, True)
    line(M, 54, R, 54)
    text(M, 96, title, 23, NAVY, True)
    line(M, 794, R, 794)
    text(M, 814, "MultiHopRAG   /   609 статей   /   2 556 вопросов", 8.4, GRAY)
    text(R, 814, f"{n:02d}   /   06", 8.4, TEAL, True, True)


def title(y, s):
    text(M, y, s, 14, NAVY, True)


def table(y, heads, widths, rows, highlight=(), dy=25):
    assert sum(widths) == 509
    for i, values in enumerate([heads] + rows):
        hi = values[0] in highlight
        if not i or hi:
            box(M, y, 509, dy, NAVY if not i else MINT, 3)
        else:
            line(M, y + dy, R, y + dy)
        x = M
        for j, (s, w) in enumerate(zip(values, widths)):
            size = 9 if i else 8.6
            assert (
                pdfmetrics.stringWidth(s, "B" if hi or not i else "D", size) < w - 8
            ), (s, w)
            text(
                x + w - 7 if j else x + 8,
                y + dy * 0.65,
                s,
                size,
                "#FFFFFF" if not i else TEAL if hi else NAVY,
                hi or not i,
                j != 0,
            )
            x += w
        y += dy


def note(y, h, heading, body):
    box(M, y, 509, h, MINT)
    text(M + 14, y + 21, heading, 11, TEAL, True)
    end = para(y + 40, body, M + 14, 480, 9.7, NAVY)
    assert end < y + h + 8, (heading, end, y + h)


def num(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def pct(x, d=1):
    return num(100 * x, d) + "%"


def figure(y, key):
    c.drawImage(
        str(OUT / (key + ".png")),
        M - 5,
        H - y - 230,
        519,
        230,
        preserveAspectRatio=True,
    )


def cards(y, items):
    for j, (value, cap) in enumerate(items):
        x = M + j * 173
        box(x, y, 163, 70, LIGHT)
        text(x + 12, y + 30, value, 20, TEAL, True)
        text(x + 12, y + 51, cap, 9, GRAY)


def report():
    global c
    draw()
    c = Canvas(str(OUT / "report.pdf"), pagesize=(W, H), invariant=True)
    c.setTitle("GraphRAG на MultiHopRAG • поиск и бюджет контекста")
    c.setAuthor("lilnacl")
    metrics = {(r["method"], r["k"]): r for r in read("metrics.csv")}
    main = metrics["Full stop", 5]
    baseline = metrics["BGE chunk", 5]
    head(1, "Итоги эксперимента", "GraphRAG на новостном корпусе")
    para(
        124,
        "При пяти статьях в выдаче гибридный поиск находит на 20,11 п. п. больше эталонных источников, чем векторный поиск BGE. Ранний отказ и отбор предложений сокращают средний промпт с 957 до 283 токенов.",
    )
    cards(
        183,
        [
            (pct(main["recall"], 2), "Recall@5  /  Full stop"),
            (num(main["mrr"], 3), "MRR@5  /  Full stop"),
            (pct(1 - main["prompt"] / baseline["prompt"]), "экономия промпта"),
        ],
    )
    title(288, "Граница Парето по полноте поиска")
    figure(302, "recall")
    para(
        548,
        "Измерено 105 конфигураций при k ∈ {1, 2, 3, 5, 10}. На границе Парето нельзя увеличить полноту без роста бюджета или уменьшить бюджет без потери полноты. Линия соединяет измеренные варианты. Ось X учитывает только промпт.",
        size=9.6,
    )
    table(
        601,
        ["Режим", "Лимит k", "Recall", "Все статьи", "Промпт", "BGE"],
        [123, 63, 76, 88, 84, 75],
        [
            [
                m,
                str(k),
                pct(r["recall"], 2),
                pct(r["all"]),
                num(r["prompt"]),
                num(r["encoder"]),
            ]
            for m, k in [
                ("Lite stop", 5),
                ("Full auto", 10),
                ("Full wide", 10),
                ("Full stop", 10),
            ]
            for r in [metrics[m, k]]
        ],
        ["Full wide"],
        23,
    )
    para(
        738,
        "При лимите в 10 статей Full wide сокращает средний промпт с 498 до 322 токенов относительно Full stop. Полнота снижается с 95,20% до 91,61%. У Lite stop при k = 5 полнота составляет 87,22% без запуска BGE.",
        size=9.6,
    )
    c.showPage()
    head(2, "Индекс и поиск", "Структура графа знаний")
    para(
        123,
        "Граф построен только по корпусу. Название, URL и номер статьи сохраняются в узле. У каждого ребра есть тип, у упоминания — вес. Полный граф доступен в формате GraphML, разреженная матрица ускоряет поиск.",
    )
    cards(
        178,
        [
            ("9 339", "узлов шести типов"),
            ("17 842", "направленные связи"),
            ("0", "токенов LLM на граф"),
        ],
    )
    title(280, "Две публикации об одной распродаже")
    box(M, 297, 509, 155, LIGHT)
    for y, doc, pub, date in [
        (315, "Статья 90", "The Verge", "23.11.2023"),
        (394, "Статья 91", "Engadget", "27.11.2023"),
    ]:
        line(151, y + 19, 248, y + 19, GRAY)
        line(333, y + 19, 430, 374, TEAL, 1.5)
        text(158, y + 13, "PUBLISHED_BY", 7.4, GRAY, True)
        box(56, y, 96, 39, "#FFFFFF")
        text(64, y + 16, pub, 10, NAVY, True)
        text(64, y + 30, date, 8, GRAY)
        box(244, y, 91, 39, NAVY)
        text(254, y + 24, doc, 10, "#FFFFFF", True)
    box(421, 354, 119, 40, MINT)
    text(443, 378, "Black Friday", 10, TEAL, True)
    text(347, 326, "MENTIONS", 7.5, TEAL, True)
    text(347, 429, "MENTIONS", 7.5, TEAL, True)
    para(
        472,
        "Подграф вопроса № 69. Обе статьи упоминают Black Friday и Amazon. Даты показаны рядом с изданиями для удобства. В графе каждая дата привязана к самой статье.",
        size=9.7,
    )
    title(525, "Как сигнал переходит между статьями")
    para(
        550,
        "1. Из метаданных получены 49 изданий, 61 дата, 298 авторов и 6 категорий. Из заголовков и текстов выделены 8 316 кандидатов в сущности. Повторные написания объединяются после нормализации регистра и пунктуации.",
    )
    para(
        612,
        "2. Начальный рейтинг объединяет BM25 по словам, парам слов, заголовку и лучшему предложению. Издатель и дата из вопроса увеличивают вес подходящих статей. Восемь лидеров передают сигнал через общие сущности.",
    )
    para(
        674,
        "3. Вес ребра равен log(1 + частота) × IDF. После L2-нормировки произведение матрицы на её транспонированную версию даёт связи статей через сущности. Диагональ обнулена. Редкие общие имена получают больший вес.",
    )
    para(
        741,
        "Ограничение эвристики — ложные имена и пропущенные синонимы. Совместное упоминание не устанавливает причинную связь между событиями.",
        size=9.6,
        color=AMBER,
    )
    c.showPage()
    head(3, "Сравнение и абляции", "Вклад графа при k = 5")
    para(
        123,
        "Для всех методов совпадают корпус и вопросы. Первые шесть строк не используют разметку для обучения. Остальные ранжируют статьи с помощью градиентного бустинга. Расход приведён в токенах на вопрос.",
    )
    names = [
        "BGE chunk",
        "BGE",
        "BM25",
        "RRF",
        "Graph",
        "Hybrid",
        "Text",
        "Meta",
        "Lite",
        "Full",
        "Lite stop",
        "Full stop",
    ]
    table(
        180,
        ["Метод", "Recall", "Hit", "MRR", "Все статьи", "Промпт", "BGE"],
        [99, 65, 57, 59, 86, 80, 63],
        [
            [
                name,
                pct(r["recall"], 2),
                pct(r["hit"]),
                num(r["mrr"], 3),
                pct(r["all"]),
                num(r["prompt"]),
                num(r["encoder"]),
            ]
            for name in names
            for r in [metrics[name, 5]]
        ],
        ["Full stop", "Hybrid"],
        23,
    )
    para(
        501,
        "BGE chunk передаёт лучшее окно целиком. BGE сохраняет тот же порядок статей и выбирает предложение. RRF объединяет ранги BM25 и BGE. Graph использует только связи. Hybrid складывает лексический, графовый и векторный сигналы.",
        size=9.7,
    )
    title(565, "Вклад признаков в Recall@5")
    contrasts = read("bootstrap.csv")
    table(
        582,
        ["Сравнение", "Разница, п. п.", "95% интервал, п. п."],
        [211, 128, 170],
        [
            [
                r["left"] + "  −  " + r["right"],
                num(r["delta"] * 100, 2),
                num(r["low"] * 100, 2) + "  …  " + num(r["high"] * 100, 2),
            ]
            for r in [contrasts[j] for j in [2, 1, 4]]
        ],
        dy=22,
    )
    para(
        692,
        "Text использует текст и BGE. Meta добавляет метаданные и сравнение статей внутри издания. Full добавляет сущности и обход. Интервал для разницы Full и Lite включает ноль. Надёжного выигрыша от BGE поверх графа не видно.",
        size=9.8,
    )
    para(
        751,
        "Парный бутстрэп по 974 группам одинаковых наборов URL, 3 000 повторов. Интервалы описывают разброс по вопросам при фиксированных прогнозах.",
        size=9.3,
    )
    c.showPage()
    head(4, "Бюджет контекста", "Сохранение фактов при сжатии")
    para(
        123,
        "После выбора источников BM25 ранжирует предложения внутри каждого текста. Проверяем, какая доля эталонных фактов дословно входит в контекст нужной статьи после нормализации регистра и пробелов.",
    )
    figure(172, "fact")
    table(
        415,
        ["Контекст при k = 5", "Recall", "Факты", "Промпт", "BGE"],
        [179, 74, 80, 91, 85],
        [
            [
                m,
                pct(r["recall"], 2),
                pct(r["fact"], 2),
                num(r["prompt"]),
                num(r["encoder"]),
            ]
            for m in ["BGE chunk", "Full stop", "Full 3", "Full adaptive"]
            for r in [metrics[m, 5]]
        ],
        ["Full adaptive"],
        24,
    )
    para(
        558,
        "Full adaptive оставляет от одного до трёх предложений в зависимости от оценки статьи и снижает вес обрывков. При тех же пяти статьях экономия относительно Full 3 составляет 21,4%. Покрытие фактов выросло на 0,68 п. п.",
        size=10,
    )
    title(625, "Из чего складывается стоимость")
    para(
        649,
        "Тексты статей занимают 1 394 467 токенов cl100k_base. Векторный индекс BGE обработал 1 943 574 входных токена WordPiece в 9 862 окнах, включая заголовки и перекрытия, без padding. Вариант Lite при поиске не вызывает энкодер.",
        size=9.9,
    )
    note(
        706,
        73,
        "Генерация не запускалась",
        "Промпт измерен перед предполагаемой отправкой. В него входят инструкция, вопрос, ID, источник, дата и текст. Вызовов генеративной модели и оплаченных токенов нет.",
    )
    c.showPage()
    head(5, "Протокол и ограничения", "Методика оценки")
    para(
        122,
        "Пять блоков со стратификацией по типу вопроса, seed 42. Каждая оценка получена вне обучающего блока. Одинаковые наборы эталонных URL всегда находятся в одном блоке. Разные наборы могут иметь общие статьи. Корпус един для всех методов.",
    )
    title(197, "Full stop по типам вопросов")
    rows = [
        r for r in read("by_type.csv") if r["method"] == "Full stop" and r["positive"]
    ]
    table(
        215,
        ["Тип", "Вопросов", "Recall@5", "Hit@5", "MRR@5", "Все статьи"],
        [129, 81, 75, 67, 71, 86],
        [
            [
                r["type"],
                str(int(r["n"])),
                pct(r["recall"], 2),
                pct(r["hit"]),
                num(r["mrr"], 3),
                pct(r["all"]),
            ]
            for r in rows
        ],
        dy=25,
    )
    para(
        339,
        "В 2 255 вопросах есть 6 084 факта и 5 908 уникальных пар вопрос–статья. Recall — доля найденных эталонных URL, Hit — наличие хотя бы одного, MRR — обратный ранг первого попадания, «Все статьи» — доля полных комплектов. При промахе MRR равен нулю. Усреднение по вопросам.",
        size=10,
    )
    title(429, "Когда система отказывается от ответа")
    para(
        454,
        "Логистическая регрессия использует TF-IDF вопроса и признаки лексического покрытия. При P(null) ≥ 0,60 система пропускает BGE и сборку промпта. Из 301 вопроса без ответа распознано 297. Четыре пропущены, один содержательный вопрос отклонён ошибочно. Precision 99,66%, Recall 98,67%, F1 99,17%.",
    )
    para(
        536,
        "Вопросы без эталонных URL исключены из метрик ранжирования и включены в средний бюджет. Ошибочный отказ на содержательном вопросе даёт ноль. Формулировки null в датасете шаблонны, поэтому перенос на живые вопросы требует отдельной проверки.",
        size=9.9,
    )
    note(
        597,
        92,
        "Ошибка поиска  /  вопрос № 19",
        "В вопросе о подписках на трансляции и фильмы поиск нашёл спортивную статью № 275 и потерял материал Polygon № 327. Hit@5 равен 1, но Recall@5 равен 0,5. Для сравнения двух источников такой выдачи недостаточно.",
    )
    title(722, "Данные и воспроизведение")
    para(
        744,
        "Tang & Yang, MultiHop-RAG (COLM 2024)   ·   yixuantt/MultiHopRAG   ·   ODC-By\nBAAI/bge-small-en-v1.5   ·   Версии, команды и результаты по вопросам доступны в github.com/lilnacl/multihop-graphrag.",
        size=9.3,
    )
    c.showPage()
    head(6, "Дополнительные проверки", "Проверка фактов и устойчивости")
    para(
        123,
        "Авторы MultiHop-RAG ищут эталонную фразу в тексте каждого фрагмента. Реализация в evidence.py повторяет эти правила. Один фрагмент соответствует одной статье. Hit фиксирует хотя бы одно совпадение, MRR учитывает позицию первого.",
    )
    title(193, "Совпадение фактов по правилам MultiHop-RAG")
    ev = {r["method"]: r for r in read("evidence.csv")}
    table(
        211,
        ["Режим", "Hits@4", "Hits@10", "MRR@10", "Промпт при k = 10"],
        [129, 77, 79, 85, 139],
        [
            [
                m,
                pct(ev[m]["hits4"], 2),
                pct(ev[m]["hits10"], 2),
                num(ev[m]["mrr10"], 3),
                num(metrics[m, 10]["prompt"]),
            ]
            for m in [
                "BGE chunk",
                "BM25",
                "Full stop",
                "Full 3",
                "Full adaptive",
                "Full filtered 3",
            ]
        ],
        ["Full adaptive"],
        22,
    )
    para(
        387,
        "Full filtered 3 сохраняет до трёх предложений из каждой статьи. Здесь он лидирует по Hits@10. Full adaptive экономит 37,1% промпта по сравнению с Full 3 при k = 10. У всех трёх режимов одинаковый Recall@10 по статьям — 95,20%.",
        size=9.8,
    )
    title(455, "Если эталонные статьи исключить из обучения")
    para(
        479,
        "Для каждого блока удаляем из обучения пары с его эталонными статьями и все вопросы, ссылающиеся на них. Остаётся 590–648 обучающих вопросов. Индекс по-прежнему содержит все 609 статей. Сравниваем ранжирование без отказов.",
        size=9.8,
    )
    strict = {r["method"]: r for r in read("audit.csv") if r["fold"] == "all"}
    table(
        529,
        ["Режим", "Recall@5 исходный", "Recall@5 строгий", "Все статьи, строгий"],
        [104, 140, 126, 139],
        [
            [
                m,
                pct(metrics[m, 5]["recall"], 2),
                pct(strict[m]["recall5"], 2),
                pct(strict[m]["all5"], 2),
            ]
            for m in ["Text", "Meta", "Lite", "Full"]
        ],
        dy=22,
    )
    note(
        659,
        92,
        "Выигрыш графа зависит от разбиения",
        "В основной проверке Full опережает Meta на 1,22 п. п. В строгой разница −0,18 п. п., 95% интервал от −0,64 до +0,30. Здесь не видно устойчивой прибавки от обхода сверх метаданных. Изменился и размер обучающей выборки.",
    )
    para(
        775,
        "Исходный алгоритм оценки — yixuantt/MultiHop-RAG, retrieval_evaluate.py. Подробности в README.",
        size=8.6,
    )
    c.save()


if __name__ == "__main__":
    report()
