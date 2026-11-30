"""Synthetic structured-output prompts (JSON / YAML / CSV / SQL / tables / function calls), zh + en, for drafter KD.
    python struct_prompts.py <out.jsonl>   env N (default 3000) I0 (first row id, default 100000)
The speed bench's exact JSON prompt is excluded."""
import json, os, random, sys
out = sys.argv[1]; N = int(os.environ.get("N", "3000")); I0 = int(os.environ.get("I0", "100000"))
rng = random.Random(1)
BENCH = "Return only JSON: an array of 8 objects for fictional employees with fields id, name, department, salary, start_date."
ENT = {  # entity: (en name, zh name, fields)
    "employee": ("employees", "员工", ["id", "name", "department", "salary", "start_date", "email", "manager_id", "level"]),
    "product": ("products", "商品", ["sku", "name", "category", "price", "stock", "rating", "tags", "weight_kg"]),
    "book": ("books", "图书", ["isbn", "title", "author", "year", "genre", "pages", "publisher", "price"]),
    "movie": ("movies", "电影", ["id", "title", "director", "year", "genres", "runtime_min", "rating", "box_office"]),
    "city": ("cities", "城市", ["name", "country", "population", "area_km2", "timezone", "latitude", "longitude"]),
    "student": ("students", "学生", ["student_id", "name", "grade", "major", "gpa", "courses", "enrolled"]),
    "order": ("orders", "订单", ["order_id", "customer", "items", "total", "currency", "status", "created_at"]),
    "server": ("servers", "服务器", ["hostname", "ip", "region", "cpu_cores", "memory_gb", "os", "status", "uptime_days"]),
    "recipe": ("recipes", "菜谱", ["name", "cuisine", "ingredients", "steps", "prep_minutes", "servings", "calories"]),
    "event": ("events", "活动", ["event_id", "title", "date", "location", "capacity", "price", "speakers"]),
    "sensor": ("sensor readings", "传感器读数", ["sensor_id", "timestamp", "temperature", "humidity", "battery", "location"]),
    "song": ("songs", "歌曲", ["id", "title", "artist", "album", "duration_sec", "genre", "release_year"]),
    "flight": ("flights", "航班", ["flight_no", "airline", "origin", "destination", "departure", "arrival", "status", "gate"]),
    "hotel": ("hotels", "酒店", ["id", "name", "city", "stars", "price_per_night", "amenities", "rating"]),
    "car": ("cars", "汽车", ["vin", "make", "model", "year", "mileage", "color", "price", "fuel_type"]),
    "course": ("courses", "课程", ["code", "title", "instructor", "credits", "schedule", "capacity", "prerequisites"]),
    "invoice": ("invoices", "发票", ["invoice_no", "client", "line_items", "subtotal", "tax", "total", "due_date"]),
    "task": ("tasks", "任务", ["id", "title", "assignee", "priority", "status", "due", "labels", "estimate_hours"]),
    "user": ("user accounts", "用户账号", ["user_id", "username", "email", "created_at", "roles", "last_login", "active"]),
    "transaction": ("bank transactions", "银行交易", ["txn_id", "account", "amount", "currency", "type", "timestamp", "merchant"]),
    "patient": ("clinic appointments", "门诊预约", ["appointment_id", "patient", "doctor", "department", "time", "notes"]),
    "repo": ("GitHub repositories", "代码仓库", ["name", "owner", "stars", "forks", "language", "license", "topics"]),
}
APPS = ["a todo app", "an online store", "a blog platform", "a weather service", "a chat app", "a library system",
        "a fitness tracker", "a ride-sharing app", "a CI pipeline", "a home automation hub"]
APPS_ZH = ["待办事项应用", "电商网站", "博客平台", "天气服务", "聊天应用", "图书馆系统", "健身记录应用", "打车软件", "持续集成流水线", "智能家居中枢"]


def fs(fields):
    k = rng.randint(3, min(7, len(fields))); return rng.sample(fields, k)


def en(e, n, f):
    nm = ENT[e][0]; F = ", ".join(f)
    return rng.choice([
        f"Return only JSON: an array of {n} objects for fictional {nm} with fields {F}.",
        f"Generate a JSON array with {n} sample {nm}. Each object must have the keys: {F}. Output JSON only, no explanation.",
        f"Create realistic mock data: {n} {nm} as a JSON list. Fields: {F}.",
        f"Output {n} fictional {nm} in JSON Lines format (one JSON object per line) with fields {F}.",
        f"Write a JSON Schema (draft 2020-12) for an object representing one of the {nm} with properties {F}, then give one valid example.",
        f"Produce a CSV with a header row and {n} rows of fictional {nm}. Columns: {F}.",
        f"Make a Markdown table of {n} fictional {nm} with columns {F}.",
        f"Write SQL: CREATE TABLE for {nm} with columns {F} (pick sensible types), then INSERT {n} rows of sample data.",
        f"Write a TypeScript interface for one of the {nm} with fields {F}, and a const array with {n} example values.",
        f"Return a YAML document listing {n} fictional {nm}, each with {F}.",
        f"Return a JSON object {{\"count\": ..., \"items\": [...]}} where items holds {n} fictional {nm} with fields {F}.",
        f"Write a Python list of dicts with {n} fictional {nm} (keys: {F}) and then json.dumps it with indent=2. Show only the resulting JSON.",
    ])


def zh(e, n, f):
    nm = ENT[e][1]; F = "、".join(f)
    return rng.choice([
        f"只返回 JSON：一个包含 {n} 个虚构{nm}对象的数组，字段为 {F}。",
        f"生成 {n} 条{nm}的示例数据，用 JSON 数组输出，每个对象包含字段：{F}。只输出 JSON，不要解释。",
        f"请以 JSON 格式给出 {n} 个{nm}的模拟数据，字段包括 {F}，字段值用中文。",
        f"用 YAML 格式列出 {n} 个虚构的{nm}，每项包含 {F}。",
        f"输出一个 CSV 表格（含表头），共 {n} 行虚构的{nm}数据，列为 {F}。",
        f"用 Markdown 表格展示 {n} 个虚构{nm}，列为 {F}。",
        f"写一条 SQL：为{nm}建表（字段 {F}，类型自行选择），再插入 {n} 行示例数据。",
        f"为“{nm}”写一个 JSON Schema，属性为 {F}，并给出一个符合该 Schema 的示例。",
        f"返回一个 JSON 对象，格式为 {{\"total\": 数量, \"data\": [...]}}，data 中包含 {n} 个{nm}，字段为 {F}。",
    ])


def misc():
    a = rng.randrange(len(APPS))
    return rng.choice([
        f"Design the REST API for {APPS[a]}: return a JSON object mapping each endpoint path to its method, request body and response example.",
        f"Write an OpenAPI 3 YAML spec with 3 endpoints for {APPS[a]}.",
        f"Write a docker-compose.yml for {APPS[a]} with an app service, a Postgres database and Redis.",
        f"Give a package.json for a Node.js project implementing {APPS[a]}, with scripts and 6 realistic dependencies.",
        f"Return a JSON config file for {APPS[a]} with nested sections for server, database, logging and feature_flags.",
        f"Write a GitHub Actions workflow YAML that tests and deploys {APPS[a]}.",
        f"Call a tool to look up data for {APPS[a]}: output only a JSON object {{\"name\": <function>, \"arguments\": {{...}}}}.",
        f"为{APPS_ZH[a]}设计 REST 接口，用 JSON 对象返回每个接口的路径、方法、请求体和响应示例。",
        f"给{APPS_ZH[a]}写一个 JSON 配置文件，包含 server、database、logging、feature_flags 等嵌套字段。",
        f"为{APPS_ZH[a]}写一个 docker-compose.yml，包含应用服务、Postgres 数据库和 Redis。",
        f"把下面这段描述整理成 JSON：{APPS_ZH[a]}有 3 个模块，分别负责用户、数据和通知，每个模块列出负责人、状态和下个版本日期（可虚构）。",
    ])


seen = set(); rows = []
while len(rows) < N:
    e = rng.choice(list(ENT)); n = rng.randint(3, 12); f = fs(ENT[e][2])
    r = rng.random()
    p = misc() if r < 0.2 else (zh(e, n, f) if r < 0.55 else en(e, n, f))
    if p == BENCH or p in seen:
        continue
    seen.add(p); rows.append(p)
with open(out, "w") as fo:
    for k, p in enumerate(rows):
        fo.write(json.dumps({"prompt": p, "src": "synthetic-struct", "group": "struct", "i": I0 + k}, ensure_ascii=False) + "\n")
print("STRUCT_DONE", len(rows))
