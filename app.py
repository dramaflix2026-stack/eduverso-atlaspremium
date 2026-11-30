import os
import io
import re
import json
import time
import hmac
import base64
import sqlite3
import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
import zipfile
from pathlib import Path
from datetime import datetime, timezone
from functools import wraps
import requests
from PIL import Image
import anatomy_mesh_render as mesh_render
from flask import Flask, request, jsonify, send_file, render_template, redirect, session, abort

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("SESSION_SECRET", ""),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("COOKIE_SECURE", "true").lower() == "true",
    MAX_CONTENT_LENGTH=8 * 1024 * 1024,
)
DATA = Path(os.environ.get("DATA_DIR", "/tmp/atlas-studio-data"))
DATA.mkdir(parents=True, exist_ok=True)
FILES = DATA / "images"
FILES.mkdir(parents=True, exist_ok=True)
DB = DATA / "studio.sqlite3"
LOCK = threading.Lock()
# Accept any number of user-requested scenes; bound only concurrent API calls.
PARALLEL_WORKERS = 4
GENERATION_POOL = ThreadPoolExecutor(max_workers=PARALLEL_WORKERS, thread_name_prefix='atlas-image')
PILOT_ID = 1
MANIFEST = json.loads((Path(__file__).parent / "atlas_manifest.json").read_text(encoding="utf-8"))
SPECS = {x["id"]:x for x in MANIFEST}
PILOT_IDS = {x["id"] for x in MANIFEST if x["pilot"]}
REPLACEMENT_VERSION = "replacement-v1"
REPLACEMENT_JOBS = {j["id"]: j for j in json.loads((Path(__file__).parent / "replacement_jobs.json").read_text(encoding="utf-8"))["jobs"]}
assert len(REPLACEMENT_JOBS) == 110 and set(REPLACEMENT_JOBS).issubset(SPECS)
assert len(SPECS)==276 and len(PILOT_IDS)==5
INDIVIDUAL_IDS = set(SPECS)
VARIANTS = [
    ("Vista geral", "Representação macroscópica completa do tema, uma única composição anatômica."),
    ("Detalhe anatômico", "Close-up de estruturas relevantes, sem setas nem destaques textuais."),
    ("Corte anatômico", "Corte ou plano anatômico educacional coerente, sem esquemas textuais."),
    ("Relações anatômicas", "Estrutura no contexto de seus órgãos ou tecidos adjacentes."),
]
TOPICS = {
    "Respiratório": ["Nariz", "Faringe", "Laringe", "Traqueia", "Brônquios", "Pulmões", "Alvéolos", "Diafragma"],
    "Digestório": ["Cavidade oral", "Esôfago", "Estômago", "Fígado", "Vesícula biliar", "Pâncreas", "Intestino delgado", "Intestino grosso"],
    "Urinário": ["Rins", "Néfrons", "Ureteres", "Bexiga", "Uretra", "Filtração", "Reabsorção", "Equilíbrio hídrico"],
    "Endócrino": ["Hipotálamo", "Hipófise", "Tireoide", "Paratireoides", "Suprarrenais", "Pâncreas", "Pineal", "Gônadas"],
    "Linfático e imunológico": ["Vasos linfáticos", "Linfonodos", "Baço", "Timo", "Medula óssea", "Células imunes", "Circulação linfática", "Resposta imune"],
    "Reprodutor": ["Anatomia feminina", "Útero", "Tubas uterinas", "Ovários", "Anatomia masculina", "Testículos", "Próstata", "Desenvolvimento inicial"],
    "Tegumentar": ["Epiderme", "Derme", "Hipoderme", "Pelos", "Unhas", "Glândulas", "Receptores", "Cicatrização"],
    "Órgãos dos sentidos": ["Olhos", "Retina", "Nervo óptico", "Visão", "Ouvido", "Cóclea", "Sistema vestibular", "Olfato e paladar"],
}
STYLE = (
    "Uma única ilustração anatômica tridimensional hiper-realista, apropriada para atlas médico universitário. "
    "Anatomia humana científica, morfologia plausível, proporções naturais e tecido detalhado. "
    "Fundo roxo profundo em suave degradê, paleta, iluminação e enquadramento consistentes. "
    "Estrutura principal isolada e centralizada, totalmente visível, sem cortes indesejados. "
    "NENHUM texto, NENHUMA letra, NENHUM número, NENHUMA etiqueta, NENHUMA legenda, "
    "NENHUMA seta, NENHUM círculo explicativo, NENHUMA marca d'água, NENHUM logotipo, "
    "NENHUMA colagem, NENHUMA grade ou múltiplos quadros. Apenas UMA composição anatômica."
)

def utcnow():
    return datetime.now(timezone.utc).isoformat()

def connection():
    db = sqlite3.connect(str(DB), timeout=30)
    db.row_factory = sqlite3.Row
    return db

def initialize():
    with connection() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS images (
            id INTEGER PRIMARY KEY, system TEXT NOT NULL, order_num INTEGER NOT NULL,
            topic TEXT NOT NULL, variant TEXT NOT NULL, description TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending', filename TEXT,
            last_error TEXT, generated_at TEXT, approved_at TEXT,
            prompt TEXT, model TEXT, quality TEXT
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT, image_id INTEGER NOT NULL,
            started_at TEXT NOT NULL, finished_at TEXT, status TEXT NOT NULL,
            model TEXT NOT NULL, quality TEXT NOT NULL, estimate_usd REAL NOT NULL,
            error TEXT
        )""")
        cols = {r[1] for r in db.execute("PRAGMA table_info(attempts)")}
        for name, kind in [("audit_json","TEXT"),("filename","TEXT"),("reference_sha","TEXT"),("generation_usage","TEXT"),("render_size","TEXT"),("prompt_version","TEXT"),("human_decision","TEXT"),("prompt_text","TEXT")]:
            if name not in cols:
                db.execute("ALTER TABLE attempts ADD COLUMN "+name+" "+kind)
        db.execute("""CREATE TABLE IF NOT EXISTS pilot_batches (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ids_json TEXT NOT NULL,
            status TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT,
            error TEXT
        )""")
        desired = []
        order_num = 4
        for label in ["Artérias", "Veias", "Tema a confirmar", "Tema a confirmar", "Tema a confirmar"]:
            for vi, (variant, desc) in enumerate(VARIANTS):
                desired.append(("Cardiovascular", order_num, label, variant, desc))
            order_num += 1
        for system, topics in TOPICS.items():
            for o, topic in enumerate(topics, 1):
                for variant, desc in VARIANTS:
                    desired.append((system, o, topic, variant, desc))
        assert len(desired) == 276
        for idx, (system, order, topic, variant, desc) in enumerate(desired, 1):
            status = "blocked" if topic == "Tema a confirmar" else "pending"
            db.execute("""INSERT OR IGNORE INTO images
                       (id,system,order_num,topic,variant,description,status)
                       VALUES(?,?,?,?,?,?,?)""", (idx,system,order,topic,variant,desc,status))
        for spec in MANIFEST:
            db.execute("UPDATE images SET topic=?,variant=?,description=?,status=CASE WHEN status='blocked' THEN 'pending' ELSE status END WHERE id=?",
                       (spec["topic"],"Cena %02d"%spec["scene_index"],spec["scene"],spec["id"]))
        # Keep all previous decisions and files intact.
        # Recover historical file links without overwriting existing attempts.
        for row in db.execute("SELECT id,image_id FROM attempts WHERE status='completed' AND filename IS NULL").fetchall():
            filename="atlas_%03d_attempt_%03d.webp"%(row["image_id"],row["id"])
            if not (FILES / filename).is_file():
                first=db.execute("SELECT MIN(id) FROM attempts WHERE image_id=? AND status='completed'",(row["image_id"],)).fetchone()[0]
                legacy="atlas_%03d.webp"%row["image_id"]
                filename=legacy if row["id"]==first and (FILES / legacy).is_file() else None
            if filename:
                db.execute("UPDATE attempts SET filename=? WHERE id=?",(filename,row["id"]))
        # The service runs one Gunicorn worker. Never resend a paid job after restart.
        db.execute("UPDATE attempts SET status='interrupted',finished_at=?,error='Execução interrompida pelo reinício; gere novamente se desejar' WHERE status IN ('queued','running')",(utcnow(),))
        db.execute("UPDATE images SET status='failed',last_error='Execução interrompida pelo reinício; versões anteriores preservadas' WHERE status IN ('queued','generating')")
        db.execute("UPDATE pilot_batches SET status='stopped',finished_at=?,error='Execução interrompida pelo reinício; sem repetição automática' WHERE status='running'",(utcnow(),))
        db.commit()

initialize()

def authorized():
    secret = os.environ.get("STUDIO_PASSWORD", "")
    return bool(secret and app.secret_key and session.get("logged_in") is True)

def require_auth(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if not authorized():
            if request.path.startswith("/api/"):
                return jsonify(error="Acesso não autorizado"), 401
            return redirect("/login")
        return f(*args, **kwargs)
    return wrapper

@app.after_request
def set_headers(response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response

@app.get("/health")
def health():
    return jsonify(status="ok", configured=bool(os.environ.get("STUDIO_PASSWORD") and app.secret_key))

@app.route("/login", methods=["GET", "POST"])
def login():
    if not os.environ.get("STUDIO_PASSWORD") or not app.secret_key:
        return "Configuração privada incompleta: configure STUDIO_PASSWORD e SESSION_SECRET no Railway.", 503
    error = ""
    if request.method == "POST":
        password = request.form.get("password", "")
        if hmac.compare_digest(password, os.environ["STUDIO_PASSWORD"]):
            session.clear()
            session["logged_in"] = True
            session["csrf"] = os.urandom(24).hex()
            return redirect("/")
        error = "Senha inválida"
        time.sleep(0.5)
    return render_template("login.html", error=error)

@app.post("/logout")
@require_auth
def logout():
    session.clear()
    return redirect("/login")

@app.get("/")
@require_auth
def index():
    return render_template("index.html", csrf=session["csrf"])

@app.get("/api/state")
@require_auth
def state():
    with connection() as db:
        images = [dict(row) for row in db.execute(
            "SELECT id,system,order_num,topic,variant,description,status,filename,last_error,generated_at,approved_at,model,quality FROM images ORDER BY id"
        )]
        used = db.execute("SELECT COUNT(*) AS count, COALESCE(SUM(estimate_usd),0) AS budget FROM attempts").fetchone()
        audit_by_image = {}
        history = [dict(r) for r in db.execute("SELECT id,image_id,model,quality,status,estimate_usd,filename,audit_json,generation_usage,started_at,prompt_version,human_decision,prompt_text,render_size,error FROM attempts ORDER BY id DESC")]
        for attempt in history:
            if attempt["status"]=="completed" and attempt["image_id"] not in audit_by_image:
                audit_by_image[attempt["image_id"]]=json.loads(attempt["audit_json"]) if attempt["audit_json"] else None
        for attempt in history:
            attempt["file_available"]=bool(attempt["filename"] and (FILES / Path(attempt["filename"]).name).is_file())
        for image in images:
            image["destination"]=SPECS[image["id"]]["destination"]
            image["pilot"]=image["id"] in PILOT_IDS
            image["generation_allowed"]=image["id"] in INDIVIDUAL_IDS
            image["render_size"]=generation_size(image["id"])
            image["clinical_scene"]=image["id"] in CLINICAL_SCENE_DETAILS
            image["mesh_render_available"]=image["id"] in mesh_render.MESHES
            image["mesh_upload_available"]=image["id"]==184
            image["audit"]=audit_by_image.get(image["id"])
            image["active_attempt_id"]=next((a["id"] for a in history if a["image_id"]==image["id"] and a["status"] in ("queued","running")),None)
            image["approved_attempt_id"]=next((a["id"] for a in history if a["image_id"]==image["id"] and a["human_decision"]=="approved" and a["file_available"]),None)
        for image in images:
            job=REPLACEMENT_JOBS.get(image["id"])
            if not job:
                image["replacement"]=None
                continue
            versions=[a for a in history if a["image_id"]==image["id"] and a["prompt_version"]==REPLACEMENT_VERSION]
            approved=next((a for a in versions if a["status"]=="completed" and a["human_decision"]=="approved" and a["file_available"]),None)
            latest=versions[0] if versions else None
            active=image["active_attempt_id"] is not None
            pending_review=bool(latest and latest["status"]=="completed" and latest["file_available"] and latest["human_decision"] is None)
            image["replacement"]={"priority":job["priority"],"issue":job["review"]["previous_issue"],"approved":bool(approved),"active":active,"pending_review":pending_review,"latest_attempt_id":latest["id"] if latest else None}
        audit=audit_by_image.get(PILOT_ID)
        batch = db.execute("SELECT * FROM pilot_batches ORDER BY id DESC LIMIT 1").fetchone()
        batch = dict(batch) if batch else None
    configured = bool(os.environ.get("OPENAI_API_KEY"))
    return jsonify(parallel_workers=PARALLEL_WORKERS, active_count=sum(1 for a in history if a["status"]=="running"), queued_count=sum(1 for a in history if a["status"]=="queued"), storage={"persistent_configured":DATA.resolve()==Path("/data").resolve(),"files_available":sum(1 for a in history if a["file_available"])}, batch=batch, images=images, attempts=used["count"], estimated_reserved_usd=round(used["budget"], 4),
                   configured=configured, pilot_id=PILOT_ID, pilot_ids=sorted(PILOT_IDS), audit=audit, history=history, budget_limit_usd=float(os.environ.get("MAX_BUDGET_USD",".05")), next_reserve_usd=reserve_estimate(os.environ.get("IMAGE_MODEL","gpt-image-1-mini"),os.environ.get("IMAGE_QUALITY","medium")), reference_ready=(DATA / "pilot-reference.png").is_file(),
                   economical_pilot=(os.environ.get("IMAGE_MODEL","gpt-image-1-mini")=="gpt-image-1-mini" and os.environ.get("IMAGE_QUALITY","medium")=="medium"),
                   max_attempts=None,
                   model=os.environ.get("IMAGE_MODEL", "gpt-image-1-mini"),
                   quality=os.environ.get("IMAGE_QUALITY", "medium"))

def csrf_ok():
    return hmac.compare_digest(request.headers.get("X-CSRF-Token",""), session.get("csrf",""))

def reserve_estimate(model, quality):
    if model == "gpt-image-1-mini" and quality == "medium":
        return max(.011, float(os.environ.get("PILOT_RESERVE_USD","0.02")))
    if model == "gpt-image-2.6-sunburst":
        return .25
    rates = {
        "gpt-image-1-mini": {"low":.005,"medium":.011,"high":.036},
        "gpt-image-2": {"low":.006,"medium":.053,"high":.211},
        "gpt-image-1.5": {"low":.009,"medium":.034,"high":.133},
    }
    return rates.get(model, {}).get(quality, .25)

AUDIT_KEYS = ("correspondencia_tema","anatomia_visivel","textura","profundidade","identidade_visual","enquadramento","clareza_didatica")
def audit_image(path, reference, prompt):
    def vision_part(p):
        with Image.open(p) as im:
            im.thumbnail((768,768))
            buf = io.BytesIO()
            im.convert("RGB").save(buf,format="JPEG",quality=92)
        return {"type":"input_image","image_url":"data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode(),"detail":"high"}
    instructions = (
        "Você é um revisor visual rigoroso de ilustrações anatômicas para ensino superior. "
        "Primeira imagem: referência estética, NÃO uma fonte de verdade anatômica. Segunda: candidata. "
        "Avalie somente evidências visíveis. Não invente precisão científica nem considere beleza prova de anatomia correta. "
        "Avalie correspondencia_tema separadamente: 10 somente se a cena exata pedida e suas estruturas principais estiverem visíveis. Se a referência aparecer no lugar do tema, nota 0 e problema crítico. Notas inteiras de 0 a 10 por critério; 10 exige padrão premium, sem defeitos materiais visíveis; 9 indica pequenas melhorias ainda possíveis. Avalie textura orgânica, diferenciação de tecidos e volume anatômico, não apenas beleza ou saturação. "
        "Reprove manequim cinza, baixa textura, vasos inventados/duplicados, ausência de estruturas essenciais, "
        "Tema incorreto, estruturas faltantes, origens ou conexões incoerentes, recortes indevidos, texto, marcações ou artefatos. "
        "Se a cena pede corpo inteiro, inspecione explicitamente cabeça, dedos das mãos e ambos os pés. Se qualquer um estiver cortado ou ausente, enquadramento no máximo 3 e correspondencia_tema no máximo 6, com problema crítico. Qualquer incerteza anatômica importante deve constar em problemas_criticos. "
        "Retorne somente objeto JSON com notas (chaves: "+", ".join(AUDIT_KEYS)+"), "
        "problemas_criticos (lista de strings), melhorias (lista de strings). "
        "Não declare validação médica. Escopo solicitado: "+prompt)
    body={"model":os.environ.get("AUDIT_MODEL","gpt-4.1-mini"),"store":False,
          "max_output_tokens":800,
          "text":{"format":{"type":"json_object"}},
          "input":[{"role":"user","content":[{"type":"input_text","text":instructions},vision_part(reference),vision_part(path)]}]}
    r=requests.post("https://api.openai.com/v1/responses",headers={"Authorization":"Bearer "+os.environ["OPENAI_API_KEY"]},json=body,timeout=90)
    if r.status_code!=200:
        raise RuntimeError("Auditoria API HTTP "+str(r.status_code))
    result=r.json()
    raw="".join(c.get("text","") for x in result.get("output",[]) if x.get("type")=="message" for c in x.get("content",[]) if c.get("type")=="output_text")
    parsed=json.loads(raw)
    notes=parsed["notas"]
    if set(notes)!=set(AUDIT_KEYS) or any(type(v) is not int or not 0<=v<=10 for v in notes.values()):
        raise ValueError("Notas inválidas")
    for field in ("problemas_criticos","melhorias"):
        if not isinstance(parsed[field],list) or any(not isinstance(v,str) for v in parsed[field]):
            raise ValueError("Relatório inválido")
        parsed[field]=[v[:400] for v in parsed[field]][:12]
    parsed["nota_geral"]=round(sum(notes.values())/len(notes),2)
    parsed["status"]="pass" if min(notes.values())==10 and not parsed["problemas_criticos"] else "fail"
    parsed["model"]=body["model"]
    parsed["usage"]=result.get("usage",{})
    return parsed

# Rendering guidance is subordinate to each exact manifest scene.
SYSTEM_FINISH = {
    "cardiovascular": "Vessels have realistic cylindrical volume, subtle wall microtexture, smooth natural branching and gradual caliber changes. Use red for oxygenated and blue for deoxygenated blood where the scene requires both; pulmonary arteries and veins follow their actual oxygenation. Cardiac tissue has fine myocardial fibers, visible coronary grooves and restrained epicardial fat when visible, never a smooth red balloon.",
    "respiratorio": "Show soft organic pulmonary parenchyma, appropriate cartilage and mucosal surfaces. Distinguish airways from vessels; preserve correct lobar and segmental organization where relevant.",
    "digestorio": "Use natural moist mucosal textures, smooth muscle layers, organ-specific surface morphology and subtle tissue color variation. Show lumens and wall layers only as appropriate to the specified scene.",
    "urinario": "Differentiate renal cortex, medulla, collecting structures, vascular lumens and urothelial surfaces where applicable. Preserve anatomical continuity and microscopic scale.",
    "endocrino": "Preserve gland-specific morphology, lobulation and tissue texture. Use localized contrast to identify the requested gland without inventing extra glands or overstating size.",
    "linfatico": "Clearly differentiate lymphatic vessels, nodes and surrounding structures. Restrained green accent for lymphatics when helpful, not neon. Keep cellular and macroscopic scales separate.",
    "reprodutor": "Clinical nonsexual anatomical illustration; precise organ topology, tissue layers and proportional relationships. Use only structures relevant to the specified scene.",
    "tegumentar": "Use coherent skin layers, realistic collagen, adipose tissue and organ-specific microtexture. Preserve the relative depth of appendages and receptors where relevant.",
    "sentidos": "Use precise sensory organ topology, realistic translucent structures and clearly differentiated neural pathways. Preserve the intended section plane and scale."
}

# Scene-specific educational requirements from the production manifest.
# Keep the normal API safety checks and the same rendering engine for every scene.
CLINICAL_SCENE_DETAILS = {
    146: "Adult male gonads in anatomical context, as an isolated medical teaching specimen. Show both testes, epididymides and proximal spermatic cords in a simplified anatomical support model. Emphasize the testes as endocrine organs and their anatomical position, not external appearance.",
    182: "Single median sagittal teaching section of the adult female pelvis, viewed from the side. Clearly distinguish the uterus and cervix, vaginal canal, urinary bladder anteriorly, rectum posteriorly, pubic symphysis and sacrum. Use a sculpted sectional anatomical model, not a photograph of a person.",
    184: "Clinical medical textbook plate of adult external female anatomy, rendered as a neutral sculpted anatomical teaching model. Show the mons pubis, labia majora and minora, clitoral hood, vestibule, urethral and vaginal openings with accurate spatial relationships. No sexual activity, erotic styling or photographic skin depiction.",
    197: "Single midsagittal anatomical teaching section of the adult male pelvis. Show bladder, prostate below the bladder, seminal vesicle posteriorly, ductus deferens, urethral course, testis and epididymis in context, and rectum posteriorly. Use a sectional medical specimen model with clear internal relationships, not a photographic person.",
    198: "Isolated paired testicular teaching specimens showing the epididymal head, body and tail and the continuous ascending ductus deferens on each side. Show realistic organ morphology and a simplified spermatic cord, without unrelated pelvic structures.",
    200: "Clinical transverse medical teaching section of the internal penile anatomy. Clearly show the paired dorsal corpora cavernosa, ventral corpus spongiosum surrounding the urethra, tunica albuginea and dorsal neurovascular structures. A single neutral sectional tissue model, no photographic depiction or sexual context.",
    259: "Inferior schematic anatomical view of the anterior visual pathway in a realistic 3D brain-base teaching model. Show two optic nerves meeting at the optic chiasm, partial crossing of nasal retinal fibers, two optic tracts extending posterolaterally to the paired lateral geniculate bodies of the thalamus. Distinguish crossing and uncrossed fibers with restrained contrasting colors; no disconnected bundles, no heart, no unrelated organs."
}

def generation_error_message(response):
    status=response.status_code
    try:
        error=response.json().get("error",{}) or {}
        if not isinstance(error,dict):
            error={}
        raw_code=str(error.get("code") or error.get("type") or "")
    except (ValueError,AttributeError,TypeError):
        raw_code=""
    code="".join(c for c in raw_code if c.isalnum() or c in "_-")[:80]
    if any(k in code.lower() for k in ("safety","moderation","content_policy","content_filter")):
        explanation="Solicitação recusada pela política de segurança do provedor. Sem nova tentativa automática."
    elif status==429:
        explanation="Limite de requisições ou cota da API. Confira o saldo e o limite antes de tentar novamente."
    elif status in (401,403):
        explanation="Acesso à API recusado. Confira chave, permissões e disponibilidade do modelo."
    elif status==404:
        explanation="Modelo ou endpoint indisponível."
    elif status>=500:
        explanation="Falha temporária no provedor. Nenhuma repetição automática."
    elif status==400:
        explanation="A API rejeitou a solicitação. Confira o código de erro abaixo."
    else:
        explanation="Falha na geração; consulte o código do provedor."
    return "API HTTP %s%s — %s"%(status,(" ("+code+")") if code else "",explanation)

def full_body_scene(image_id):
    return image_id in (1,5,13) or "corpo inteiro" in SPECS[image_id]["scene"].lower()

def generation_size(image_id):
    return "1024x1536" if full_body_scene(image_id) else "1024x1024"

def square_without_crop(im):
    # Preserve the complete portrait and extend only its outer background columns.
    im=im.convert("RGB")
    im.thumbnail((940,940),Image.Resampling.LANCZOS)
    w,h=im.size
    if (w,h)==(1024,1024):
        return im
    x=(1024-w)//2
    y=(1024-h)//2
    canvas=Image.new("RGB",(1024,1024),im.getpixel((0,0)))
    # Fill outer margins using background-only corner colors, not subject pixels.
    if y:
        canvas.paste(Image.new("RGB",(1024,y),im.getpixel((0,0))),(0,0))
    bottom=1024-y-h
    if bottom:
        canvas.paste(Image.new("RGB",(1024,bottom),im.getpixel((0,h-1))),(0,y+h))
    if x:
        canvas.paste(im.crop((0,0,1,h)).resize((x,h)),(0,y))
    right=1024-x-w
    if right:
        canvas.paste(im.crop((w-1,0,w,h)).resize((right,h)),(x+w,y))
    canvas.paste(im,(x,y))
    return canvas

def image_job(image_id, attempt_id, prompt, model, quality):
    with connection() as db:
        changed=db.execute("UPDATE attempts SET status='running' WHERE id=? AND status='queued'",(attempt_id,)).rowcount
        if not changed:
            return
        db.execute("UPDATE images SET status='generating' WHERE id=?",(image_id,))
        db.commit()
    error = None
    filename = None
    audit = None
    generation_usage = None
    reference = DATA / ("reference-attempt-%03d.png" % attempt_id)
    try:
        body = {"model":model,"prompt":prompt,"size":generation_size(image_id),"quality":quality,"n":1,"output_format":"png"}
        if model == "gpt-image-1.5":
            body["input_fidelity"]="high"
        if model == "gpt-image-2.6-sunburst":
            body["complexity"]="high"
            body["background"]="opaque"
        with reference.open("rb") as ref:
            response = requests.post(
                "https://api.openai.com/v1/images/edits",
                headers={"Authorization":"Bearer " + os.environ["OPENAI_API_KEY"]},
                data={k:str(v) for k,v in body.items()},
                files={"image":("reference.png",ref,"image/png")}, timeout=240)
        if response.status_code != 200:
            raise RuntimeError(generation_error_message(response))
        result = response.json()
        generation_usage = result.get("usage")
        content = result["data"][0]["b64_json"]
        raw = base64.b64decode(content, validate=True)
        if len(raw) > 25*1024*1024:
            raise RuntimeError("Imagem excedeu limite de tamanho")
        with Image.open(io.BytesIO(raw)) as im:
            im.verify()
        with Image.open(io.BytesIO(raw)) as im:
            if im.width > 4096 or im.height > 4096:
                raise RuntimeError("Dimensões não permitidas")
            converted = square_without_crop(im) if full_body_scene(image_id) else im.convert("RGB")
            filename = "atlas_%03d_attempt_%03d.webp" % (image_id, attempt_id)
            tmp = FILES / (filename + ".tmp")
            converted.save(tmp, format="WEBP", quality=90, method=5)
            os.replace(tmp, FILES / filename)
    except requests.exceptions.Timeout:
        error="Tempo limite da API excedido; verifique consumo antes de repetir. Nenhuma repetição automática."
    except requests.exceptions.ConnectionError:
        error="Falha de conexão com a API; nenhuma repetição automática."
    except Exception as exc:
        error = str(exc)[:240]
    if error:
        app.logger.warning("Atlas image %s attempt %s failed: %s",image_id,attempt_id,error)
    if not error:
        try:
            audit = audit_image(FILES / filename, reference, prompt)
        except Exception as exc:
            audit = {"status":"error","message":"Auditoria não concluída: "+type(exc).__name__}
    with connection() as db:
        if error:
            db.execute("UPDATE images SET status='failed',last_error=? WHERE id=?", (error, image_id))
        else:
            db.execute("UPDATE images SET status='review',filename=?,generated_at=?,last_error=NULL WHERE id=?",
                       (filename,utcnow(),image_id))
        db.execute("UPDATE attempts SET finished_at=?,status=?,error=?,audit_json=?,filename=?,generation_usage=? WHERE id=?",
                   (utcnow(), "failed" if error else "completed", error, json.dumps(audit,ensure_ascii=False) if audit else None,filename if not error else None,json.dumps(generation_usage) if generation_usage else None,attempt_id))
        db.commit()

@app.get("/api/reference")
@require_auth
def reference_preview():
    path=DATA / "pilot-reference.png"
    if not path.is_file():
        abort(404)
    return send_file(path,mimetype="image/png")

@app.get("/api/attempt/<int:attempt_id>/image")
@require_auth
def attempt_preview(attempt_id):
    with connection() as db:
        row=db.execute("SELECT filename FROM attempts WHERE id=? AND status='completed'",(attempt_id,)).fetchone()
    if not row or not row["filename"]:
        abort(404)
    path=FILES / Path(row["filename"]).name
    if not path.is_file():
        abort(404)
    return send_file(path,mimetype="image/webp",as_attachment=request.args.get("download")=="1",download_name=path.name)

@app.get("/api/export/tests")
@require_auth
def export_tests():
    out=io.BytesIO()
    included=[]
    with connection() as db, zipfile.ZipFile(out,"w",zipfile.ZIP_STORED) as archive:
        for row in db.execute("SELECT id,image_id,filename,model,quality,audit_json,human_decision,started_at,prompt_version FROM attempts WHERE status='completed' AND filename IS NOT NULL ORDER BY id"):
            path=FILES / Path(row["filename"]).name
            if not path.is_file():
                continue
            spec=SPECS[row["image_id"]]
            entry=dict(row)
            entry["audit"]=json.loads(entry.pop("audit_json")) if row["audit_json"] else None
            entry.pop("audit_json",None)
            entry["archive_path"]="testes/"+spec["system_slug"]+"/"+str(row["id"]).zfill(3)+"-"+spec["filename"]
            entry["scene"]=spec["scene"]
            archive.write(path,entry["archive_path"])
            included.append(entry)
        archive.writestr("manifest-testes.json",json.dumps(included,ensure_ascii=False,indent=2))
        archive.writestr("LEIA-ME.txt","Imagens de teste, incluindo versões reprovadas. Não publicar como material aprovado sem revisão científica.")
    if not included:
        return jsonify(error="Nenhuma geração armazenada para exportação"),409
    out.seek(0)
    return send_file(out,mimetype="application/zip",as_attachment=True,download_name="atlas-premium-testes.zip")

@app.post("/api/reference/default")
@require_auth
def import_default_reference():
    if not csrf_ok():
        return jsonify(error="Sessão inválida"), 403
    with LOCK:
        if (DATA / "pilot-reference.png").is_file():
            return jsonify(ok=True, existing=True)
        try:
            url = "https://eduversoai.com.br/atlas-premium/cardiovascular/anterior-1.webp"
            with requests.get(url, timeout=(5,15), stream=True, allow_redirects=False) as response:
                response.raise_for_status()
                raw = bytearray()
                for chunk in response.iter_content(65536):
                    raw.extend(chunk)
                    if len(raw) > 8*1024*1024:
                        raise ValueError("Arquivo excede limite")
            with Image.open(io.BytesIO(raw)) as im:
                if im.width * im.height > 16000000:
                    raise ValueError("Dimensões excedem limite")
                im.thumbnail((768,768))
                tmp = DATA / "default-reference.tmp"
                im.convert("RGB").save(tmp,format="PNG")
                os.replace(tmp,DATA / "pilot-reference.png")
            return jsonify(ok=True)
        except Exception:
            return jsonify(error="Referência do Eduverso indisponível. Envie uma imagem pelo campo de upload; nenhuma geração foi cobrada."), 502

@app.post("/api/reference")
@require_auth
def upload_reference():
    if not csrf_ok():
        return jsonify(error="Sessão inválida"), 403
    uploaded = request.files.get("image")
    if not uploaded:
        return jsonify(error="Selecione uma imagem"), 400
    try:
        with Image.open(uploaded.stream) as im:
            if im.width * im.height > 16000000:
                return jsonify(error="Imagem muito grande"), 400
            im.thumbnail((768,768))
            tmp = DATA / "pilot-reference.tmp"
            im.convert("RGB").save(tmp, format="PNG")
            os.replace(tmp, DATA / "pilot-reference.png")
    except Exception:
        return jsonify(error="Imagem inválida"), 400
    return jsonify(ok=True)

@app.post("/api/generate")
@require_auth
def generate():
    if not csrf_ok():
        return jsonify(error="Sessão inválida"), 403
    payload = request.get_json(silent=True) or {}
    image_id = payload.get("image_id")
    if type(image_id) is not int or image_id not in INDIVIDUAL_IDS:
        return jsonify(error="Cena ainda não liberada para geração individual"), 403
    if not os.environ.get("OPENAI_API_KEY"):
        return jsonify(error="OPENAI_API_KEY não configurada"), 503
    if not (DATA / "pilot-reference.png").is_file():
        return jsonify(error="Envie uma referência visual antes de gerar"), 400
    return start_attempt(image_id)

def start_attempt(image_id, batch_id=None):
    if image_id not in INDIVIDUAL_IDS:
        return jsonify(error="Cena não autorizada"),403
    model = os.environ.get("IMAGE_MODEL", "gpt-image-1-mini")
    quality = os.environ.get("IMAGE_QUALITY", "medium")
    estimate = reserve_estimate(model,quality)
    if model != "gpt-image-1-mini" or quality != "medium":
        return jsonify(error="Piloto econômico: somente GPT Image 1 Mini em qualidade medium autorizado. Sem troca automática de modelo."), 403
    with LOCK:
        with connection() as db:
            active_batch = db.execute("SELECT id FROM pilot_batches WHERE status='running'").fetchone()
            if batch_id is not None and (not active_batch or active_batch["id"]!=batch_id):
                return jsonify(error="Lote não está ativo"),409
            record = db.execute("SELECT * FROM images WHERE id=?", (image_id,)).fetchone()
            if db.execute("SELECT 1 FROM attempts WHERE image_id=? AND status IN ('queued','running')",(image_id,)).fetchone():
                return jsonify(error="Esta cena já está na fila ou em geração; selecione outra"),409
            spec = SPECS[image_id]
            prompt = (STYLE + " Premium medical CGI, deep saturated violet background, detailed organic textures, "
                      "selective blue-violet translucent anatomical context only where useful. "
                      "Reference image provides palette, material and lighting ONLY; do not copy its organ, anatomy or composition. "
                      "The following scene is mandatory and overrides the reference subject. "
                      "System: "+spec["system_slug"]+". Topic: "+spec["topic"]+". Exact scene: "+spec["scene"]+
                      ". Render one scientifically plausible composition; prioritize the requested structures and scale. "
                      "Never substitute the requested subject with the reference subject. No text, symbols, labels, arrows, logos, montage or unrelated organs.")
            scene_lower=spec["scene"].lower()
            prompt += " "+SYSTEM_FINISH.get(spec["system_slug"],"")
            prompt += (" Premium finish: finely resolved organic surface texture, anatomically coherent internal volume, soft studio lighting, "
                       "gentle ambient occlusion and crisp structure boundaries. Use controlled highlights, not glossy plastic or neon. "
                       "Readability at atlas thumbnail scale; no gratuitous tiny branches or invented textures. Keep the entire requested scene in focus.")
            prompt += (" Absolute priority: correct anatomical subject, topology and proportions over decorative detail. "
                       "Crisp organic microtexture, realistic tissue colors, clear visual hierarchy, controlled depth, uniform dark violet background. "
                       "Frame the required anatomical structures with 8-12% safe margins; only intentionally cut structures at the specified anatomical section. "
                       "Do not mimic the reference composition or crop. No artificial neon glow, unrelated vessels or plastic mannequin appearance.")
            if full_body_scene(image_id):
                prompt = ("COMPOSITION FIRST: a zoomed-out, head-to-toe anatomical plate in a vertical 2:3 canvas. "
                          "The ENTIRE human figure fits in the central 78 percent of canvas height. "
                          "Leave 11 percent empty dark violet space above the skull and below the soles. "
                          "Both complete feet, skull, hands and fingers are visible at once. "
                          "No edge intersects the silhouette; do not enlarge the torso or crop any limb. "
                          "The reference is for color and materials only, never its close-up framing. "
                          +prompt)
            if image_id == 1:
                prompt += (" Include cranial arterial supply, carotids, subclavians, the three usual aortic arch branches, brachial, radial and ulnar arteries, "
                           "abdominal aortic bifurcation, iliac, femoral, popliteal and tibial arteries continuing to both feet. "
                           "The heart is anatomically proportional in the mediastinum; visible myocardial fiber texture, subtle epicardial fat and major coronary grooves, not a featureless red shape. "
                           "Use natural red arterial tissue with subtle specular highlights and a faint translucent blue-violet body outline. Avoid an oversized heart or decorative capillary mesh.")
            if image_id in (1,5,13):
                prompt += " Use a restrained translucent body as context. Major vessels must follow actual anatomical routes and remain distinct from incidental background structures."
            if image_id == 5:
                prompt += " Depict superior and inferior vena cava entering the right atrium, jugular, subclavian, brachiocephalic, iliac and femoral veins; do not recolor an arterial tree blue."
            if image_id == 9:
                prompt += " Show pulmonary trunk from right ventricle to both lungs and pulmonary venous return from both lungs to left atrium; distinguish blue pulmonary arteries and red pulmonary veins."
            if image_id == 13:
                prompt += " Show systemic arterial outflow and venous return through actual tissue capillary beds; do not substitute a heart with disconnected decorative branches."
            if image_id == 17:
                prompt += " Cutaway showing SA node near superior vena cava/right atrial junction, AV node in inferior interatrial septum, His bundle and right/left bundle branches within interventricular septum, subendocardial Purkinje fibers; no surface lightning or coronary network as substitute."
            prior=db.execute("SELECT audit_json FROM attempts WHERE image_id=? AND status='completed' AND audit_json IS NOT NULL ORDER BY id DESC LIMIT 1",(image_id,)).fetchone()
            if prior:
                try:
                    report=json.loads(prior["audit_json"])
                    feedback=[str(v)[:250] for v in (report.get("problemas_criticos",[])+report.get("melhorias",[]))[:6]]
                    if feedback:
                        prompt += " Previous visual review observations (correct only if consistent with the exact scene): "+"; ".join(feedback)
                except (ValueError,TypeError):
                    pass
            if image_id == 2:
                prompt += (" Mandatory close-up: aortic arch as the dominant structure, with three distinct normal branches in anatomical order: "
                           "brachiocephalic trunk (splitting into right common carotid and right subclavian), left common carotid, left subclavian. "
                           "Show ascending and proximal descending aorta in continuity. Include enough margins around the arch and branch origins. "
                           "Heart only as subordinate context, not the central subject. Do not create a fourth direct arch branch, extra vessels or a full-body view.")
            if image_id in CLINICAL_SCENE_DETAILS:
                prompt += (" EXACT EDUCATIONAL SCENE REQUIREMENTS: "+CLINICAL_SCENE_DETAILS[image_id]+
                           " Consistent Atlas style: deep violet background, centered composition, realistic organ-specific textures on a medical teaching model, soft studio light, readable structures, clean margins, no labels or text. Do not change the scene subject.")
            if full_body_scene(image_id):
                prompt += " FINAL COMPOSITION CHECK: complete head, fingers and both feet visible, generous empty margins, no zoom or cropping. Do not enlarge the heart to show detail; retain whole-body scale."
            corrective=REPLACEMENT_JOBS.get(image_id)
            if corrective:
                prompt += " CORRECTIVE ANATOMY REQUIREMENTS (take precedence over earlier visual feedback): "+corrective["prompt"]
            version=REPLACEMENT_VERSION if corrective else ("manifest-v5" if image_id in CLINICAL_SCENE_DETAILS else "manifest-v4")
            cur = db.execute("INSERT INTO attempts (image_id,started_at,status,model,quality,estimate_usd,prompt_version,prompt_text,render_size) VALUES(?,?,?,?,?,?,?,?,?)",
                             (image_id,utcnow(),"queued",model,quality,estimate,version,prompt,generation_size(image_id)))
            attempt_id = cur.lastrowid
            reference_bytes = (DATA / "pilot-reference.png").read_bytes()
            snapshot = DATA / ("reference-attempt-%03d.png" % attempt_id)
            snapshot.write_bytes(reference_bytes)
            db.execute("UPDATE attempts SET reference_sha=? WHERE id=?",(hashlib.sha256(reference_bytes).hexdigest(),attempt_id))
            db.execute("UPDATE images SET status='queued',prompt=?,model=?,quality=?,last_error=NULL WHERE id=?",
                       (prompt,model,quality,image_id))
            db.commit()
    future=GENERATION_POOL.submit(image_job,image_id,attempt_id,prompt,model,quality)
    if batch_id is not None:
        future.result()
    return jsonify(ok=True, image_id=image_id, attempt_id=attempt_id), 202

def replacement_eligible(db, image_id):
    if image_id not in REPLACEMENT_JOBS:
        return False
    if db.execute("SELECT 1 FROM attempts WHERE image_id=? AND status IN ('queued','running')",(image_id,)).fetchone():
        return False
    rows=db.execute("SELECT status,filename,human_decision FROM attempts WHERE image_id=? AND prompt_version=? ORDER BY id DESC",(image_id,REPLACEMENT_VERSION)).fetchall()
    available=lambda row: row["status"]=="completed" and row["filename"] and (FILES/Path(row["filename"]).name).is_file()
    if any(available(row) and row["human_decision"]=="approved" for row in rows):
        return False
    return not (rows and available(rows[0]) and rows[0]["human_decision"] is None)

def scene_specific_refusal(error):
    # A refusal applies only to its own scene. Never retry that request automatically.
    return "Solicitação recusada pela política de segurança do provedor" in (error or "")

def run_pilot_batch(batch_id, ids, corrective=False):
    error = None
    refused = []
    with app.app_context():
        try:
            for image_id in ids:
                if corrective:
                    with connection() as db:
                        if not replacement_eligible(db,image_id):
                            continue
                response, status = start_attempt(image_id,batch_id)
                if status == 409 and "fila ou em geração" in response.get_json().get("error",""):
                    continue
                if status != 202:
                    raise RuntimeError(response.get_json().get("error","Geração bloqueada"))
                with connection() as db:
                    attempt = db.execute("SELECT status,error,audit_json FROM attempts WHERE id=?",(response.get_json()["attempt_id"],)).fetchone()
                if attempt["status"]!="completed":
                    if corrective and scene_specific_refusal(attempt["error"]):
                        refused.append("%03d"%image_id)
                        continue
                    raise RuntimeError(attempt["error"] or "Falha na geração")
                audit=json.loads(attempt["audit_json"]) if attempt["audit_json"] else {}
                if audit.get("status")=="error" or not audit:
                    app.logger.warning("Auditoria indisponível para tentativa %s; imagem preservada",response.get_json()["attempt_id"])
        except Exception as exc:
            error=str(exc)[:240]
        finally:
            notice="Cenas recusadas pelo provedor, sem repetição automática: "+", ".join(refused) if refused else None
            detail=" | ".join(v for v in (error,notice) if v) or None
            with connection() as db:
                db.execute("UPDATE pilot_batches SET status=?,finished_at=?,error=? WHERE id=?",("stopped" if error else "completed",utcnow(),detail,batch_id))
                db.commit()

@app.post("/api/pilot/start")
@require_auth
def start_pilot():
    if not csrf_ok():
        return jsonify(error="Sessão inválida"),403
    if not os.environ.get("OPENAI_API_KEY") or not (DATA / "pilot-reference.png").is_file():
        return jsonify(error="Configure a chave e a referência visual"),400
    model=os.environ.get("IMAGE_MODEL","gpt-image-1-mini")
    quality=os.environ.get("IMAGE_QUALITY","medium")
    if model!="gpt-image-1-mini" or quality!="medium":
        return jsonify(error="Modelo econômico não autorizado"),403
    with LOCK:
        with connection() as db:
            if db.execute("SELECT 1 FROM pilot_batches WHERE status='running'").fetchone():
                return jsonify(error="Já existe uma execução"),409
            payload=request.get_json(silent=True) or {}
            ids=payload.get("ids")
            corrective=payload.get("corrective") is True
            if not isinstance(ids,list) or not ids or len(ids)>276 or any(type(i) is not int or i not in SPECS for i in ids):
                return jsonify(error="Selecione cenas válidas para o lote"),400
            active_ids={r[0] for r in db.execute("SELECT image_id FROM attempts WHERE status IN ('queued','running')")}
            if corrective and any(i not in REPLACEMENT_JOBS for i in ids):
                return jsonify(error="O lote corretivo aceita apenas IDs da fila de reposição"),400
            ids=[i for i in dict.fromkeys(ids) if i not in active_ids and (not corrective or replacement_eligible(db,i))]
            if not ids:
                return jsonify(error="Todas as cenas escolhidas já estão na fila ou em geração"),409
            cur=db.execute("INSERT INTO pilot_batches(ids_json,status,started_at) VALUES(?,?,?)",(json.dumps(ids),"running",utcnow()))
            batch_id=cur.lastrowid
            db.commit()
        threading.Thread(target=run_pilot_batch,args=(batch_id,ids,corrective),daemon=True).start()
    return jsonify(ok=True,batch_id=batch_id,ids=ids),202

@app.post("/api/decision")
@require_auth
def decision():
    if not csrf_ok():
        return jsonify(error="Sessão inválida"),403
    payload=request.get_json(silent=True) or {}
    attempt_id=payload.get("attempt_id")
    choice=payload.get("decision")
    if type(attempt_id) is not int or choice not in ("approved","rejected"):
        return jsonify(error="Selecione uma versão válida"),400
    if choice=="approved" and payload.get("review_confirmed") is not True:
        return jsonify(error="Confirme a revisão humana da versão"),400
    with LOCK, connection() as db:
        row=db.execute("SELECT * FROM attempts WHERE id=? AND status='completed'",(attempt_id,)).fetchone()
        if not row or not row["filename"] or not (FILES/Path(row["filename"]).name).is_file():
            return jsonify(error="Versão indisponível"),404
        image_id=row["image_id"]
        if choice=="approved":
            db.execute("UPDATE attempts SET human_decision=NULL WHERE image_id=? AND human_decision='approved'",(image_id,))
        db.execute("UPDATE attempts SET human_decision=? WHERE id=?",(choice,attempt_id))
        current=db.execute("SELECT filename,status FROM images WHERE id=?",(image_id,)).fetchone()
        if current["filename"]==row["filename"] and current["status"] not in ("queued","generating"):
            db.execute("UPDATE images SET status=?,approved_at=? WHERE id=?",(choice,utcnow() if choice=="approved" else None,image_id))
        db.commit()
    return jsonify(ok=True)

def mesh_job(image_id, attempt_id, angle, raw):
    filename=None
    error=None
    try:
        with connection() as db:
            changed=db.execute("UPDATE attempts SET status='running' WHERE id=? AND status='queued'",(attempt_id,)).rowcount
            if not changed:
                return
            db.execute("UPDATE images SET status='generating' WHERE id=?",(image_id,))
            db.commit()
        if raw is None:
            im=mesh_render.render_scene(image_id, DATA/"anatomy-mesh-cache",angle)
        else:
            im=mesh_render.render_meshes([(mesh_render.read_stl(raw),(199,143,139))],image_id,angle)
        filename="atlas_%03d_attempt_%03d.webp"%(image_id,attempt_id)
        tmp=FILES/(filename+".tmp")
        im.save(tmp,format="WEBP",quality=94,method=5)
        os.replace(tmp,FILES/filename)
    except Exception as exc:
        error=("Renderização 3D: "+str(exc))[:220]
        app.logger.warning("Atlas mesh %s attempt %s failed: %s",image_id,attempt_id,error)
    with connection() as db:
        if error:
            db.execute("UPDATE images SET status='failed',last_error=? WHERE id=?",(error,image_id))
        else:
            db.execute("UPDATE images SET status='review',filename=?,generated_at=?,last_error=NULL WHERE id=?",(filename,utcnow(),image_id))
        db.execute("UPDATE attempts SET status=?,finished_at=?,filename=?,error=? WHERE id=?",("failed" if error else "completed",utcnow(),None if error else filename,error,attempt_id))
        db.commit()

@app.post("/api/render-anatomy")
@require_auth
def render_anatomy():
    if not csrf_ok():
        return jsonify(error="Sessão inválida"),403
    raw=None
    try:
        if request.is_json:
            payload=request.get_json(silent=True) or {}
            image_id=payload.get("image_id")
            angle=float(payload.get("angle",0))
            if type(image_id) is not int or image_id not in mesh_render.MESHES:
                return jsonify(error="Malha de referência não cadastrada para esta cena"),400
            meta=mesh_render.metadata()
        else:
            image_id=int(request.form.get("image_id",""))
            angle=float(request.form.get("angle",0))
            file=request.files.get("mesh")
            source=request.form.get("source","").strip()[:500]
            author=request.form.get("author","").strip()[:250]
            license_text=request.form.get("license","").strip()[:250]
            if image_id!=184 or not file or not source or not author or not license_text or request.form.get("rights_confirmed")!="yes":
                return jsonify(error="Informe malha didática adulta, fonte, autoria, licença e autorização comercial"),400
            raw=file.read(8*1024*1024)
            mesh_render.read_stl(raw)
            meta={"source":source,"author":author,"license":license_text,"modifications":"Renderização de malha didática adulta com material e fundo violeta; confirmar anatomia e licença antes da publicação."}
        if not -180<=angle<=180:
            return jsonify(error="Ângulo inválido"),400
    except (ValueError,TypeError):
        return jsonify(error="Malha STL binária ou parâmetros inválidos"),400
    with LOCK, connection() as db:
        if db.execute("SELECT 1 FROM attempts WHERE image_id=? AND status IN ('queued','running')",(image_id,)).fetchone():
            return jsonify(error="Esta cena já está na fila ou em geração"),409
        cur=db.execute("INSERT INTO attempts (image_id,started_at,status,model,quality,estimate_usd,prompt_version,prompt_text,render_size) VALUES(?,?,?,?,?,?,?,?,?)",(image_id,utcnow(),"queued","render 3D anatômico","1024",0,"licensed-mesh",json.dumps(meta,ensure_ascii=False),"1024x1024"))
        aid=cur.lastrowid
        db.execute("UPDATE images SET status='queued',last_error=NULL WHERE id=?",(image_id,))
        db.commit()
    GENERATION_POOL.submit(mesh_job,image_id,aid,angle,raw)
    return jsonify(ok=True,attempt_id=aid),202

@app.post("/api/import-image")
@require_auth
def import_image():
    if not csrf_ok():
        return jsonify(error="Sessão inválida"),403
    try:
        image_id=int(request.form.get("image_id",""))
    except ValueError:
        return jsonify(error="Cena inválida"),400
    uploaded=request.files.get("image")
    source=request.form.get("source","").strip()[:500]
    license_text=request.form.get("license","").strip()[:250]
    author=request.form.get("author","").strip()[:250]
    if image_id not in SPECS or not uploaded or not source or not license_text or not author or request.form.get("rights_confirmed")!="yes":
        return jsonify(error="Informe imagem, autoria, fonte, licença e autorização de uso"),400
    try:
        with Image.open(uploaded.stream) as im:
            if im.width*im.height>16000000:
                return jsonify(error="Imagem muito grande"),400
            im.load()
            im=im.convert("RGB")
            im.thumbnail((2048,2048),Image.Resampling.LANCZOS)
    except Exception:
        return jsonify(error="Arquivo de imagem inválido"),400
    with LOCK, connection() as db:
        if db.execute("SELECT 1 FROM attempts WHERE image_id=? AND status IN ('queued','running')",(image_id,)).fetchone():
            return jsonify(error="Aguarde a geração desta cena terminar"),409
        meta=json.dumps({"source":source,"license":license_text,"author":author},ensure_ascii=False)
        cur=db.execute("INSERT INTO attempts (image_id,started_at,finished_at,status,model,quality,estimate_usd,prompt_version,prompt_text) VALUES(?,?,?,?,?,?,?,?,?)",(image_id,utcnow(),utcnow(),"completed","importação","original",0,"licensed-import",meta))
        aid=cur.lastrowid
        filename="atlas_%03d_attempt_%03d.webp"%(image_id,aid)
        tmp=FILES/(filename+".tmp")
        im.save(tmp,format="WEBP",quality=94,method=5)
        os.replace(tmp,FILES/filename)
        db.execute("UPDATE attempts SET filename=? WHERE id=?",(filename,aid))
        db.execute("UPDATE images SET status='review',filename=?,generated_at=?,last_error=NULL WHERE id=?",(filename,utcnow(),image_id))
        db.commit()
    return jsonify(ok=True,attempt_id=aid)

@app.post("/api/reference/from-attempt")
@require_auth
def reference_from_attempt():
    if not csrf_ok():
        return jsonify(error="Sessão inválida"),403
    attempt_id=(request.get_json(silent=True) or {}).get("attempt_id")
    with LOCK, connection() as db:
        row=db.execute("SELECT filename FROM attempts WHERE id=? AND status='completed'",(attempt_id,)).fetchone()
        if not row or not row["filename"]:
            return jsonify(error="Versão indisponível"),404
        try:
            with Image.open(FILES/Path(row["filename"]).name) as im:
                im.thumbnail((768,768))
                tmp=DATA/"reference-selected.tmp"
                im.convert("RGB").save(tmp,format="PNG")
                os.replace(tmp,DATA/"pilot-reference.png")
        except Exception:
            return jsonify(error="Não foi possível usar esta referência"),400
    return jsonify(ok=True)

@app.get("/api/export")
@require_auth
def export_approved():
    flat=request.args.get("flat")=="1"
    replacements_only=request.args.get("replacements")=="1"
    if replacements_only:
        flat=True
    out=io.BytesIO()
    included=[]
    seen=set()
    with connection() as db, zipfile.ZipFile(out,"w",zipfile.ZIP_STORED) as archive:
        for row in db.execute("SELECT * FROM attempts WHERE status='completed' AND human_decision='approved' ORDER BY id DESC"):
            image_id=row["image_id"]
            if replacements_only and (image_id not in REPLACEMENT_JOBS or row["prompt_version"]!=REPLACEMENT_VERSION):
                continue
            if image_id in seen or not row["filename"]:
                continue
            path=FILES/Path(row["filename"]).name
            if not path.is_file():
                continue
            spec=dict(SPECS[image_id])
            spec["approved_attempt_id"]=row["id"]
            if row["prompt_version"] in ("licensed-import","licensed-mesh"):
                spec["attribution"]=json.loads(row["prompt_text"])
                spec["attribution"].setdefault("modifications","Conversão para WebP; redimensionamento quando necessário.")
            spec["audit"]=json.loads(row["audit_json"]) if row["audit_json"] else None
            spec["upload_name"]="%03d.webp"%image_id
            archive.write(path,spec["upload_name"] if flat else spec["destination"])
            included.append(spec)
            seen.add(image_id)
        archive.writestr("manifest.json",json.dumps(included,ensure_ascii=False,indent=2))
        credits=[x["destination"]+" | "+x["attribution"]["author"]+" | "+x["attribution"]["license"]+" | "+x["attribution"]["source"]+" | "+x["attribution"]["modifications"] for x in included if "attribution" in x]
        if credits:
            archive.writestr("CREDITOS.txt","\n".join(credits)+"\n")
        archive.writestr("LEIA-ME.txt","Versões selecionadas por revisão humana. Auditoria de IA é apenas auxiliar; confirmar precisão anatômica e coordenadas de marcadores antes da publicação.")
    if not included:
        return jsonify(error="Nenhuma versão aprovada para exportação"),409
    out.seek(0)
    return send_file(out,mimetype="application/zip",as_attachment=True,download_name="atlas-reposicoes-aprovadas.zip" if replacements_only else ("atlas-upload.zip" if flat else "atlas-premium-aprovadas.zip"))

@app.get("/api/image/<int:image_id>")
@require_auth
def show_image(image_id):
    with connection() as db:
        row = db.execute("SELECT filename FROM images WHERE id=?", (image_id,)).fetchone()
    if not row or not row["filename"]:
        abort(404)
    filename = Path(row["filename"]).name
    path = FILES / filename
    if not path.is_file():
        abort(404)
    return send_file(path, mimetype="image/webp", as_attachment=request.args.get("download") == "1",
                     download_name=filename)

if __name__ == "__main__":
    app.run(host="0.0.0.0",port=int(os.environ.get("PORT","8080")))
